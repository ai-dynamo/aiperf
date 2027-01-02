// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact per-generator encoding reuse at explicitly proven regex boundaries,
//! backed by a bounded process-global table shared across generators.
//!
//! The boundary proof (pinned by this module's tests and by
//! `huggingface_encoding_cache`) makes per-piece encoding context-free, and a
//! tokenizer's [`TextTokenizer::corpus_cache_key`] identity guarantees
//! identical `encode` output for every input across instances for the lifetime
//! of the process. Together they make one identity's proven piece encodings
//! valid for every later generator in the process, so a fresh generator's
//! table warms from the shared table instead of re-encoding the same pieces on
//! every dataset build. Tokenizers without a semantic identity (diagnostic
//! names, mutable, remote, or otherwise unverified implementations) keep
//! generator-local reuse only.
//!
//! The process table takes a shared read lock for lookup and an exclusive lock
//! only for double-checked publication, never during encoding; concurrent
//! lookups from different generators therefore do not serialize, and concurrent
//! misses may encode twice, with publication returning one shared allocation.
//! Saturation and eviction only stop or undo admission: neither can change
//! encoded output.
//!
//! Retention is bounded independently of dataset lifetimes: at most
//! [`MAX_SHARED_TABLES`] identities, each holding at most
//! [`MAX_SHARED_TABLE_ENTRIES`] pieces and [`MAX_SHARED_TABLE_BYTES`] of
//! piece/token/key allocations. The retained-memory census in `aiperf_workloads::dataset`
//! (`Dataset::memory_footprint`) traverses explicit owners
//! (`MemoryFootprintSource`), not process-global caches; no registration seam
//! exists, so dataset memory footprints exclude this table while process
//! residency includes it normally.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock, RwLock};

use rustc_hash::FxHashMap;

use crate::model::exchange::TextEncoder;
use crate::model::exchange::TextTokenizer;
use crate::model::exchange::TokenizerResult;

const MAX_ENTRIES: usize = 32_768;
const MAX_RETAINED_BYTES: usize = 4 * 1024 * 1024;
const MAX_PIECE_BYTES: usize = 256;

/// The process table holds one working set per tokenizer identity and drops
/// the oldest identity's table beyond this count.
const MAX_SHARED_TABLES: usize = 8;
/// Per-table bounds are wider than a generator-local table's: a shared table
/// must hold the union of distinct pieces across every build of one identity
/// in the process (for the embedded sonnet corpus, every sampled window's
/// fragments). Admission stops at the bound — it never evicts. Piece reuse is
/// cyclic across identical rebuilds, and FIFO eviction under cyclic access
/// larger than the table yields no hits while paying eviction churn.
const MAX_SHARED_TABLE_ENTRIES: usize = 131_072;
const MAX_SHARED_TABLE_BYTES: usize = 16 * 1024 * 1024;

/// Conservative per-entry size: piece bytes, token bytes, and allocation/table
/// overhead. Every table's admission accounting uses this identical formula.
fn piece_entry_bytes(piece: &str, tokens: &[u32]) -> usize {
    piece_entry_bytes_of(piece.len(), tokens)
}

/// [`piece_entry_bytes`] from a length already known, so an admission decision
/// can be made before any piece-text allocation exists.
fn piece_entry_bytes_of(piece_len: usize, tokens: &[u32]) -> usize {
    piece_len + std::mem::size_of_val(tokens) + 128
}

/// Proven piece encodings for one semantic tokenizer identity.
///
/// Hits return the shared allocation. Saturation only stops admission: there
/// is no eviction order to affect encoded output, and a piece that missed
/// admission is simply re-encoded by later generators.
#[derive(Default)]
struct SharedPieceTable {
    pieces: FxHashMap<Arc<str>, Arc<[u32]>>,
    retained_bytes: usize,
}

impl SharedPieceTable {
    fn new(identity_bytes: usize) -> Self {
        Self {
            pieces: FxHashMap::default(),
            retained_bytes: identity_bytes,
        }
    }

    /// Insert a computed piece unless already present, returning the canonical
    /// shared key and token allocations. `None` means the piece is not shared
    /// (oversized or bounded out); callers then retain their own copy
    /// generator-locally.
    ///
    /// Returning the key allocation is what lets a generator-local table admit
    /// a shared hit without allocating a second copy of the piece text: the
    /// local table holds `Arc<str>` clones of the same key.
    fn publish(&mut self, piece: &str, tokens: &Arc<[u32]>) -> Option<(Arc<str>, Arc<[u32]>)> {
        if let Some((key, existing)) = self.pieces.get_key_value(piece) {
            return Some((Arc::clone(key), Arc::clone(existing)));
        }
        let bytes = piece_entry_bytes(piece, tokens);
        if piece.len() > MAX_PIECE_BYTES
            || self.pieces.len() >= MAX_SHARED_TABLE_ENTRIES
            || bytes > MAX_SHARED_TABLE_BYTES.saturating_sub(self.retained_bytes)
        {
            return None;
        }
        self.retained_bytes += bytes;
        let key: Arc<str> = Arc::from(piece);
        self.pieces.insert(Arc::clone(&key), Arc::clone(tokens));
        Some((key, Arc::clone(tokens)))
    }
}

/// Bounded process cache of per-identity piece tables; see the module docs.
#[derive(Default)]
struct SharedPieceCache {
    state: RwLock<SharedPieceCacheState>,
}

#[derive(Default)]
struct SharedPieceCacheState {
    tables: FxHashMap<Cow<'static, str>, SharedPieceTable>,
    oldest: VecDeque<Cow<'static, str>>,
}

impl SharedPieceCache {
    /// Return the canonical shared key and token allocations for a piece, so a
    /// generator-local table can admit the hit without copying the piece text.
    fn lookup(&self, identity: &str, piece: &str) -> Option<(Arc<str>, Arc<[u32]>)> {
        let state = self.state.read().ok()?;
        let (key, tokens) = state.tables.get(identity)?.pieces.get_key_value(piece)?;
        Some((Arc::clone(key), Arc::clone(tokens)))
    }

    /// Publish a computed piece under a double-checked insert, returning the
    /// canonical shared key and token allocations. A poisoned lock degrades to
    /// the uncached path rather than failing otherwise valid generation.
    fn publish(
        &self,
        identity: &str,
        piece: &str,
        tokens: &Arc<[u32]>,
    ) -> Option<(Arc<str>, Arc<[u32]>)> {
        let mut state = self.state.write().ok()?;
        if !state.tables.contains_key(identity) {
            while state.tables.len() >= MAX_SHARED_TABLES {
                let Some(oldest) = state.oldest.pop_front() else {
                    break;
                };
                state.tables.remove(&oldest);
            }
            let identity_bytes = identity.len();
            let identity: Cow<'static, str> = Cow::Owned(identity.to_owned());
            state.oldest.push_back(identity.clone());
            state
                .tables
                .insert(identity, SharedPieceTable::new(identity_bytes));
        }
        state.tables.get_mut(identity)?.publish(piece, tokens)
    }
}

/// Process-wide shared piece table; see the module documentation.
fn shared_piece_cache() -> &'static SharedPieceCache {
    static CACHE: OnceLock<SharedPieceCache> = OnceLock::new();
    CACHE.get_or_init(SharedPieceCache::default)
}

/// Tokenizer owners opt in only after proving the complete encoding pipeline
/// preserves these boundaries. Diagnostic names and cache keys are not proof.
pub(super) struct BoundaryTextEncoder<'a> {
    tokenizer: &'a dyn TextTokenizer,
    /// Semantic identity gating process-wide piece sharing. `None` keeps reuse
    /// generator-local: an unidentified encoder cannot prove another instance's
    /// piece encodings are identical.
    identity: Option<Cow<'static, str>>,
    // This bounded, generator-local memo table is not an authority boundary:
    // every hit still compares the complete piece, and saturation only stops
    // admission. It front-ends the shared table so repeated pieces within one
    // generator never take the process lock. Avoid SipHash on every repeated
    // word in the repair hot loop.
    //
    // Keys are `Arc<str>` clones of the shared table's own key allocation, so
    // admitting a shared hit costs one atomic increment instead of a fresh
    // piece-text allocation. That admission happens once per distinct piece per
    // generator, which is the dominant allocation count of a synthetic build.
    pieces: FxHashMap<Arc<str>, Arc<[u32]>>,
    retained_bytes: usize,
}

impl<'a> BoundaryTextEncoder<'a> {
    pub(super) fn new(tokenizer: &'a dyn TextTokenizer) -> Self {
        Self {
            tokenizer,
            identity: tokenizer.corpus_cache_key(),
            pieces: FxHashMap::default(),
            retained_bytes: 0,
        }
    }

    /// Generator-local reuse only, for tests that count backend encodes.
    #[cfg(test)]
    fn new_local(tokenizer: &'a dyn TextTokenizer) -> Self {
        Self {
            tokenizer,
            identity: None,
            pieces: FxHashMap::default(),
            retained_bytes: 0,
        }
    }

    fn append(&mut self, piece: &str, encoded: &mut Vec<u32>) -> TokenizerResult<()> {
        if let Some(tokens) = self.pieces.get(piece) {
            encoded.extend_from_slice(tokens);
            return Ok(());
        }
        if let Some(identity) = &self.identity
            && let Some((key, tokens)) = shared_piece_cache().lookup(identity, piece)
        {
            encoded.extend_from_slice(&tokens);
            self.admit(key, tokens);
            return Ok(());
        }
        // Encode outside the process lock: encoding is synchronous CPU work,
        // so this keeps lock hold time (and cross-generator contention) minimal.
        let tokens = self.tokenizer.encode(piece)?;
        encoded.extend_from_slice(&tokens);
        // A piece beyond the admission bound is never retained by either table:
        // `SharedPieceTable::publish` and `admit` both reject it. Converting to
        // `Arc<[u32]>` and allocating a key could only allocate and drop, so
        // stop here with the ids already appended.
        if piece.len() > MAX_PIECE_BYTES {
            return Ok(());
        }
        let tokens: Arc<[u32]> = tokens.into();
        let shared = self
            .identity
            .as_ref()
            .and_then(|identity| shared_piece_cache().publish(identity, piece, &tokens));
        match shared {
            Some((key, tokens)) => self.admit(key, tokens),
            None => {
                // The local table may already be saturated; allocating its key
                // before checking would allocate and drop one per miss.
                if self.can_admit(piece.len(), &tokens) {
                    self.admit(Arc::from(piece), tokens);
                }
            }
        }
        Ok(())
    }

    /// Whether the generator-local table can retain one more piece of this size
    /// under its entry and byte bounds. Saturation only stops admission: no
    /// eviction order can affect encoded output.
    fn can_admit(&self, piece_len: usize, tokens: &[u32]) -> bool {
        piece_len <= MAX_PIECE_BYTES
            && self.pieces.len() < MAX_ENTRIES
            && piece_entry_bytes_of(piece_len, tokens)
                <= MAX_RETAINED_BYTES.saturating_sub(self.retained_bytes)
    }

    /// Admit to the generator-local table under its bounds.
    fn admit(&mut self, key: Arc<str>, tokens: Arc<[u32]>) {
        if self.can_admit(key.len(), &tokens) {
            self.retained_bytes += piece_entry_bytes(&key, &tokens);
            self.pieces.insert(key, tokens);
        }
    }

    #[cfg(test)]
    fn append_with(
        &mut self,
        piece: &str,
        encoded: &mut Vec<u32>,
        encode: impl FnOnce(&str) -> TokenizerResult<Vec<u32>>,
    ) -> TokenizerResult<()> {
        if let Some(tokens) = self.pieces.get(piece) {
            encoded.extend_from_slice(tokens);
            return Ok(());
        }
        let tokens = encode(piece)?;
        encoded.extend_from_slice(&tokens);
        self.admit(Arc::from(piece), tokens.into());
        Ok(())
    }
}

impl TextEncoder for BoundaryTextEncoder<'_> {
    fn encode(&mut self, text: &str) -> TokenizerResult<Vec<u32>> {
        let mut encoded = Vec::with_capacity(text.len() / 3);
        let bytes = text.as_bytes();
        let mut start = 0;
        // Built-in patterns (pinned below), the native CL100K/Kimi patterns,
        // and the HF pipeline allowlist each have an optional one-character
        // prefix followed by letters; no alternative crosses this cut BEFORE
        // the space. BPE never crosses regex matches, and no eligible added/special
        // spelling contains a space. The predecessor excludes whitespace so
        // trailing-whitespace lookahead cannot change at the cut. Vertical tab
        // is excluded explicitly because u8::is_ascii_whitespace omits it.
        // Partial words, lossy replacements, and arbitrary prefix/body joins
        // still receive exactly the full encoder's IDs. HF also rejects normalization,
        // prefix insertion, and stripping added tokens; file padding/truncation
        // are cleared before eligibility is computed.
        // Do not generalize this boundary to unverified pipelines.
        for index in 1..bytes.len().saturating_sub(1) {
            if bytes[index] == b' '
                && bytes[index + 1].is_ascii_alphabetic()
                && bytes[index - 1].is_ascii()
                && !bytes[index - 1].is_ascii_whitespace()
                && bytes[index - 1] != 0x0b
            {
                self.append(&text[start..index], &mut encoded)?;
                start = index;
            }
        }
        self.append(&text[start..], &mut encoded)?;
        Ok(encoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizers::{TiktokenEncoding, TiktokenTokenizer};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const ENCODINGS: [TiktokenEncoding; 6] = [
        TiktokenEncoding::O200kBase,
        TiktokenEncoding::O200kHarmony,
        TiktokenEncoding::Cl100kBase,
        TiktokenEncoding::P50kBase,
        TiktokenEncoding::P50kEdit,
        TiktokenEncoding::R50kBase,
    ];

    #[test]
    fn dependency_patterns_pin_every_builtin_split_proof() {
        // CoreBPE does not expose four of its pattern strings. Resolve the
        // actual dependency source through Cargo rather than guessing CARGO_HOME
        // or a registry directory. Match the compiled target so offline metadata
        // does not require unbuilt dependencies for other platforms.
        let output = std::process::Command::new(env!("CARGO"))
            .args([
                "metadata",
                "--locked",
                "--offline",
                "--filter-platform",
                env!("AIPERF_TOKENIZERS_TARGET"),
                "--format-version",
                "1",
                "--manifest-path",
            ])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            concat!(
                "offline Cargo metadata must resolve the compiled dependency source for {} ({}).\n",
                "Offline source checks require the complete workspace dependency cache, ",
                "including excluded packages. Run `cargo fetch --locked --target {}` ",
                "before these tests.\n{}"
            ),
            env!("AIPERF_TOKENIZERS_TARGET"),
            output.status,
            env!("AIPERF_TOKENIZERS_TARGET"),
            String::from_utf8_lossy(&output.stderr)
        );
        let metadata: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        // The workspace resolves two tiktoken-rs versions: this crate's 0.12.1
        // and the 0.9.1 that the pinned `dynamo-tokenizers` dependency
        // requires. Audit the version this crate actually links.
        let packages = metadata["packages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|package| package["name"] == "tiktoken-rs")
            .collect::<Vec<_>>();
        assert_eq!(
            packages
                .iter()
                .filter(|package| package["version"] == "0.12.1")
                .count(),
            1,
            "split proof requires exactly one resolved tiktoken-rs 0.12.1 package"
        );
        let package = packages
            .iter()
            .find(|package| package["version"] == "0.12.1")
            .expect("audit all six split patterns before accepting a dependency upgrade");
        let manifest = std::path::Path::new(package["manifest_path"].as_str().unwrap());
        let source = std::fs::read_to_string(
            manifest
                .parent()
                .unwrap()
                .join("src/tiktoken_ext/openai_public.rs"),
        )
        .unwrap();
        let r50k =
            r"'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s";
        let cl100k = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";
        let o200k = concat!(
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
            r"\s+(?!\S)",
            "|",
            r"\s+"
        );
        assert_eq!(tiktoken_rs::O200K_BASE_PAT_STR, o200k);
        for (name, pattern, bpe) in [
            ("r50k_base", Some(r50k), tiktoken_rs::r50k_base_singleton()),
            ("p50k_base", Some(r50k), tiktoken_rs::p50k_base_singleton()),
            ("p50k_edit", Some(r50k), tiktoken_rs::p50k_edit_singleton()),
            (
                "cl100k_base",
                Some(cl100k),
                tiktoken_rs::cl100k_base_singleton(),
            ),
            ("o200k_base", None, tiktoken_rs::o200k_base_singleton()),
            (
                "o200k_harmony",
                None,
                tiktoken_rs::o200k_harmony_singleton(),
            ),
        ] {
            assert!(
                bpe.special_tokens()
                    .iter()
                    .all(|token| !token.contains(' ')),
                "special spelling crosses the stable-space boundary for {name}"
            );
            let marker = format!("pub fn {name}()");
            let body = source
                .split_once(&marker)
                .unwrap()
                .1
                .split("\npub ")
                .next()
                .unwrap();
            let expected = pattern.map_or_else(
                || "O200K_BASE_PAT_STR".to_owned(),
                |pattern| format!("{pattern:?}"),
            );
            assert!(
                body.contains(&expected),
                "dependency pattern changed for {name}; re-prove split equivalence"
            );
        }
    }

    #[test]
    fn cache_reuses_exact_pieces_and_saturation_keeps_full_encoding() {
        for encoding in ENCODINGS {
            let tokenizer = TiktokenTokenizer::new(encoding);
            // Generator-local construction keeps encode counts deterministic:
            // the process table legitimately serves these pieces from other
            // tests sharing this identity.
            let mut cached = BoundaryTextEncoder::new_local(&tokenizer);
            let encodes = Cell::new(0);
            let count_encode = |piece: &str| {
                encodes.set(encodes.get() + 1);
                tokenizer.encode(piece)
            };
            for piece in ["a", " repeated", " word"] {
                let mut encoded = Vec::new();
                cached
                    .append_with(piece, &mut encoded, count_encode)
                    .unwrap();
                let before = encodes.get();
                let mut repeated = Vec::new();
                cached
                    .append_with(piece, &mut repeated, count_encode)
                    .unwrap();
                assert_eq!(encoded, repeated);
                assert_eq!(encodes.get(), before, "cache hits must not encode");
            }
            assert_eq!(encodes.get(), 3);
            for text in [
                "a repeated word",
                "can't I'LL 12345\r\n Alpha\u{2003}🙂 beta",
                "<|endoftext|> Alpha",
            ] {
                let expected = tokenizer.encode(text).unwrap();
                assert_eq!(cached.encode(text).unwrap(), expected);
                assert_eq!(cached.encode(text).unwrap(), expected);
            }
            cached.retained_bytes = MAX_RETAINED_BYTES;
            assert_eq!(
                cached.encode("new words not admitted").unwrap(),
                tokenizer.encode("new words not admitted").unwrap()
            );
            assert!(
                crate::tokenizers::ScalarOnlyTokenizer
                    .create_encoder()
                    .is_none(),
                "diagnostic names must not opt an unknown implementation in"
            );
        }
    }

    /// Counting tokenizer with a configurable semantic identity, exercising
    /// shared-table mechanics without a real BPE. Byte-offset encoding is
    /// cut-invariant, so piece-wise and whole-text encodes concatenate exactly.
    /// Each test uses its own identity: the process table is shared process-wide.
    struct CountingTokenizer {
        identity: Option<&'static str>,
        offset: u32,
        encodes: AtomicUsize,
    }

    impl CountingTokenizer {
        fn new(identity: Option<&'static str>, offset: u32) -> Self {
            Self {
                identity,
                offset,
                encodes: AtomicUsize::new(0),
            }
        }
    }

    impl TextTokenizer for CountingTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.encodes.fetch_add(1, Ordering::SeqCst);
            Ok(text
                .bytes()
                .map(|byte| u32::from(byte) + self.offset)
                .collect())
        }

        fn decode(&self, _tokens: &[u32]) -> TokenizerResult<String> {
            panic!("piece-cache fixtures never decode")
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "counting-fixture"
        }

        fn corpus_cache_key(&self) -> Option<Cow<'static, str>> {
            self.identity.map(Cow::Borrowed)
        }
    }

    #[test]
    fn shared_cache_reuses_proven_pieces_across_generator_instances() {
        let tokenizer = CountingTokenizer::new(Some("fixture:shared:reuse"), 0);
        // Five distinct pieces at the stable-space cut: "alpha", " beta",
        // " gamma", " alpha", " delta" (repeated occurrences hit the tables).
        let text = "alpha beta gamma alpha beta gamma delta";
        let expected: Vec<u32> = text.bytes().map(u32::from).collect();
        let first = BoundaryTextEncoder::new(&tokenizer).encode(text).unwrap();
        assert_eq!(first, expected);
        let encoded = tokenizer.encodes.load(Ordering::SeqCst);
        assert_eq!(encoded, 5, "one backend encode per distinct piece");
        let second = BoundaryTextEncoder::new(&tokenizer).encode(text).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            tokenizer.encodes.load(Ordering::SeqCst),
            encoded,
            "a second generator must warm from the shared table without re-encoding"
        );
    }

    #[test]
    fn shared_cache_isolates_distinct_identities() {
        let first = CountingTokenizer::new(Some("fixture:shared:isolate-a"), 0);
        let second = CountingTokenizer::new(Some("fixture:shared:isolate-b"), 1_000);
        let text = "alpha beta";
        let a = BoundaryTextEncoder::new(&first).encode(text).unwrap();
        let b = BoundaryTextEncoder::new(&second).encode(text).unwrap();
        assert_ne!(a, b);
        assert_eq!(first.encodes.load(Ordering::SeqCst), 2);
        assert_eq!(second.encodes.load(Ordering::SeqCst), 2);
        // Fresh generators hit only their own identity's table.
        assert_eq!(BoundaryTextEncoder::new(&first).encode(text).unwrap(), a);
        assert_eq!(BoundaryTextEncoder::new(&second).encode(text).unwrap(), b);
        assert_eq!(first.encodes.load(Ordering::SeqCst), 2);
        assert_eq!(second.encodes.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn shared_cache_bypasses_unidentified_tokenizers() {
        let tokenizer = CountingTokenizer::new(None, 0);
        let text = "alpha beta";
        let expected = BoundaryTextEncoder::new(&tokenizer).encode(text).unwrap();
        assert_eq!(tokenizer.encodes.load(Ordering::SeqCst), 2);
        assert_eq!(
            BoundaryTextEncoder::new(&tokenizer).encode(text).unwrap(),
            expected
        );
        assert_eq!(
            tokenizer.encodes.load(Ordering::SeqCst),
            4,
            "no identity means no process sharing; each generator refills locally"
        );
    }

    #[test]
    fn shared_cache_concurrent_misses_publish_consistent_encodings() {
        let tokenizer = CountingTokenizer::new(Some("fixture:shared:concurrent"), 0);
        // Eight distinct pieces at the cut.
        let text = "alpha beta gamma delta epsilon zeta eta theta";
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        BoundaryTextEncoder::new(&tokenizer).encode(text).unwrap()
                    })
                })
                .collect();
            let outputs: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(outputs.iter().all(|output| *output == outputs[0]));
        });
        let encodes = tokenizer.encodes.load(Ordering::SeqCst);
        assert!(encodes >= 8, "each distinct piece encodes at least once");
        assert!(
            encodes <= 8 * 8,
            "concurrent misses encode outside the lock and may duplicate work, never output"
        );
    }

    #[test]
    fn shared_publish_returns_the_first_canonical_allocation() {
        let cache = SharedPieceCache::default();
        let identity = Cow::Borrowed("fixture:shared:canonical");
        let first: Arc<[u32]> = Arc::from(vec![1, 2, 3]);
        let second: Arc<[u32]> = Arc::from(vec![9]);
        let published = cache.publish(&identity, "piece", &first).unwrap();
        assert!(Arc::ptr_eq(&published.1, &first));
        let republished = cache.publish(&identity, "piece", &second).unwrap();
        assert!(Arc::ptr_eq(&republished.1, &first));
        assert_eq!(&*republished.1, &[1, 2, 3]);
        assert_eq!(&*cache.lookup(&identity, "piece").unwrap().1, &[1, 2, 3]);
    }

    #[test]
    fn shared_hit_admits_the_canonical_key_without_a_second_allocation() {
        // The shared table is process-global and bounded: concurrent encoder
        // tests can fill it and evict this identity's table between the encode
        // and the lookup below. Run in a fresh process so the table this test
        // inspects cannot be replaced underneath it.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::shared_hit_admits_the_canonical_key_without_a_second_allocation"
            ),
            &[],
        ) {
            return;
        }
        // A generator-local admission of a shared hit must reuse the shared
        // table's key allocation. Copying the piece text instead is one heap
        // allocation per distinct piece per generator, which dominates the
        // allocation count of a synthetic dataset build.
        let tokenizer = CountingTokenizer::new(Some("fixture:shared:key-reuse"), 0);
        let text = "alpha beta gamma";
        let first = BoundaryTextEncoder::new(&tokenizer).encode(text).unwrap();
        let mut second = BoundaryTextEncoder::new(&tokenizer);
        assert_eq!(second.encode(text).unwrap(), first);
        let cache = shared_piece_cache();
        let state = cache.state.read().unwrap();
        let table = state.tables.get("fixture:shared:key-reuse").unwrap();
        for piece in ["alpha", " beta", " gamma"] {
            let (shared_key, _) = table.pieces.get_key_value(piece).unwrap();
            let (local_key, _) = second.pieces.get_key_value(piece).unwrap();
            assert!(
                Arc::ptr_eq(shared_key, local_key),
                "a shared hit must admit the canonical key allocation for {piece:?}"
            );
        }
    }

    #[test]
    fn shared_table_stops_admission_at_bounds_without_evicting() {
        let cache = SharedPieceCache::default();
        let identity = Cow::Borrowed("fixture:shared:saturate");
        let tokens: Arc<[u32]> = Arc::from(vec![7]);
        let oversized = "p".repeat(MAX_PIECE_BYTES + 1);
        assert!(cache.publish(&identity, &oversized, &tokens).is_none());
        // Drive the byte bound: each entry retains ~140 bytes, well under the
        // entry-count bound.
        let per_entry = piece_entry_bytes("saturation-piece-0000", &tokens);
        let fills = MAX_SHARED_TABLE_BYTES / per_entry + 100;
        let mut admitted = 0;
        for index in 0..fills {
            let piece = format!("saturation-piece-{index:04}");
            admitted += cache.publish(&identity, &piece, &tokens).is_some() as usize;
        }
        assert!(admitted < fills, "the byte bound must stop admission");
        {
            let state = cache.state.read().unwrap();
            let table = state.tables.get(identity.as_ref()).unwrap();
            assert_eq!(table.pieces.len(), admitted);
            assert!(table.retained_bytes <= MAX_SHARED_TABLE_BYTES);
            // No eviction: the first admitted pieces remain shared.
            assert!(table.pieces.contains_key("saturation-piece-0000"));
        }
        // A piece that missed admission is simply not in the table.
        assert!(cache.lookup(&identity, "saturation-piece-0000").is_some());
        let missed = format!("saturation-piece-{:04}", fills - 1);
        assert!(cache.lookup(&identity, &missed).is_none());
    }

    #[test]
    fn shared_cache_drops_the_oldest_identity_table_beyond_the_bound() {
        let cache = SharedPieceCache::default();
        let tokens: Arc<[u32]> = Arc::from(vec![1]);
        for index in 0..(MAX_SHARED_TABLES + 1) {
            let identity = Cow::Owned(format!("fixture:shared:table-{index}"));
            assert!(cache.publish(&identity, "piece", &tokens).is_some());
        }
        let state = cache.state.read().unwrap();
        assert_eq!(state.tables.len(), MAX_SHARED_TABLES);
        assert!(!state.tables.contains_key("fixture:shared:table-0"));
        let newest = format!("fixture:shared:table-{MAX_SHARED_TABLES}");
        assert!(state.tables.contains_key(newest.as_str()));
    }

    /// Exhaustive release proof; run explicitly after dependency or boundary changes.
    #[test]
    #[ignore = "exhaustive six-pattern encoding sweep; run with --ignored"]
    fn cached_pieces_match_full_encoding_for_all_builtin_patterns() {
        let fragments = [
            "",
            "a",
            "Z",
            "word",
            " WORD",
            " can't",
            " I'LL",
            "'s",
            "'RE",
            "1234567",
            ".,!?/",
            " ",
            "  ",
            "\t",
            "\r",
            "\n",
            "\r\n",
            "\u{a0}",
            "\u{2003}",
            "\u{2028}",
            "é",
            "中",
            "🙂",
            "a\u{301}",
            "�",
            "<|endoftext|>",
            "<|fim_prefix|>",
            "<|reserved_200004|>",
        ];
        for encoding in ENCODINGS {
            let tokenizer = TiktokenTokenizer::new(encoding);
            let mut cached = tokenizer.create_encoder().unwrap();
            for left in fragments {
                for right in fragments {
                    for previous in 0_u8..=127 {
                        let text = format!("{left}{} Alpha{right} beta", char::from(previous));
                        let ids = tokenizer.encode(&text).unwrap();
                        assert_eq!(cached.encode(&text).unwrap(), ids, "{encoding}: {text:?}");
                        // The decode seam takes the id slice directly. Both
                        // decoders must reproduce the source text exactly for
                        // every built-in encoding, so the copy-free path cannot
                        // change output.
                        assert_eq!(
                            tokenizer.decode(&ids).unwrap(),
                            text,
                            "{encoding}: decode {text:?}"
                        );
                        assert_eq!(
                            tokenizer.decode_lossy(&ids).unwrap(),
                            text,
                            "{encoding}: decode_lossy {text:?}"
                        );
                    }
                }
            }
        }
    }
}
