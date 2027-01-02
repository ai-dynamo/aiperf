// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The codeword token synthesizer for a token-native endpoint.
//!
//! Each block label becomes a codeword drawn from a safe subset of the
//! tokenizer's vocabulary, so a request's token IDs encode its block structure
//! exactly and a server's KV-block alignment matches the plan. This is the
//! only mode that removes text-mode token drift.
//!
//! This is a pure planner module: it never reads a tokenizer directory, never
//! fetches from Hugging Face and never touches the filesystem. The tokenizer
//! owner (`aiperf_core::tokenizers`) loads `tokenizer.json` and the
//! four JSON5 metadata documents and passes the already-parsed values in
//! through [`TokenizerVocabulary`] and [`TokenizerMetadata`]. The draw order
//! (the `splitmix64` mix and the least-significant-digit-first base conversion)
//! is an external parity contract with the oracle's replay token shaper, so it
//! is reproduced exactly.

use aiperf_core::digest::lower_hex;
use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::graph::generated_agent::contracts::TraceRequest;
use crate::graph::generated_agent::error::{Error, Result};

/// The codeword algorithm's stable name, recorded in the dictionary manifest.
const CODEWORD_ALGORITHM: &str = "splitmix64-base-n-lsd-v2";

/// The token-content fields read from a metadata document at the top level.
///
/// Only the integer `*_token_id` fields are also read inside a nested
/// `text_config`; these token *contents* are not.
const SPECIAL_TOKEN_FIELDS: &[&str] = &[
    "bos_token",
    "eos_token",
    "pad_token",
    "sep_token",
    "cls_token",
    "mask_token",
];

/// The four metadata documents the alphabet needs, in the oracle's order.
const METADATA_FILE_NAMES: [&str; 4] = [
    "generation_config.json",
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
];

/// One added token from the tokenizer's added-token decoder.
///
/// The tokenizer owner reads `get_added_tokens_decoder()` and maps each entry
/// to this value. `special` drives the exclusion of special added tokens, and
/// `content` participates in the content-to-ID lookup used for the metadata
/// `bos_token`/`eos_token`/`pad_token`/`sep_token`/`cls_token`/`mask_token`
/// contents, matching the `tokenizers` crate's added-token precedence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedToken {
    /// The token's ID.
    pub id: u32,
    /// The token's content.
    pub content: String,
    /// Whether the tokenizer marks the token as special.
    pub special: bool,
}

/// The tokenizer vocabulary the alphabet is drawn from.
///
/// The tokenizer owner loads `tokenizer.json`, reads `get_vocab(false)` and the
/// added-token decoder, and passes the results here. This crate never reads a
/// tokenizer directory and never fetches from Hugging Face.
#[derive(Debug, Clone)]
pub struct TokenizerVocabulary {
    source: String,
    tokenizer_digest_sha256: String,
    vocab: BTreeMap<String, u32>,
    added_tokens: Vec<AddedToken>,
}

impl TokenizerVocabulary {
    /// Builds the vocabulary input.
    ///
    /// `vocab` is the tokenizer's `get_vocab(false)` result (content to ID);
    /// `added_tokens` is its `get_added_tokens_decoder()` result;
    /// `tokenizer_digest_sha256` is the lowercase hex SHA-256 of the
    /// `tokenizer.json` bytes; `source` names where the tokenizer came from.
    #[must_use]
    pub fn new(
        source: impl Into<String>,
        tokenizer_digest_sha256: impl Into<String>,
        vocab: BTreeMap<String, u32>,
        added_tokens: Vec<AddedToken>,
    ) -> Self {
        Self {
            source: source.into(),
            tokenizer_digest_sha256: tokenizer_digest_sha256.into(),
            vocab,
            added_tokens,
        }
    }

    /// The tokenizer's `token_to_id` lookup: added tokens take precedence over
    /// the base vocabulary, as the `tokenizers` crate resolves them.
    fn token_to_id(&self, content: &str) -> Option<u32> {
        self.added_tokens
            .iter()
            .find(|token| token.content == content)
            .map(|token| token.id)
            .or_else(|| self.vocab.get(content).copied())
    }
}

/// One tokenizer metadata document, already read and parsed by the owner.
#[derive(Debug, Clone)]
pub struct MetadataDocument {
    /// The lowercase hex SHA-256 of the document's file bytes.
    pub digest_sha256: String,
    /// The parsed JSON5 document.
    pub value: serde_json::Value,
}

impl MetadataDocument {
    /// Builds a metadata document from its digest and parsed value.
    #[must_use]
    pub fn new(digest_sha256: impl Into<String>, value: serde_json::Value) -> Self {
        Self {
            digest_sha256: digest_sha256.into(),
            value,
        }
    }
}

/// The four tokenizer metadata documents the alphabet needs.
///
/// Every document is required: token mode is refused rather than run with a
/// different alphabet when any is unavailable, so each field is an `Option` and
/// [`SafeTokenAlphabet::from_tokenizer`] rejects a missing document with
/// [`Error::TokenAlphabet`].
#[derive(Debug, Clone, Default)]
pub struct TokenizerMetadata {
    /// `generation_config.json`.
    pub generation_config: Option<MetadataDocument>,
    /// `config.json`.
    pub config: Option<MetadataDocument>,
    /// `tokenizer_config.json`.
    pub tokenizer_config: Option<MetadataDocument>,
    /// `special_tokens_map.json`.
    pub special_tokens_map: Option<MetadataDocument>,
}

impl TokenizerMetadata {
    /// Returns the four documents in the oracle's order, or a typed refusal
    /// naming every missing one.
    fn require_all(&self) -> Result<Vec<(&'static str, &MetadataDocument)>> {
        let candidates = [
            (METADATA_FILE_NAMES[0], self.generation_config.as_ref()),
            (METADATA_FILE_NAMES[1], self.config.as_ref()),
            (METADATA_FILE_NAMES[2], self.tokenizer_config.as_ref()),
            (METADATA_FILE_NAMES[3], self.special_tokens_map.as_ref()),
        ];
        let mut present = Vec::with_capacity(candidates.len());
        let mut missing = Vec::new();
        for (name, document) in candidates {
            match document {
                Some(document) => present.push((name, document)),
                None => missing.push(name),
            }
        }
        if !missing.is_empty() {
            return Err(Error::TokenAlphabet {
                message: format!(
                    "token mode requires the tokenizer metadata files {}, which are unavailable",
                    missing.join(", ")
                ),
            });
        }
        Ok(present)
    }
}

/// A vocabulary subset that can encode every block label distinctly.
#[derive(Debug, Clone, Serialize)]
pub struct SafeTokenAlphabet {
    token_ids: Vec<u32>,
    manifest: TokenAlphabetManifest,
}

/// The provenance record for a [`SafeTokenAlphabet`].
///
/// The tokenizer is pinned by the SHA-256 of `tokenizer.json` and of the four
/// metadata documents, so a re-run with a different tokenizer is detectable
/// rather than silently producing a different alphabet.
#[derive(Debug, Clone, Serialize)]
pub struct TokenAlphabetManifest {
    /// Where the tokenizer came from.
    pub source: String,
    /// Whether the alphabet was built from a verified tokenizer.
    pub verified: bool,
    /// The lowercase hex SHA-256 of `tokenizer.json`, when known.
    pub tokenizer_digest_sha256: Option<String>,
    /// The number of token IDs in the alphabet.
    pub token_count: usize,
    /// The smallest token ID.
    pub minimum_token_id: u32,
    /// The largest token ID.
    pub maximum_token_id: u32,
    /// The number of token IDs excluded before truncation.
    pub excluded_token_count: usize,
    /// The lowercase hex SHA-256 over the alphabet's token IDs.
    pub token_ids_digest_sha256: String,
    /// The lowercase hex SHA-256 of each metadata document, by file name.
    pub metadata_digest_sha256: BTreeMap<String, String>,
}

impl SafeTokenAlphabet {
    /// Builds the alphabet from caller-supplied tokenizer inputs.
    ///
    /// The first `limit` ordinary token IDs of the vocabulary: the base
    /// `get_vocab(false)` IDs, minus added tokens marked special, minus the
    /// `bos`/`eos`/`pad` IDs and the `bos`/`eos`/`pad`/`sep`/`cls`/`mask`
    /// token contents found in the four metadata documents, minus
    /// `extra_excluded_ids`. The IDs are sorted ascending, deduplicated and
    /// truncated to `limit`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TokenAlphabet`] when `limit` is below two, when any of
    /// the four metadata documents is missing, or when fewer than two token
    /// IDs remain.
    pub fn from_tokenizer(
        vocabulary: TokenizerVocabulary,
        metadata: TokenizerMetadata,
        limit: usize,
        extra_excluded_ids: &[u32],
    ) -> Result<Self> {
        if limit < 2 {
            return Err(Error::TokenAlphabet {
                message: "token alphabet size must be at least two".to_string(),
            });
        }
        let documents = metadata.require_all()?;

        let mut excluded = extra_excluded_ids.iter().copied().collect::<BTreeSet<_>>();
        for token in &vocabulary.added_tokens {
            if token.special {
                excluded.insert(token.id);
            }
        }
        for (_, document) in &documents {
            collect_special_ids(&document.value, &vocabulary, &mut excluded);
        }

        let mut token_ids = vocabulary
            .vocab
            .values()
            .copied()
            .filter(|token_id| !excluded.contains(token_id))
            .collect::<Vec<_>>();
        token_ids.sort_unstable();
        token_ids.dedup();
        token_ids.truncate(limit);

        let metadata_digest_sha256 = documents
            .iter()
            .map(|(name, document)| ((*name).to_string(), document.digest_sha256.clone()))
            .collect::<BTreeMap<_, _>>();

        Self::finish(
            token_ids,
            vocabulary.source.clone(),
            true,
            Some(vocabulary.tokenizer_digest_sha256.clone()),
            excluded.len(),
            metadata_digest_sha256,
        )
    }

    /// Builds an alphabet over a raw ID range, without tokenizer metadata.
    ///
    /// This is a test-only helper: it exercises the codeword machinery without
    /// a tokenizer. It is not a product path, so the manifest records the
    /// alphabet as unverified.
    #[cfg(test)]
    pub(crate) fn from_unverified_range(
        start: u32,
        size: u32,
        extra_excluded_ids: &[u32],
    ) -> Result<Self> {
        if size < 2 {
            return Err(Error::TokenAlphabet {
                message: "token alphabet size must be at least two".to_string(),
            });
        }
        let end = start
            .checked_add(size)
            .ok_or_else(|| Error::TokenAlphabet {
                message: "token alphabet exceeds u32".to_string(),
            })?;
        let excluded = extra_excluded_ids.iter().copied().collect::<BTreeSet<_>>();
        let token_ids = (start..end)
            .filter(|token_id| !excluded.contains(token_id))
            .collect::<Vec<_>>();
        Self::finish(
            token_ids,
            format!("unverified-range:{start}:{size}"),
            false,
            None,
            excluded.len(),
            BTreeMap::new(),
        )
    }

    fn finish(
        token_ids: Vec<u32>,
        source: String,
        verified: bool,
        tokenizer_digest_sha256: Option<String>,
        excluded_token_count: usize,
        metadata_digest_sha256: BTreeMap<String, String>,
    ) -> Result<Self> {
        let minimum_token_id = match token_ids.first() {
            Some(&minimum) => minimum,
            None => {
                return Err(Error::TokenAlphabet {
                    message: "the safe token alphabet contains fewer than two token IDs"
                        .to_string(),
                });
            }
        };
        if token_ids.len() < 2 {
            return Err(Error::TokenAlphabet {
                message: "the safe token alphabet contains fewer than two token IDs".to_string(),
            });
        }
        let maximum_token_id = token_ids.last().copied().unwrap_or(minimum_token_id);
        let mut digest = Sha256::new();
        for token_id in &token_ids {
            digest.update(token_id.to_le_bytes());
        }
        let manifest = TokenAlphabetManifest {
            source,
            verified,
            tokenizer_digest_sha256,
            token_count: token_ids.len(),
            minimum_token_id,
            maximum_token_id,
            excluded_token_count,
            token_ids_digest_sha256: lower_hex(&digest.finalize()),
            metadata_digest_sha256,
        };
        Ok(Self {
            token_ids,
            manifest,
        })
    }

    /// The alphabet's provenance record.
    #[must_use]
    pub fn manifest(&self) -> &TokenAlphabetManifest {
        &self.manifest
    }

    /// The alphabet's token IDs, ascending.
    #[must_use]
    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    fn len(&self) -> usize {
        self.token_ids.len()
    }

    fn token(&self, digit: usize) -> u32 {
        self.token_ids[digit]
    }
}

/// Reads the `bos`/`eos`/`pad` IDs and the special token contents a metadata
/// document excludes, matching the oracle's `collect_special_ids`.
fn collect_special_ids(
    value: &serde_json::Value,
    vocabulary: &TokenizerVocabulary,
    excluded: &mut BTreeSet<u32>,
) {
    collect_named_integer_ids(value, "bos_token_id", excluded);
    collect_named_integer_ids(value, "eos_token_id", excluded);
    collect_named_integer_ids(value, "pad_token_id", excluded);
    for field in SPECIAL_TOKEN_FIELDS {
        if let Some(content) = value.get(field).and_then(token_content)
            && let Some(token_id) = vocabulary.token_to_id(content)
        {
            excluded.insert(token_id);
        }
    }
    if let Some(decoder) = value
        .get("added_tokens_decoder")
        .and_then(serde_json::Value::as_object)
    {
        for (token_id, token) in decoder {
            if token.get("special").and_then(serde_json::Value::as_bool) == Some(true)
                && let Ok(token_id) = token_id.parse::<u32>()
            {
                excluded.insert(token_id);
            }
        }
    }
}

/// Reads an integer `*_token_id` field, including inside a nested
/// `text_config`, matching the oracle's `collect_named_integer_ids`.
fn collect_named_integer_ids(value: &serde_json::Value, field: &str, output: &mut BTreeSet<u32>) {
    if let Some(id) = value.get(field).and_then(serde_json::Value::as_u64)
        && let Ok(id) = u32::try_from(id)
    {
        output.insert(id);
    }
    if let Some(ids) = value.get(field).and_then(serde_json::Value::as_array) {
        output.extend(
            ids.iter()
                .filter_map(serde_json::Value::as_u64)
                .filter_map(|id| u32::try_from(id).ok()),
        );
    }
    if let Some(text_config) = value.get("text_config") {
        collect_named_integer_ids(text_config, field, output);
    }
}

/// Reads a token content, either a bare string or a `{"content": ...}` object.
fn token_content(value: &serde_json::Value) -> Option<&str> {
    value
        .as_str()
        .or_else(|| value.get("content").and_then(serde_json::Value::as_str))
}

/// The provenance record for a [`TokenDictionary`].
#[derive(Debug, Clone, Serialize)]
pub struct TokenDictionaryManifest {
    /// The block size the dictionary encodes.
    pub block_size: usize,
    /// The codeword algorithm's stable name.
    pub codeword_algorithm: &'static str,
    /// The alphabet's provenance.
    pub alphabet: TokenAlphabetManifest,
    /// The lowercase hex SHA-256 over the dictionary's parameters.
    pub dictionary_digest_sha256: String,
}

/// The salt-aware block-label to codeword mapping.
#[derive(Debug, Clone)]
pub struct TokenDictionary {
    block_size: usize,
    alphabet: SafeTokenAlphabet,
    manifest: TokenDictionaryManifest,
    salt: u64,
    unsalted_prefix_blocks: usize,
}

impl TokenDictionary {
    /// Builds a dictionary over `alphabet`.
    ///
    /// Capacity is validated here so every `u64` label has a distinct codeword.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codeword`] when `block_size` is zero or the alphabet is
    /// too small to encode every `u64` label distinctly.
    pub fn new(block_size: usize, alphabet: SafeTokenAlphabet) -> Result<Self> {
        if block_size == 0 {
            return Err(Error::Codeword {
                message: "block size must be greater than zero".to_string(),
            });
        }
        validate_codeword_capacity(block_size, alphabet.len())?;

        let mut digest = Sha256::new();
        digest.update(CODEWORD_ALGORITHM.as_bytes());
        digest.update((block_size as u64).to_le_bytes());
        digest.update(alphabet.manifest().token_ids_digest_sha256.as_bytes());
        let manifest = TokenDictionaryManifest {
            block_size,
            codeword_algorithm: CODEWORD_ALGORITHM,
            alphabet: alphabet.manifest().clone(),
            dictionary_digest_sha256: lower_hex(&digest.finalize()),
        };
        Ok(Self {
            block_size,
            alphabet,
            manifest,
            salt: 0,
            unsalted_prefix_blocks: 0,
        })
    }

    /// XORs `salt` into every block after the first `unsalted_prefix_blocks`.
    ///
    /// The shared system-prompt and tool-catalog blocks stay identical across
    /// runs; everything after them is salted so a re-run never reuses KV
    /// cached by an earlier run. A zero salt changes nothing.
    #[must_use]
    pub fn with_salt(mut self, salt: u64, unsalted_prefix_blocks: usize) -> Self {
        self.salt = salt;
        self.unsalted_prefix_blocks = unsalted_prefix_blocks;
        self
    }

    /// The dictionary's provenance record.
    #[must_use]
    pub fn manifest(&self) -> &TokenDictionaryManifest {
        &self.manifest
    }

    /// Synthesizes the request's exact token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TokenSynthesis`] when the request's block size does not
    /// match the dictionary, or when its block labels do not produce exactly
    /// `input_tokens` tokens.
    pub fn synthesize(&self, request: &TraceRequest) -> Result<Vec<u32>> {
        if request.trace_block_size != self.block_size {
            return Err(Error::TokenSynthesis {
                message: format!(
                    "request {} block size {} does not match the token dictionary block size {}",
                    request.source_request_id, request.trace_block_size, self.block_size
                ),
            });
        }
        let mut tokens = Vec::with_capacity(request.input_tokens);
        for (index, hash) in request.input_sequence_hashes.iter().enumerate() {
            let hash = if index < self.unsalted_prefix_blocks {
                *hash
            } else {
                hash ^ self.salt
            };
            let codeword = make_codeword(hash, self.block_size, &self.alphabet);
            let remaining = request.input_tokens - tokens.len();
            tokens.extend_from_slice(&codeword[..remaining.min(self.block_size)]);
            if tokens.len() == request.input_tokens {
                break;
            }
        }
        if tokens.len() != request.input_tokens {
            return Err(Error::TokenSynthesis {
                message: format!(
                    "request {} produced {} tokens, expected {}",
                    request.source_request_id,
                    tokens.len(),
                    request.input_tokens
                ),
            });
        }
        Ok(tokens)
    }
}

/// Validates that a `block_size`-digit base-`alphabet_size` codeword covers
/// every `u64` label without collisions.
fn validate_codeword_capacity(block_size: usize, alphabet_size: usize) -> Result<()> {
    let mut capacity = 1_u128;
    for _ in 0..block_size {
        capacity = capacity.saturating_mul(alphabet_size as u128);
        if capacity > u64::MAX as u128 {
            // Already past the threshold, and a saturating multiply can only
            // hold or raise the value, so the remaining digits cannot change
            // the verdict. Returning here also keeps a large `block_size` from
            // spinning through multiplies that cannot move the value; this
            // is a public constructor, so the caller's `block_size` is not
            // necessarily one the profile validator already capped.
            return Ok(());
        }
    }
    Err(Error::Codeword {
        message: format!(
            "a token alphabet of {alphabet_size} IDs and block size {block_size} cannot encode every u64 block hash without collisions"
        ),
    })
}

/// Turns a block label into a `block_size`-digit codeword.
///
/// The label is mixed with `splitmix64` and its digits are written
/// least-significant first, exactly as the oracle does. A `u64` needs only
/// seven base-1024 digits, while a normal KV block has 16 or more tokens;
/// big-endian digits would make the beginning of every short final block zero
/// and collapse unrelated partial blocks to the same dummy-token prefix.
fn make_codeword(hash: u64, block_size: usize, alphabet: &SafeTokenAlphabet) -> Vec<u32> {
    let base = alphabet.len() as u64;
    let mut value = splitmix64(hash);
    let mut digits = vec![0_usize; block_size];
    for digit in &mut digits {
        *digit = (value % base) as usize;
        value /= base;
    }
    debug_assert_eq!(value, 0);
    digits
        .into_iter()
        .map(|digit| alphabet.token(digit))
        .collect()
}

/// The oracle's `splitmix64` finalizer, reproduced exactly.
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: &str, input_tokens: usize, hashes: &[u64]) -> TraceRequest {
        TraceRequest {
            ordinal: 0,
            source_request_id: id.to_string(),
            input_tokens,
            output_tokens: 2,
            trace_block_size: 4,
            input_sequence_hashes: hashes.to_vec(),
            agent_context: None,
        }
    }

    fn alphabet() -> SafeTokenAlphabet {
        SafeTokenAlphabet::from_unverified_range(100, 65_536, &[]).unwrap()
    }

    /// A vocabulary of `0..count` with the given added tokens.
    fn vocabulary(count: u32, added: Vec<AddedToken>) -> TokenizerVocabulary {
        let vocab = (0..count)
            .map(|id| (format!("tok{id}"), id))
            .collect::<BTreeMap<_, _>>();
        TokenizerVocabulary::new("test", "00".repeat(32), vocab, added)
    }

    fn document(value: serde_json::Value) -> MetadataDocument {
        MetadataDocument::new("11".repeat(32), value)
    }

    /// All four metadata documents present, each empty unless overridden.
    fn metadata(
        generation_config: serde_json::Value,
        config: serde_json::Value,
        tokenizer_config: serde_json::Value,
        special_tokens_map: serde_json::Value,
    ) -> TokenizerMetadata {
        TokenizerMetadata {
            generation_config: Some(document(generation_config)),
            config: Some(document(config)),
            tokenizer_config: Some(document(tokenizer_config)),
            special_tokens_map: Some(document(special_tokens_map)),
        }
    }

    fn empty_metadata() -> TokenizerMetadata {
        metadata(
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
        )
    }

    #[test]
    fn alphabet_excludes_special_and_excluded_ids_and_sorts_and_truncates() {
        let vocabulary = vocabulary(
            8,
            vec![AddedToken {
                id: 4,
                content: "[SPECIAL]".to_string(),
                special: true,
            }],
        );
        let metadata = metadata(
            serde_json::json!({"eos_token_id": 5}),
            serde_json::json!({"bos_token_id": 6}),
            serde_json::json!({}),
            serde_json::json!({}),
        );
        let alphabet = SafeTokenAlphabet::from_tokenizer(vocabulary, metadata, 1024, &[7]).unwrap();
        assert_eq!(alphabet.token_ids(), &[0, 1, 2, 3]);
        assert_eq!(alphabet.manifest().token_count, 4);
        assert_eq!(alphabet.manifest().minimum_token_id, 0);
        assert_eq!(alphabet.manifest().maximum_token_id, 3);
        assert_eq!(alphabet.manifest().excluded_token_count, 4);
        assert!(alphabet.manifest().verified);
    }

    #[test]
    fn alphabet_truncates_to_the_limit() {
        let alphabet = SafeTokenAlphabet::from_tokenizer(
            vocabulary(100, Vec::new()),
            empty_metadata(),
            8,
            &[],
        )
        .unwrap();
        assert_eq!(alphabet.token_ids().len(), 8);
        assert_eq!(alphabet.token_ids(), &[0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn alphabet_manifest_digest_is_stable_across_map_order() {
        let forward = (0..16)
            .map(|id| (format!("tok{id}"), id))
            .collect::<BTreeMap<_, _>>();
        let mut reversed = BTreeMap::new();
        for id in (0..16).rev() {
            reversed.insert(format!("tok{id}"), id);
        }
        let first = SafeTokenAlphabet::from_tokenizer(
            TokenizerVocabulary::new("test", "00".repeat(32), forward, Vec::new()),
            empty_metadata(),
            1024,
            &[],
        )
        .unwrap();
        let second = SafeTokenAlphabet::from_tokenizer(
            TokenizerVocabulary::new("test", "00".repeat(32), reversed, Vec::new()),
            empty_metadata(),
            1024,
            &[],
        )
        .unwrap();
        assert_eq!(
            first.manifest().token_ids_digest_sha256,
            second.manifest().token_ids_digest_sha256
        );
        assert_eq!(first.token_ids(), second.token_ids());
    }

    #[test]
    fn alphabet_manifest_records_every_metadata_digest() {
        let alphabet = SafeTokenAlphabet::from_tokenizer(
            vocabulary(4, Vec::new()),
            empty_metadata(),
            1024,
            &[],
        )
        .unwrap();
        let digests = &alphabet.manifest().metadata_digest_sha256;
        assert_eq!(digests.len(), 4);
        for name in METADATA_FILE_NAMES {
            assert_eq!(digests.get(name), Some(&"11".repeat(32)));
        }
    }

    #[test]
    fn nested_text_config_ids_are_read_but_contents_are_not() {
        // `bos_token_id` inside `text_config` is read; a `bos_token` content
        // inside `text_config` is not.
        let vocabulary = vocabulary(
            8,
            vec![AddedToken {
                id: 3,
                content: "[BOS]".to_string(),
                special: false,
            }],
        );
        let metadata = metadata(
            serde_json::json!({"text_config": {"bos_token_id": 5}}),
            serde_json::json!({"text_config": {"bos_token": "[BOS]"}}),
            serde_json::json!({}),
            serde_json::json!({}),
        );
        let alphabet = SafeTokenAlphabet::from_tokenizer(vocabulary, metadata, 1024, &[]).unwrap();
        // 5 is excluded by the nested integer ID; 3 is not excluded because the
        // nested content is ignored.
        assert_eq!(alphabet.token_ids(), &[0, 1, 2, 3, 4, 6, 7]);
    }

    #[test]
    fn token_contents_exclude_ids_from_the_top_level() {
        let vocabulary = vocabulary(
            8,
            vec![AddedToken {
                id: 3,
                content: "[BOS]".to_string(),
                special: false,
            }],
        );
        let metadata = metadata(
            serde_json::json!({"bos_token": "[BOS]"}),
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
        );
        let alphabet = SafeTokenAlphabet::from_tokenizer(vocabulary, metadata, 1024, &[]).unwrap();
        assert_eq!(alphabet.token_ids(), &[0, 1, 2, 4, 5, 6, 7]);
    }

    #[test]
    fn missing_metadata_document_is_a_typed_refusal() {
        let mut metadata = empty_metadata();
        metadata.config = None;
        let error =
            SafeTokenAlphabet::from_tokenizer(vocabulary(4, Vec::new()), metadata, 1024, &[])
                .unwrap_err();
        match error {
            Error::TokenAlphabet { message } => {
                assert!(message.contains("config.json"), "{message}");
            }
            other => panic!("expected TokenAlphabet, got {other:?}"),
        }
    }

    #[test]
    fn alphabet_below_two_tokens_is_refused() {
        let error = SafeTokenAlphabet::from_tokenizer(
            vocabulary(1, Vec::new()),
            empty_metadata(),
            1024,
            &[],
        )
        .unwrap_err();
        assert!(matches!(error, Error::TokenAlphabet { .. }));
    }

    #[test]
    fn limit_below_two_is_refused() {
        let error =
            SafeTokenAlphabet::from_tokenizer(vocabulary(4, Vec::new()), empty_metadata(), 1, &[])
                .unwrap_err();
        assert!(matches!(error, Error::TokenAlphabet { .. }));
    }

    #[test]
    fn splitmix64_matches_known_vectors() {
        assert_eq!(splitmix64(0), 0xe220_a839_7b1d_cdaf);
        assert_eq!(splitmix64(1), 0x910a_2dec_8902_5cc1);
        assert_eq!(splitmix64(2), 0x9758_35de_1c97_56ce);
        assert_eq!(splitmix64(11), 0x50f5_647d_2380_309d);
        assert_eq!(splitmix64(0x5eed), 0x09f1_fd9d_03f0_a9b4);
        assert_eq!(splitmix64(u64::MAX), 0xe4d9_7177_1b65_2c20);
    }

    #[test]
    fn codeword_digits_are_least_significant_first() {
        let alphabet = SafeTokenAlphabet::from_unverified_range(1000, 1024, &[]).unwrap();
        let codeword = make_codeword(11, 16, &alphabet);
        assert_eq!(codeword.len(), 16);
        // The first eight base-1024 digits of splitmix64(11), least significant
        // first, offset by the alphabet's base ID of 1000.
        let expected = [157, 12, 568, 500, 356, 61, 5, 0];
        for (index, digit) in expected.iter().enumerate() {
            assert_eq!(codeword[index], 1000 + digit);
        }
        // Reconstructing the value from the digits recovers splitmix64(11).
        let mut value = 0_u64;
        let mut scale = 1_u64;
        for token in &codeword {
            value += u64::from(token - 1000) * scale;
            scale = scale.wrapping_mul(1024);
        }
        assert_eq!(value, splitmix64(11));
    }

    #[test]
    fn codewords_are_injective_over_extreme_hashes() {
        let alphabet = alphabet();
        let low = make_codeword(0, 4, &alphabet);
        let high = make_codeword(u64::MAX, 4, &alphabet);
        assert_ne!(low, high);
        assert_eq!(low.len(), 4);
        assert_eq!(high.len(), 4);
    }

    #[test]
    fn partial_blocks_use_hash_entropy_from_the_first_token() {
        let alphabet = SafeTokenAlphabet::from_unverified_range(100, 1024, &[]).unwrap();
        let first = make_codeword(11, 16, &alphabet);
        let second = make_codeword(22, 16, &alphabet);
        assert_ne!(first[0], second[0]);
        assert_ne!(&first[..4], &second[..4]);
    }

    #[test]
    fn rejects_insufficient_codeword_capacity() {
        let alphabet = SafeTokenAlphabet::from_unverified_range(0, 2, &[]).unwrap();
        let error = TokenDictionary::new(16, alphabet).unwrap_err();
        assert!(matches!(error, Error::Codeword { .. }));
    }

    #[test]
    fn rejects_zero_block_size() {
        let error = TokenDictionary::new(0, alphabet()).unwrap_err();
        assert!(matches!(error, Error::Codeword { .. }));
    }

    #[test]
    fn preserves_shared_prefix_and_exact_length() {
        let first = request("a", 6, &[11, 22]);
        let second = request("b", 8, &[11, 33]);
        let dictionary = TokenDictionary::new(4, alphabet()).unwrap();
        let first_tokens = dictionary.synthesize(&first).unwrap();
        let second_tokens = dictionary.synthesize(&second).unwrap();

        assert_eq!(first_tokens.len(), 6);
        assert_eq!(second_tokens.len(), 8);
        assert_eq!(&first_tokens[..4], &second_tokens[..4]);
        assert_ne!(&first_tokens[4..], &second_tokens[4..6]);
    }

    #[test]
    fn salt_changes_content_after_the_unsalted_prefix_only() {
        let first = request("a", 12, &[11, 22, 33]);
        let second = request("b", 12, &[11, 22, 44]);
        let plain = TokenDictionary::new(4, alphabet()).unwrap();
        let salted = plain.clone().with_salt(0x5eed, 1);
        let plain_first = plain.synthesize(&first).unwrap();
        let salted_first = salted.synthesize(&first).unwrap();
        let salted_second = salted.synthesize(&second).unwrap();
        assert_eq!(&plain_first[..4], &salted_first[..4]);
        assert_ne!(&plain_first[4..], &salted_first[4..]);
        assert_eq!(&salted_first[..8], &salted_second[..8]);
        assert_ne!(&salted_first[8..], &salted_second[8..]);
        assert_eq!(
            plain.clone().with_salt(0, 0).synthesize(&first).unwrap(),
            plain_first
        );
    }

    #[test]
    fn synthesize_rejects_a_block_size_mismatch() {
        let dictionary = TokenDictionary::new(4, alphabet()).unwrap();
        let mut mismatched = request("a", 4, &[11]);
        mismatched.trace_block_size = 8;
        let error = dictionary.synthesize(&mismatched).unwrap_err();
        assert!(matches!(error, Error::TokenSynthesis { .. }));
    }

    #[test]
    fn synthesize_rejects_a_label_count_short_of_the_input_length() {
        let dictionary = TokenDictionary::new(4, alphabet()).unwrap();
        // Two labels cover only eight of twelve tokens.
        let error = dictionary
            .synthesize(&request("a", 12, &[11, 22]))
            .unwrap_err();
        assert!(matches!(error, Error::TokenSynthesis { .. }));
    }

    #[test]
    fn dictionary_manifest_is_stable() {
        let first = TokenDictionary::new(4, alphabet()).unwrap();
        let second = TokenDictionary::new(4, alphabet()).unwrap();
        assert_eq!(
            first.manifest().dictionary_digest_sha256,
            second.manifest().dictionary_digest_sha256
        );
        assert_eq!(first.manifest().codeword_algorithm, CODEWORD_ALGORITHM);
        assert_eq!(first.manifest().block_size, 4);
    }

    #[test]
    fn metadata_added_tokens_decoder_specials_are_excluded() {
        // As the oracle does, an `added_tokens_decoder` entry marked special
        // inside any metadata document excludes its ID even when the
        // tokenizer's own added tokens do not list it. Non-special entries and
        // non-numeric keys exclude nothing, and only the top level is read.
        let metadata = metadata(
            serde_json::json!({}),
            serde_json::json!({"text_config": {"added_tokens_decoder": {
                "1": {"content": "tok1", "special": true}
            }}}),
            serde_json::json!({"added_tokens_decoder": {
                "5": {"content": "tok5", "special": true},
                "6": {"content": "tok6", "special": false},
                "x": {"content": "tok7", "special": true}
            }}),
            serde_json::json!({}),
        );
        let alphabet =
            SafeTokenAlphabet::from_tokenizer(vocabulary(8, Vec::new()), metadata, 1024, &[])
                .unwrap();
        assert_eq!(alphabet.token_ids(), &[0, 1, 2, 3, 4, 6, 7]);
        assert_eq!(alphabet.manifest().excluded_token_count, 1);
    }

    #[test]
    fn tokenizer_alphabet_excludes_special_tokens() {
        // Mirrors the oracle's own test: a WordLevel vocab that also contains
        // the added special token `[EOS]`, excluded by `eos_token_id`.
        let vocab = [
            ("a".to_string(), 0_u32),
            ("b".to_string(), 1),
            ("c".to_string(), 2),
            ("[EOS]".to_string(), 3),
        ]
        .into_iter()
        .collect::<BTreeMap<_, _>>();
        let vocabulary = TokenizerVocabulary::new(
            "test",
            "00".repeat(32),
            vocab,
            vec![AddedToken {
                id: 3,
                content: "[EOS]".to_string(),
                special: true,
            }],
        );
        let metadata = metadata(
            serde_json::json!({"eos_token_id": 3}),
            serde_json::json!({}),
            serde_json::json!({}),
            serde_json::json!({}),
        );
        let alphabet = SafeTokenAlphabet::from_tokenizer(vocabulary, metadata, 16, &[]).unwrap();
        assert_eq!(alphabet.token_ids(), &[0, 1, 2]);
        assert!(alphabet.manifest().verified);
        assert_eq!(alphabet.manifest().excluded_token_count, 1);
    }
}
