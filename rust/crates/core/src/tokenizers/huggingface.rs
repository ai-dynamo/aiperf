// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local Hugging Face `tokenizer.json` tokenizer implementation.
//!
//! Encoding, decoding, and vocab introspection all run through
//! `dynamo-tokenizers` (`ai-dynamo/frontend-crates`), which wraps the HF
//! `tokenizers` library — token ids are byte-identical to a direct
//! `tokenizers` load. Chat templates render strictly, as transformers does,
//! through [`StrictChatTemplate`].

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::SystemTime;

use dynamo_tokenizers::HuggingFaceTokenizer as DynamoHuggingFaceTokenizer;
use dynamo_tokenizers::traits::{Decoder as _, Encoder as _, Tokenizer as _};
use serde_json::Value;

use crate::model::exchange::ChatTemplateRequest;
#[cfg(test)]
use crate::model::exchange::PreparedChatTemplate;
use crate::model::exchange::TextEncoder;
use crate::model::exchange::TextTokenizer;
use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;
use crate::model::exchange::select_block_separation_token_id;
use crate::tokenizers::chat_template::StrictChatTemplate;
use crate::tokenizers::class_pipeline::ClassPipeline;
use crate::tokenizers::decode_cleanup::{DecodeCleanup, DecoderModel};
use crate::tokenizers::encoding_cache::BoundaryTextEncoder;
use crate::tokenizers::huggingface_encoding_cache;
use crate::tokenizers::metadata::{MAX_METADATA_BYTES, MAX_TOKENIZER_FILE_BYTES, read_bounded};

/// Dense per-id byte table for ByteLevel-decoded pipelines.
///
/// The `tokenizers` 0.23 ByteLevel decoder maps each token's characters
/// through the GPT-2 byte-to-unicode table (a token with any unmapped
/// character falls back to its raw UTF-8 bytes), concatenates, and lossy
/// repairs UTF-8 once. That rule is per-token composable, so a precomputed
/// id→bytes table plus one concatenation reproduces it exactly without the
/// library's per-token `String` round-trips. Built only when the effective
/// decoder is exactly `ByteLevel` (its `decode_chain` reads no configuration)
/// and cleanup is verbatim; every other pipeline keeps the library decode.
struct DenseByteDecoder {
    /// `None` entries are ids no source named (gap ids): decoding them defers
    /// to the library path, which silently drops unknown ids (tokenizers 0.23
    /// `decode` filter-maps them away), so behavior is preserved exactly.
    tokens: Vec<Option<Box<[u8]>>>,
}

impl DenseByteDecoder {
    /// The GPT-2 byte→unicode assignment (`bytes_char` in
    /// `tokenizers::pre_tokenizers::byte_level`, version-pinned by the
    /// allowlist's dependency-source test): printable/upper Latin-1 ranges map
    /// to themselves, every other byte to 256+n in ascending order.
    #[expect(
        clippy::expect_used,
        reason = "invariant: every byte-level char is below 512, a valid Unicode scalar"
    )]
    fn char_to_byte() -> std::collections::HashMap<char, u8> {
        // `bytes_char`: bytes in the printable/Latin-1 ranges map to the same
        // char; every other byte maps to char 256+n in ascending byte order.
        let mut bytes: Vec<u32> = (b'!'..=b'~')
            .chain(b'\xA1'..=b'\xAC')
            .chain(b'\xAE'..=b'\xFF')
            .map(u32::from)
            .collect();
        let mut chars = bytes.clone();
        let mut n = 0;
        for byte in 0..=255u32 {
            if !bytes.contains(&byte) {
                bytes.push(byte);
                chars.push(256 + n);
                n += 1;
            }
        }
        bytes
            .into_iter()
            .zip(chars)
            .map(|(byte, ch)| {
                (
                    char::from_u32(ch).expect("byte-level chars are valid UTF-32"),
                    byte as u8,
                )
            })
            .collect()
    }

    /// One token's wire bytes: the char-mapped bytes when every character is
    /// in the byte-level alphabet, else the token's raw UTF-8 bytes (the
    /// library's all-or-nothing fallback).
    fn token_bytes(token: &str, char_to_byte: &std::collections::HashMap<char, u8>) -> Box<[u8]> {
        let mut bytes = Vec::with_capacity(token.len());
        for ch in token.chars() {
            let Some(&byte) = char_to_byte.get(&ch) else {
                return token.as_bytes().into();
            };
            bytes.push(byte);
        }
        bytes.into()
    }

    fn build(raw: &tokenizers::Tokenizer) -> Self {
        let char_to_byte = Self::char_to_byte();
        let size = raw.get_vocab_size(true);
        let mut tokens = Vec::with_capacity(size);
        for id in 0..size {
            tokens.push(
                raw.id_to_token(id as u32)
                    .map(|token| Self::token_bytes(&token, &char_to_byte)),
            );
        }
        Self { tokens }
    }

    fn decode(&self, token_ids: &[u32]) -> Option<String> {
        let mut bytes = Vec::with_capacity(token_ids.len().saturating_mul(4));
        for &id in token_ids {
            bytes.extend_from_slice(self.tokens.get(id as usize)?.as_ref()?);
        }
        Some(crate::tokenizers::lossy_string(bytes))
    }
}

/// Local Hugging Face `tokenizer.json` implementation.
///
/// Encoding, decoding, and vocab introspection all run through
/// `dynamo-tokenizers` (`ai-dynamo/frontend-crates`), which wraps the HF
/// `tokenizers` library — token ids are byte-identical to a direct
/// `tokenizers` load. Chat templates render strictly, as transformers does,
/// through [`StrictChatTemplate`].
pub struct HuggingFaceTokenizer {
    inner: DynamoHuggingFaceTokenizer,
    corpus_identity: Option<String>,
    has_piece_boundaries: bool,
    chat_template: Option<StrictChatTemplate>,
    name: String,
    /// The model directory, set only by [`Self::from_directory`].
    model_directory: Option<PathBuf>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    vocab_size: Option<u32>,
    allowed_random_token_ids: Option<Arc<[u32]>>,
    special_token_ids: Arc<[u32]>,
    /// Derived once from the effective vocabulary while loading.
    word_start_token_ids: Option<Arc<HashSet<u32>>>,
    block_separator: OnceLock<Option<u32>>,
    num_special_tokens_to_add: usize,
    /// Post-decode text cleanup resolved from the repository metadata.
    decode_cleanup: DecodeCleanup,
    /// Dense per-id byte table for exactly-`ByteLevel` decoders; the library
    /// decode path handles everything else.
    dense_decoder: Option<DenseByteDecoder>,
}

impl HuggingFaceTokenizer {
    /// Load a standalone `tokenizer.json` file.
    ///
    /// A bare `tokenizer.json` carries no special-token map or chat template, so
    /// BOS/EOS resolve to `None` and no chat template is loaded; use
    /// [`Self::from_directory`] to also read `tokenizer_config.json`.
    pub fn from_file(path: impl AsRef<Path>) -> TokenizerResult<Self> {
        let path = path.as_ref();
        let LoadedTokenizer {
            inner,
            base_vocab_size,
            corpus_identity,
            has_piece_boundaries,
            dense_decoder,
            word_start_token_ids,
            ..
        } = load_tokenizer(path, ClassPipeline::FromFile)?;
        let vocab_size = Some(base_vocab_size);
        let (special_token_ids, allowed_random_token_ids) =
            special_and_allowed_random_token_ids_of(&inner, base_vocab_size, path)?;
        let num_special_tokens_to_add = num_special_tokens_to_add_of(&inner, path)?;
        Ok(Self {
            inner,
            corpus_identity,
            has_piece_boundaries,
            chat_template: None,
            name: path.display().to_string(),
            model_directory: None,
            bos_token_id: None,
            eos_token_id: None,
            vocab_size,
            allowed_random_token_ids,
            special_token_ids,
            word_start_token_ids,
            block_separator: OnceLock::new(),
            num_special_tokens_to_add,
            decode_cleanup: DecodeCleanup::Verbatim,
            dense_decoder,
        })
    }

    /// Load `tokenizer.json` plus BOS/EOS declarations and the chat template from a
    /// model directory.
    ///
    /// The tokenizer class is selected as the oracle's `AutoTokenizer` selects it
    /// for this directory path, which is what it receives for a local or offline
    /// tokenizer; see [`Self::from_directory_with_name_or_path`].
    pub fn from_directory(path: impl AsRef<Path>) -> TokenizerResult<Self> {
        let directory = path.as_ref();
        Self::from_directory_with_name_or_path(directory, &directory.to_string_lossy())
    }

    /// Load a model directory as [`Self::from_directory`] does, selecting the
    /// tokenizer class for `name_or_path`: the string the oracle passes to
    /// `AutoTokenizer.from_pretrained`. Online that is the Hugging Face
    /// repository id the directory was downloaded from, and a few repository
    /// ids select the raw `tokenizer.json` pipeline by name
    /// (`MODEL_IDS_TO_TOKENIZERS_BACKEND`, for example
    /// `deepseek-ai/deepseek-r1-distill-*`). Spec-driven product loads pass
    /// the binding's lowered `name_or_path`; the tokenizer-coverage
    /// specification defines the repository-ID rules.
    pub fn from_directory_with_name_or_path(
        path: impl AsRef<Path>,
        name_or_path: &str,
    ) -> TokenizerResult<Self> {
        let directory = path.as_ref();
        let tokenizer_path = directory.join("tokenizer.json");
        let ClassConfigs {
            tokenizer_config,
            model_config,
            pipeline,
        } = ClassConfigs::read(directory, name_or_path)?;
        let LoadedTokenizer {
            inner,
            base_vocab_size,
            decoder_model,
            corpus_identity,
            has_piece_boundaries,
            dense_decoder,
            word_start_token_ids,
        } = load_tokenizer(&tokenizer_path, pipeline)?;
        let vocab_size = Some(base_vocab_size);
        let (special_token_ids, allowed_random_token_ids) =
            special_and_allowed_random_token_ids_of(&inner, base_vocab_size, &tokenizer_path)?;
        let num_special_tokens_to_add = num_special_tokens_to_add_of(&inner, &tokenizer_path)?;
        let mut tokenizer = Self {
            inner,
            corpus_identity,
            has_piece_boundaries,
            chat_template: None,
            name: directory.display().to_string(),
            model_directory: Some(directory.to_path_buf()),
            bos_token_id: None,
            eos_token_id: None,
            vocab_size,
            allowed_random_token_ids,
            special_token_ids,
            word_start_token_ids,
            block_separator: OnceLock::new(),
            num_special_tokens_to_add,
            decode_cleanup: DecodeCleanup::Verbatim,
            dense_decoder,
        };
        let special_tokens_map = read_json_file(&directory.join("special_tokens_map.json"));
        tokenizer.chat_template = StrictChatTemplate::load(
            directory,
            tokenizer_config.as_ref(),
            special_tokens_map.as_ref(),
        );
        tokenizer.decode_cleanup =
            DecodeCleanup::from_tokenizer_config(tokenizer_config.as_ref(), decoder_model);
        tokenizer.bos_token_id = resolve_special_token(
            directory,
            &tokenizer.inner,
            tokenizer_config.as_ref(),
            special_tokens_map.as_ref(),
            model_config.as_ref(),
            "bos",
        );
        tokenizer.eos_token_id = resolve_special_token(
            directory,
            &tokenizer.inner,
            tokenizer_config.as_ref(),
            special_tokens_map.as_ref(),
            model_config.as_ref(),
            "eos",
        );
        Ok(tokenizer)
    }

    /// The class pipeline [`Self::from_directory_with_name_or_path`] selects
    /// for this directory and `name_or_path` (the directory path when `None`),
    /// without building the tokenizer.
    ///
    /// This is a binding's class-selection identity for prepared-artifact
    /// compatibility: it uses the same class-selection logic as the load. Probing
    /// and loading each reread the configs, so a concurrent edit between them is
    /// not detected here.
    pub fn class_selection_identity(
        path: impl AsRef<Path>,
        name_or_path: Option<&str>,
    ) -> TokenizerResult<ClassPipeline> {
        let directory = path.as_ref();
        let name_or_path = match name_or_path {
            Some(name_or_path) => std::borrow::Cow::Borrowed(name_or_path),
            None => directory.to_string_lossy(),
        };
        Ok(ClassConfigs::read(directory, &name_or_path)?.pipeline)
    }

    /// Return the source path used for diagnostics.
    pub fn source_path(&self) -> PathBuf {
        PathBuf::from(&self.name)
    }
}

/// One loaded `tokenizer.json` and the raw-model facts read before the dynamo
/// wrapper takes ownership.
struct LoadedTokenizer {
    inner: DynamoHuggingFaceTokenizer,
    base_vocab_size: u32,
    decoder_model: DecoderModel,
    corpus_identity: Option<String>,
    has_piece_boundaries: bool,
    /// Present when the effective decoder is exactly `ByteLevel`: the dense
    /// per-id byte table that reproduces its decode without per-token
    /// allocation.
    dense_decoder: Option<DenseByteDecoder>,
    word_start_token_ids: Option<Arc<HashSet<u32>>>,
}

/// Load one `tokenizer.json` into the dynamo encode/decode/introspection
/// wrapper, returning it with the BASE vocabulary size (no added tokens).
///
/// The oracle's `Tokenizer.vocab_size` is transformers'
/// `get_vocab_size(with_added_tokens=False)`; the dynamo wrapper's
/// `vocab_size()` is the with-added count (the two differ when a repository
/// appends added tokens beyond its base vocab, e.g. Qwen3's 26). Loading the
/// raw tokenizer first captures the base size exactly once — the same file
/// parse the wrapper would do anyway — before the wrapper takes ownership —
/// along with the model family the decode cleanup gate needs. The tokenizer
/// class's own text pipeline, when it has one, replaces the file's before the
/// wrapper takes ownership.
fn load_tokenizer(path: &Path, pipeline: ClassPipeline) -> TokenizerResult<LoadedTokenizer> {
    let bytes = read_bounded(path, MAX_TOKENIZER_FILE_BYTES)?.ok_or_else(|| {
        TokenizerError::Load(format!(
            "loading tokenizer {}: file does not exist or is not a regular file",
            path.display()
        ))
    })?;
    let mut raw = tokenizers::Tokenizer::from_bytes(&bytes).map_err(|error| {
        TokenizerError::Load(format!("loading tokenizer {}: {error}", path.display()))
    })?;
    let base_vocab_size = u32::try_from(raw.get_vocab_size(false)).map_err(|error| {
        TokenizerError::Load(format!(
            "tokenizer {} base vocabulary size does not fit u32: {error}",
            path.display()
        ))
    })?;
    pipeline.apply(&mut raw)?;
    // The oracle's encode and batch-call defaults disable file-authored
    // padding and truncation. Keep those repository settings out of counts;
    // they are transport batching concerns, not properties of the input text.
    raw.with_padding(None);
    // Keep construction fallible rather than panicking if the backend contract
    // changes; `None` currently skips tokenizers' parameter validation.
    raw.with_truncation(None).map_err(|error| {
        TokenizerError::Load(format!("disabling tokenizer truncation: {error}"))
    })?;
    let decoder_model = match raw.get_model() {
        tokenizers::models::ModelWrapper::BPE(_) => DecoderModel::Bpe,
        _ => DecoderModel::Other,
    };
    let directory = path.parent().unwrap_or_else(|| Path::new(""));
    // Merge exactly once, then fingerprint and inspect the object that encode
    // actually uses. Re-reading a path later could authorize a different tree.
    dynamo_tokenizers::hf::merge_special_tokens_from_config(&mut raw, directory);
    let mut effective = serde_json::to_value(&raw)?;
    let corpus_identity = huggingface_encoding_cache::corpus_identity(&mut effective);
    let has_piece_boundaries = huggingface_encoding_cache::can_split(&effective);
    let dense_decoder =
        (effective["decoder"]["type"] == "ByteLevel").then(|| DenseByteDecoder::build(&raw));
    let word_start_token_ids = word_start_token_ids_of(&raw);
    Ok(LoadedTokenizer {
        inner: DynamoHuggingFaceTokenizer::from_tokenizer(raw),
        base_vocab_size,
        decoder_model,
        corpus_identity,
        has_piece_boundaries,
        dense_decoder,
        word_start_token_ids,
    })
}

/// Extract the oracle's word-start set from an effective Hugging Face vocab.
/// A marker alone or followed by whitespace is excluded; byte-level BPE spells
/// newline and tab as `Ċ` and `ĉ`, which are exclusions too.
fn word_start_token_ids_of(tokenizer: &tokenizers::Tokenizer) -> Option<Arc<HashSet<u32>>> {
    let ids: HashSet<u32> = tokenizer
        .get_vocab(true)
        .into_iter()
        .filter_map(|(piece, id)| {
            let mut chars = piece.chars();
            let first = chars.next()?;
            let second = chars.next()?;
            (matches!(first, '▁' | 'Ġ' | ' ')
                && !matches!(second, '▁' | 'Ġ' | ' ' | 'Ċ' | 'ĉ' | '\t' | '\n' | '\r'))
            .then_some(id)
        })
        .collect();
    (!ids.is_empty()).then(|| Arc::new(ids))
}

type SpecialAndAllowedRandomTokenIds = (Arc<[u32]>, Option<Arc<[u32]>>);

/// Return the backend special ids and the oracle's `valid_token_ids` pool:
/// base-vocab ids minus special tokens.
///
/// The base range excludes tokens appended as added tokens beyond the base
/// vocabulary (transformers' `vocab_size` never counts them), so a Qwen-style
/// repository's non-special added tokens never enter the sampling pool either,
/// exactly matching the oracle's `range(vocab_size) \ all_special_ids`.
fn special_and_allowed_random_token_ids_of(
    tokenizer: &DynamoHuggingFaceTokenizer,
    base_vocab_size: u32,
    path: &Path,
) -> TokenizerResult<SpecialAndAllowedRandomTokenIds> {
    let mut special_ids = tokenizer.special_token_ids().map_err(|error| {
        TokenizerError::Load(format!(
            "reading special token ids from {}: {error}",
            path.display()
        ))
    })?;
    special_ids.sort_unstable();
    special_ids.dedup();
    let special_ids: Arc<[u32]> = special_ids.into();
    let allowed = (0..base_vocab_size)
        .filter(|id| special_ids.binary_search(id).is_err())
        .collect::<Vec<_>>();
    Ok((special_ids, Some(allowed.into())))
}

fn num_special_tokens_to_add_of(
    tokenizer: &DynamoHuggingFaceTokenizer,
    path: &Path,
) -> TokenizerResult<usize> {
    tokenizer.num_special_tokens_added().map_err(|error| {
        TokenizerError::Load(format!(
            "reading special token count from {}: {error}",
            path.display()
        ))
    })
}

impl TextTokenizer for HuggingFaceTokenizer {
    fn create_preparation_counts(
        &self,
    ) -> Option<crate::model::exchange::PreparedContentCounts<'_>> {
        self.corpus_identity
            .as_ref()
            .map(|_| crate::model::exchange::PreparedContentCounts::new(self))
    }

    fn corpus_cache_key(&self) -> Option<std::borrow::Cow<'static, str>> {
        self.corpus_identity.clone().map(std::borrow::Cow::Owned)
    }

    fn create_encoder(&self) -> Option<Box<dyn TextEncoder + '_>> {
        self.has_piece_boundaries
            .then(|| Box::new(BoundaryTextEncoder::new(self)) as Box<dyn TextEncoder>)
    }

    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.inner
            .encode(text)
            .map(|encoding| encoding.token_ids().to_vec())
            .map_err(|error| TokenizerError::Encode(error.to_string()))
    }

    fn count(&self, text: &str) -> TokenizerResult<usize> {
        self.inner
            .encode(text)
            .map(|encoding| encoding.token_ids().len())
            .map_err(|error| TokenizerError::Encode(error.to_string()))
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.inner
            .encode_batch(texts)
            .map(|encodings| {
                encodings
                    .into_iter()
                    .map(|encoding| encoding.token_ids().to_vec())
                    .collect()
            })
            .map_err(|error| TokenizerError::Encode(error.to_string()))
    }

    /// The tokenizers crate's batch entry point keeps every `Encoding` — ids,
    /// token strings, offsets, masks — alive until the whole batch is
    /// collected, while the scalar `encode` drops each one as soon as its ids
    /// are copied. On a short single-turn corpus that retained peak state costs
    /// more than the batch saves, so composers use the serial per-text loop.
    fn prefers_batch_encode(&self) -> bool {
        false
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        // The dense table reproduces the ByteLevel decode exactly (per-token
        // bytes, one lossy UTF-8 pass); gap ids keep the library error path.
        if self.decode_cleanup == DecodeCleanup::Verbatim
            && let Some(dense) = &self.dense_decoder
            && let Some(text) = dense.decode(token_ids)
        {
            return Ok(text);
        }
        self.inner
            .decode(token_ids, false)
            .map(|text| self.decode_cleanup.apply(text.into()))
            .map_err(|error| TokenizerError::Decode(error.to_string()))
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    fn vocab_size(&self) -> Option<u32> {
        self.vocab_size
    }

    fn allowed_random_token_ids(&self) -> Option<Arc<[u32]>> {
        self.allowed_random_token_ids.clone()
    }

    fn word_start_token_ids(&self) -> Option<Arc<HashSet<u32>>> {
        self.word_start_token_ids.clone()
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

    fn num_special_tokens_to_add(&self) -> usize {
        self.num_special_tokens_to_add
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn model_directory(&self) -> Option<&Path> {
        self.model_directory.as_deref()
    }

    fn has_dynamic_chat_template(&self) -> bool {
        self.chat_template
            .as_ref()
            .is_some_and(StrictChatTemplate::is_dynamic)
    }

    fn apply_prepared_chat_template(
        &self,
        request: &ChatTemplateRequest,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Ok(self.render_and_encode(
            &request.messages,
            request.add_generation_prompt,
            request.captured_at,
        ))
    }

    fn encode_prompt_template(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
        at: SystemTime,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        let Some(template) = &self.chat_template else {
            return Ok(None);
        };
        let rendered = template
            .render(messages, add_generation_prompt, at)
            .ok_or_else(|| TokenizerError::Encode("chat-template rendering failed".into()))?;
        self.encode(&rendered)
            .map(Some)
            .map_err(|_| TokenizerError::Encode("chat-template token encoding failed".into()))
    }

    fn render_chat_template(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
    ) -> TokenizerResult<Option<String>> {
        Ok(self.chat_template.as_ref().and_then(|template| {
            template.render(messages, add_generation_prompt, SystemTime::UNIX_EPOCH)
        }))
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Ok(self.render_and_encode(messages, add_generation_prompt, SystemTime::now()))
    }
}

impl HuggingFaceTokenizer {
    /// Render `messages` exactly as given and encode the result without
    /// automatic special tokens, as transformers' `apply_chat_template` does.
    /// `None` — the caller's bare-text fallback — when there is no template,
    /// the template raises, or encoding fails.
    fn render_and_encode(
        &self,
        messages: &[Value],
        add_generation_prompt: bool,
        now: SystemTime,
    ) -> Option<Vec<u32>> {
        let rendered = self
            .chat_template
            .as_ref()?
            .render(messages, add_generation_prompt, now)?;
        self.encode(&rendered).ok()
    }
}

/// Special-token curation keys: a `tokenizer_config.json` or
/// `special_tokens_map.json` that names any of these (non-null) curates the
/// tokenizer's own special-token set, which gates the `config.json` /
/// `generation_config.json` `{kind}_token_id` fallback in
/// [`resolve_special_token`].
const SPECIAL_TOKEN_CURATION_KEYS: &[&str] = &[
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
];

/// Whether a tokenizer-level metadata document curates any special tokens.
fn declares_special_token_curation(config: &Value) -> bool {
    SPECIAL_TOKEN_CURATION_KEYS
        .iter()
        .any(|key| config.get(key).is_some_and(|value| !value.is_null()))
}

/// Resolve a model's BOS or EOS token id from the HuggingFace metadata files.
///
/// Uses Hugging Face precedence: a `{kind}_token` string in
/// `tokenizer_config.json`, then in
/// `special_tokens_map.json`, then a numeric `{kind}_token_id` in `config.json` or
/// `generation_config.json` — where GPT-2-style repos (whose `tokenizer_config.json`
/// is only `{"model_max_length": …}`) declare theirs. `None` when no source names one.
///
/// The model-config fallback is gated on the tokenizer-level metadata carrying
/// NO special-token curation at all: `config.json`/`generation_config.json`
/// declare generation-time ids, not tokenizer-level ones, so a curated
/// tokenizer config's omissions are deliberate — transformers answers `None`
/// there (Qwen declares `eos_token` and `pad_token` but no `bos_token`, and
/// its tokenizer has no BOS although its `config.json` carries
/// `bos_token_id`). Residual: a repo whose tokenizer config is curated yet
/// whose Python tokenizer class declares a token the config omits still
/// resolves `None` here — the class attribute table is not visible to the
/// native loader.
fn resolve_special_token(
    directory: &Path,
    tokenizer: &DynamoHuggingFaceTokenizer,
    tokenizer_config: Option<&Value>,
    special_tokens_map: Option<&Value>,
    model_config: Option<&Value>,
    kind: &str,
) -> Option<u32> {
    let string_field = format!("{kind}_token");
    let id_field = format!("{kind}_token_id");

    if let Some(config) = tokenizer_config
        && let Some(id) = special_token_id(tokenizer, config, &string_field)
    {
        return Some(id);
    }
    if let Some(map) = special_tokens_map
        && let Some(id) = special_token_id(tokenizer, map, &string_field)
    {
        return Some(id);
    }

    let curated = tokenizer_config.is_some_and(declares_special_token_curation)
        || special_tokens_map.is_some_and(declares_special_token_curation);
    if curated {
        return None;
    }
    // The directory loader already parsed config.json for class selection. Only
    // direct callers without that value need the best-effort read.
    let fallback_model_config = model_config
        .is_none()
        .then(|| read_json_file(&directory.join("config.json")))
        .flatten();
    if let Some(id) = model_config
        .or(fallback_model_config.as_ref())
        .and_then(|config| config.get(&id_field))
        .and_then(numeric_token_id)
    {
        return Some(id);
    }
    read_json_file(&directory.join("generation_config.json"))
        .and_then(|config| config.get(&id_field).and_then(numeric_token_id))
}

const MAX_MODEL_CONFIG_BYTES: u64 = MAX_METADATA_BYTES;

/// The configs that select a directory's tokenizer class, and the selection.
struct ClassConfigs {
    /// `tokenizer_config.json`, which the load also reads for the chat
    /// template, decode cleanup and special tokens.
    tokenizer_config: Option<Value>,
    /// `config.json`, which selects the pipeline and supplies the final
    /// special-token ID fallback.
    model_config: Option<Value>,
    /// The class pipeline `tokenizer_config.json`, `config.json` and
    /// `name_or_path` select.
    pipeline: ClassPipeline,
}

impl ClassConfigs {
    /// Read `directory`'s tokenizer and model configs and select the class
    /// pipeline `AutoTokenizer.from_pretrained(name_or_path)` would apply.
    fn read(directory: &Path, name_or_path: &str) -> TokenizerResult<Self> {
        let config_path = directory.join("tokenizer_config.json");
        let tokenizer_config = match read_bounded(&config_path, MAX_METADATA_BYTES)? {
            Some(bytes) => Some(serde_json::from_slice::<Value>(&bytes).map_err(|error| {
                TokenizerError::Load(format!(
                    "failed to parse tokenizer config {}: {error}",
                    config_path.display()
                ))
            })?),
            None => match std::fs::symlink_metadata(&config_path) {
                Err(lookup) if lookup.kind() == std::io::ErrorKind::NotFound => None,
                Ok(_) => {
                    return Err(TokenizerError::Load(format!(
                        "tokenizer config {} is present but unreadable: {}",
                        config_path.display(),
                        unreadable_entry_reason(&config_path)
                    )));
                }
                Err(lookup) => {
                    return Err(TokenizerError::Load(format!(
                        "reading tokenizer config {}: {lookup}",
                        config_path.display()
                    )));
                }
            },
        };
        let model_config = read_model_config(&directory.join("config.json"))?;
        let pipeline = ClassPipeline::from_repository_configs(
            tokenizer_config.as_ref(),
            model_config.as_ref(),
            name_or_path,
        );
        Ok(Self {
            tokenizer_config,
            model_config,
            pipeline,
        })
    }
}

/// Read the semantics-bearing model config without mistaking a present but
/// unreadable, oversized, or malformed file for a genuinely absent one.
fn read_model_config(path: &Path) -> TokenizerResult<Option<Value>> {
    let bytes = match read_bounded(path, MAX_MODEL_CONFIG_BYTES)? {
        Some(bytes) => bytes,
        None => {
            // A dangling symlink (a damaged cache snapshot) also opens as
            // `NotFound`; only a path with no directory entry is absent.
            return match std::fs::symlink_metadata(path) {
                Err(lookup) if lookup.kind() == std::io::ErrorKind::NotFound => Ok(None),
                _ => Err(TokenizerError::Load(format!(
                    "model config {} is present but unreadable: {}",
                    path.display(),
                    unreadable_entry_reason(path)
                ))),
            };
        }
    };
    serde_json::from_slice::<Value>(&bytes)
        .map(Some)
        .map_err(|error| {
            TokenizerError::Load(format!(
                "failed to parse model config {}: {error}",
                path.display()
            ))
        })
}

/// Why a path that still has a directory entry read as absent, derived from
/// metadata alone.
///
/// [`read_bounded`] uses a nonblocking open and descriptor validation for a
/// nonregular entry, so this reason must never come from a second blocking
/// `File::open`: that would reintroduce exactly the hang the reader avoids.
fn unreadable_entry_reason(path: &Path) -> String {
    match std::fs::metadata(path) {
        // The caller already established there is a directory entry, so a
        // follow-through `NotFound` is a dangling symlink: a damaged snapshot.
        // Its OS cause is carried through so the damage stays diagnosable.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            format!("it is a dangling symlink ({error})")
        }
        Err(error) => error.to_string(),
        Ok(metadata) if !metadata.is_file() => "it is not a regular file".to_owned(),
        // A regular file that still read as absent was swapped or removed
        // between the bounded read's own stat and its open.
        Ok(_) => "it changed while being read".to_owned(),
    }
}

/// Read and parse a best-effort JSON metadata file, ignoring a missing or
/// invalid one.
///
/// A file that is present but unreadable or past the read bound is a different
/// case from an absent one, so it warns before degrading: silently treating a
/// valid-but-oversized `special_tokens_map.json` as absent would change the
/// resolved special-token ids without any signal.
fn read_json_file(path: &Path) -> Option<Value> {
    let bytes = match read_bounded(path, MAX_METADATA_BYTES) {
        Ok(bytes) => bytes?,
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                %error,
                "ignoring unreadable tokenizer metadata; its declarations are not applied"
            );
            return None;
        }
    };
    serde_json::from_slice(&bytes).ok()
}

/// Extract a numeric token id, tolerating the array form some
/// `generation_config.json` files use for `eos_token_id`.
fn numeric_token_id(value: &Value) -> Option<u32> {
    match value {
        Value::Array(items) => items.iter().find_map(numeric_token_id),
        _ => u32::try_from(value.as_u64()?).ok(),
    }
}

/// Resolve a special-token *string* declaration (`tokenizer_config.json` /
/// `special_tokens_map.json`) to its id.
///
/// Accepts either a bare string token or an `AddedToken`-style object with a
/// `content` field, then resolves it to an id via `tokenizer`.
fn special_token_id(
    tokenizer: &DynamoHuggingFaceTokenizer,
    config: &Value,
    field: &str,
) -> Option<u32> {
    let value = config.get(field)?;
    let token = match value {
        Value::String(token) => token.as_str(),
        Value::Object(object) => object.get("content")?.as_str()?,
        _ => return None,
    };
    // A lookup failure here (unsupported backend, or genuinely absent from
    // the vocab) is equivalent for this purpose: no id to declare. The HF
    // backend this crate constructs never actually returns `Err` here, so
    // the branch below is unreachable today; it stays fail-open so a future
    // backend that legitimately can't look up tokens degrades the same way
    // a genuine vocab miss already does, rather than failing construction.
    tokenizer.token_to_id(token).unwrap_or_else(|error| {
        tracing::debug!(%error, %field, "special token lookup unsupported by tokenizer backend");
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte-level BPE fixture: the full byte alphabet plus a few merges, a
    /// `ByteLevel` decoder, and one added token whose non-alphabet character
    /// exercises the decoder's raw-UTF-8 fallback.
    fn write_bytelevel_fixture(directory: &Path) -> PathBuf {
        use std::collections::BTreeMap;
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let mut vocab: BTreeMap<String, u32> = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .collect();
        for (index, [a, b]) in [["A", "l"], ["Al", "p"], ["Ġ", "Alpha"]].iter().enumerate() {
            vocab.insert(format!("{a}{b}"), 256 + index as u32);
        }
        let value = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 259, "content": "<特|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []}
        });
        let path = directory.join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        path
    }

    fn write_combined_file_settings(directory: &Path) {
        let path = directory.join("tokenizer.json");
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["padding"] = serde_json::json!({"strategy":{"Fixed":64},
            "direction":"Right","pad_to_multiple_of":null,
            "pad_id":32,"pad_type_id":0,"pad_token":"A"});
        value["truncation"] = serde_json::json!({
            "max_length":2,"stride":0,"strategy":"LongestFirst","direction":"Right"
        });
        value["post_processor"] = serde_json::json!({
            "type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true
        });
        std::fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
    }

    #[test]
    fn combined_file_settings_preserve_bpe_piece_memoization() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        write_combined_file_settings(directory.path());
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        let mut memoized = tokenizer
            .create_encoder()
            .expect("cleared file settings must preserve BPE piece memoization");
        let direct = tokenizer.encode("Alpha Beta").unwrap();
        let first = memoized.encode("Alpha Beta").unwrap();
        let reused = memoized.encode("Beta Alpha").unwrap();
        assert_eq!((direct, first), (RAW_IDS[0].to_vec(), RAW_IDS[0].to_vec()));
        assert_eq!(reused, [33, 68, 83, 64, 220, 32, 75, 79, 71, 64]);
    }

    #[test]
    fn combined_file_settings_preserve_rebuilt_class_ids() {
        let directory = tempfile::tempdir().unwrap();
        write_class_fixture(
            directory.path(),
            Some(r#"{"model_type":"qwen2"}"#),
            Some(r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#),
        );
        write_combined_file_settings(directory.path());
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_oracle_ids(&tokenizer, QWEN2_IDS, "qwen2 with combined file settings");
    }

    #[test]
    fn combined_file_settings_preserve_chat_template_ids() {
        let directory = tempfile::tempdir().unwrap();
        write_class_fixture(
            directory.path(),
            Some(r#"{"model_type":"qwen2"}"#),
            Some(r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#),
        );
        write_combined_file_settings(directory.path());
        let config_path = directory.path().join("tokenizer_config.json");
        let mut config: Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["chat_template"] = Value::String("{{ messages[0]['content'] }}".into());
        std::fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let actual = tokenizer
            .apply_chat_template(
                &[serde_json::json!({"role":"user","content":"Alpha Beta"})],
                false,
            )
            .unwrap();
        assert_eq!(actual, Some(QWEN2_IDS[0].to_vec()));
    }

    /// Oracle-derived identity check: transformers 5.15.1 AutoTokenizer loaded
    /// this fixture (`config.json` model type `deepseek_v3`, Hub class
    /// `LlamaTokenizerFast`, no `auto_map`) as `TokenizersBackend`. For
    /// "Alpha Beta" it produced the ids asserted below, keeping the byte-level
    /// space token 220; the same fixture under model type `llama` loads as
    /// `LlamaTokenizer` and drops it (`[..., 64, 33, 68, 83, 64]`), so this
    /// input distinguishes the raw pipeline from the Llama rebuild. The native
    /// public tokenizer seam exposes ids but not offsets.
    #[test]
    fn deepseek_llama_fast_matches_oracle_raw_tokenizer_identity() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"model_type":"deepseek_v3"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(tokenizer.encode("Alpha").unwrap(), [32, 75, 79, 71, 64]);
        assert_eq!(
            tokenizer.encode("Alpha Beta").unwrap(),
            [32, 75, 79, 71, 64, 220, 33, 68, 83, 64]
        );
    }

    /// The same fixture under an ordinary Llama model type keeps the Llama
    /// rebuild; the oracle loads it as `LlamaTokenizer` with these ids.
    #[test]
    fn llama_model_type_keeps_the_llama_pipeline_with_oracle_ids() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"model_type":"llama"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(
            tokenizer.encode("Alpha Beta").unwrap(),
            [32, 75, 79, 71, 64, 33, 68, 83, 64]
        );
    }

    /// Token ids the pinned transformers 5.15.1 `AutoTokenizer` produced for
    /// [`write_bytelevel_fixture`] under each loaded class; probed once for this
    /// change with its oracle-locked `tokenizers` 0.22.2 and pinned here.
    /// `cafe\u{301}` separates the classes: the raw file has no normalizer, so
    /// the combining accent stays two bytes (136, 223), `Qwen2Tokenizer`'s NFC
    /// composes it (127, 102), and the Llama rebuild drops it with the spaces.
    const ORACLE_TEXTS: [&str; 3] = ["Alpha Beta", "cafe\u{301} Alpha", "x  1234"];
    const RAW_IDS: [&[u32]; 3] = [
        &[32, 75, 79, 71, 64, 220, 33, 68, 83, 64],
        &[66, 64, 69, 68, 136, 223, 220, 32, 75, 79, 71, 64],
        &[87, 220, 220, 16, 17, 18, 19],
    ];
    const QWEN2_IDS: [&[u32]; 3] = [
        &[32, 75, 79, 71, 64, 220, 33, 68, 83, 64],
        &[66, 64, 69, 127, 102, 220, 32, 75, 79, 71, 64],
        &[87, 220, 220, 16, 17, 18, 19],
    ];
    const LLAMA_IDS: [&[u32]; 3] = [
        &[32, 75, 79, 71, 64, 33, 68, 83, 64],
        &[66, 64, 69, 68, 32, 75, 79, 71, 64],
        &[87, 16, 17, 18, 19],
    ];

    /// Write the byte-level fixture with optional `config.json` and
    /// `tokenizer_config.json` bodies.
    fn write_class_fixture(
        directory: &Path,
        model_config: Option<&str>,
        tokenizer_config: Option<&str>,
    ) {
        write_bytelevel_fixture(directory);
        if let Some(model_config) = model_config {
            std::fs::write(directory.join("config.json"), model_config).unwrap();
        }
        if let Some(tokenizer_config) = tokenizer_config {
            std::fs::write(directory.join("tokenizer_config.json"), tokenizer_config).unwrap();
        }
    }

    fn assert_oracle_ids(tokenizer: &HuggingFaceTokenizer, expected: [&[u32]; 3], case: &str) {
        for (text, ids) in ORACLE_TEXTS.iter().zip(expected) {
            assert_eq!(tokenizer.encode(text).unwrap(), ids, "{case}: {text:?}");
        }
    }

    /// Every case loads as `Qwen2Tokenizer` in the oracle, which rebuilds its
    /// pipeline over the file's vocabulary; the raw pipeline would keep the
    /// decomposed accent.
    #[test]
    fn qwen2_tokenizer_cases_match_oracle_ids() {
        let llama_fast = r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#;
        for (case, model_config, tokenizer_config) in [
            (
                "qwen2 + LlamaTokenizerFast",
                Some(r#"{"model_type":"qwen2"}"#),
                Some(llama_fast),
            ),
            (
                "qwen2, no tokenizer_config.json",
                Some(r#"{"model_type":"qwen2"}"#),
                None,
            ),
            (
                "qwen2, no tokenizer class",
                Some(r#"{"model_type":"qwen2"}"#),
                Some(r#"{"legacy":true}"#),
            ),
            (
                "Qwen2Tokenizer, no config.json",
                None,
                Some(r#"{"tokenizer_class":"Qwen2Tokenizer"}"#),
            ),
            (
                "llama + Qwen2TokenizerFast",
                Some(r#"{"model_type":"llama"}"#),
                Some(r#"{"tokenizer_class":"Qwen2TokenizerFast"}"#),
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_class_fixture(directory.path(), model_config, tokenizer_config);
            let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
            assert_oracle_ids(&tokenizer, QWEN2_IDS, case);
        }

        // A generic-backend model type keeps the raw file whatever the class.
        let directory = tempfile::tempdir().unwrap();
        write_class_fixture(
            directory.path(),
            Some(r#"{"model_type":"deepseek_v3"}"#),
            Some(r#"{"tokenizer_class":"Qwen2TokenizerFast"}"#),
        );
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_oracle_ids(&tokenizer, RAW_IDS, "deepseek_v3 + Qwen2TokenizerFast");

        // `add_prefix_space` reaches the rebuilt ByteLevel pre-tokenizer.
        let directory = tempfile::tempdir().unwrap();
        write_class_fixture(
            directory.path(),
            Some(r#"{"model_type":"qwen2"}"#),
            Some(r#"{"tokenizer_class":"Qwen2Tokenizer","add_prefix_space":true}"#),
        );
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(
            tokenizer.encode("Alpha Beta").unwrap(),
            [220, 32, 75, 79, 71, 64, 220, 33, 68, 83, 64]
        );
        assert_eq!(
            tokenizer.encode("x  1234").unwrap(),
            [220, 87, 220, 220, 220, 16, 220, 17, 220, 18, 220, 19]
        );
    }

    /// The oracle loads a repository id on `MODEL_IDS_TO_TOKENIZERS_BACKEND` as
    /// `TokenizersBackend` (the raw file) and the same files under a directory
    /// path, as offline AIPerf passes them, by class. The oracle cases used a
    /// relative directory named after the repository id, which reaches the same
    /// `name_or_path` check as an online download.
    #[test]
    fn tokenizers_backend_repository_ids_select_the_raw_pipeline_with_oracle_ids() {
        let llama_fast = r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#;
        for (repository, model_type, by_class) in [
            (
                "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                r#"{"model_type":"llama"}"#,
                LLAMA_IDS,
            ),
            (
                "deepseek-ai/deepseek-coder-6.7b-instruct",
                r#"{"model_type":"llama"}"#,
                LLAMA_IDS,
            ),
            (
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
                r#"{"model_type":"qwen2"}"#,
                QWEN2_IDS,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_class_fixture(directory.path(), Some(model_type), Some(llama_fast));
            let online = HuggingFaceTokenizer::from_directory_with_name_or_path(
                directory.path(),
                repository,
            )
            .unwrap();
            assert_oracle_ids(&online, RAW_IDS, repository);
            let offline = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
            assert_oracle_ids(
                &offline,
                by_class,
                &format!("{repository} as a directory path"),
            );
        }

        // A DeepSeek id outside the patterns keeps the class lookup.
        let directory = tempfile::tempdir().unwrap();
        write_class_fixture(
            directory.path(),
            Some(r#"{"model_type":"llama"}"#),
            Some(llama_fast),
        );
        let other = HuggingFaceTokenizer::from_directory_with_name_or_path(
            directory.path(),
            "deepseek-ai/DeepSeek-V3-other",
        )
        .unwrap();
        assert_oracle_ids(&other, LLAMA_IDS, "non-matching repository id");
    }

    /// Write a byte-level-alphabet tokenizer whose BPE model fields are
    /// `model`'s, merged over a no-affix, no-unknown-token base.
    fn write_bpe_model_fixture(
        directory: &Path,
        extra_vocab: &[&str],
        model: serde_json::Value,
        added_tokens: serde_json::Value,
        pipeline: serde_json::Value,
    ) {
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let mut vocab: serde_json::Map<String, serde_json::Value> = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id.into()))
            .collect();
        for (offset, token) in extra_vocab.iter().enumerate() {
            vocab.insert((*token).to_owned(), (256 + offset).into());
        }
        let mut model_value = serde_json::json!({
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []
        });
        let mut value = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens, "normalizer": null, "post_processor": null,
        });
        for (key, field) in model.as_object().unwrap() {
            model_value[key] = field.clone();
        }
        for (key, field) in pipeline.as_object().unwrap() {
            value[key] = field.clone();
        }
        value["model"] = model_value;
        std::fs::write(
            directory.join("tokenizer.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
    }

    /// A file BPE with `continuing_subword_prefix: "x"` compiles merge
    /// `(a, b)` to target `a` (the prefix length is cut from `b`), so the raw
    /// file encodes `ab` as `[64]` and loses the `b`. Both oracle classes
    /// construct a fresh `BPE(vocab, merges, ...)` whose merge targets `ab`
    /// (256); pinned from transformers 5.15.1 / tokenizers 0.22.2:
    /// `Qwen2Tokenizer` encodes `"ab"` as `[256]` and `"cab ab"` as
    /// `[66, 256, 220, 256]`, `LlamaTokenizer` as `[256]` and
    /// `[66, 256, 256]`, both decoding back without loss. Resetting the clone's
    /// prefix kept the stale target while serializing like the rebuilt model,
    /// so the effective identity also aliased the two behaviours: the
    /// prefix-bearing file must hash and encode like a file that already
    /// states the rebuilt model.
    #[test]
    fn class_rebuild_compiles_merges_without_the_file_prefix() {
        fn write(directory: &Path, prefix: Option<&str>, model_type: &str) {
            write_bpe_model_fixture(
                directory,
                &["ab"],
                serde_json::json!({
                    "continuing_subword_prefix": prefix,
                    "merges": [["a", "b"]],
                }),
                serde_json::json!([]),
                serde_json::json!({
                    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                }),
            );
            let tokenizer_config = if model_type == "qwen2" {
                r#"{"tokenizer_class":"Qwen2Tokenizer"}"#
            } else {
                r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#
            };
            std::fs::write(
                directory.join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .unwrap();
            std::fs::write(directory.join("tokenizer_config.json"), tokenizer_config).unwrap();
        }

        for (model_type, cab_ab, cab_ab_decoded) in [
            ("qwen2", &[66_u32, 256, 220, 256][..], "cab ab"),
            ("llama", &[66_u32, 256, 256][..], "cabab"),
        ] {
            let prefixed = tempfile::tempdir().unwrap();
            write(prefixed.path(), Some("x"), model_type);
            let tokenizer = HuggingFaceTokenizer::from_directory(prefixed.path()).unwrap();
            assert_eq!(tokenizer.encode("ab").unwrap(), [256], "{model_type}");
            assert_eq!(tokenizer.encode("cab ab").unwrap(), cab_ab, "{model_type}");
            assert_eq!(tokenizer.decode(&[256]).unwrap(), "ab", "{model_type}");
            assert_eq!(
                tokenizer.decode(cab_ab).unwrap(),
                cab_ab_decoded,
                "{model_type}"
            );

            // The raw file keeps its prefix-compiled target.
            let raw =
                tokenizers::Tokenizer::from_file(prefixed.path().join("tokenizer.json")).unwrap();
            assert_eq!(raw.encode("ab", false).unwrap().get_ids(), [64]);

            let plain = tempfile::tempdir().unwrap();
            write(
                plain.path(),
                (model_type == "qwen2").then_some(""),
                model_type,
            );
            let reference = HuggingFaceTokenizer::from_directory(plain.path()).unwrap();
            assert_eq!(
                reference.encode("cab ab").unwrap(),
                cab_ab,
                "{model_type} reference"
            );
            let identity = tokenizer.corpus_cache_key();
            assert!(identity.is_some(), "{model_type}");
            assert_eq!(identity, reference.corpus_cache_key(), "{model_type}");
        }
    }

    /// A `##`-prefixed file whose merge `(a, ##b)` targets `ab` loads raw, but
    /// rebuilt without the prefix the merge needs `a##b`. Pinned from
    /// transformers 5.15.1 / tokenizers 0.22.2, for both classes:
    /// - `a##b` absent: the load fails with "Token `a##b` out of vocabulary".
    ///   Native must return that load error, not unwind. With only `##b` and
    ///   `ab` added, `a##b` is one byte longer than every vocabulary token, so
    ///   the pinned 0.23.2 builder panics unless the targets are checked first;
    ///   an unused longer `sentinel` token reaches the builder's own error path.
    /// - `a##b` only as an added token: the class builds its BPE from the model
    ///   vocabulary alone, so the load fails the same way.
    /// - `a##b` in the model vocabulary: the affixed file rebuilds and encodes
    ///   `"ab"` as `[64, 65]`.
    ///
    /// A raw load of each file stays valid.
    #[test]
    fn class_rebuild_with_a_missing_merge_target_fails_the_load() {
        let added_target = serde_json::json!([
            {"id": 258, "content": "a##b", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}
        ]);
        let missing: &[(&str, &[&str], serde_json::Value)] = &[
            ("one byte over", &["##b", "ab"], serde_json::json!([])),
            (
                "sentinel",
                &["##b", "ab", "sentinel"],
                serde_json::json!([]),
            ),
            ("added-token target", &["##b", "ab"], added_target),
        ];
        let valid: &[&str] = &["##b", "ab", "a##b"];
        for (model_type, tokenizer_config) in [
            ("qwen2", r#"{"tokenizer_class":"Qwen2Tokenizer"}"#),
            (
                "llama",
                r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
            ),
        ] {
            let write = |directory: &Path, extra_vocab: &[&str], added: serde_json::Value| {
                write_bpe_model_fixture(
                    directory,
                    extra_vocab,
                    serde_json::json!({
                        "continuing_subword_prefix": "##",
                        "merges": [["a", "##b"]],
                    }),
                    added,
                    serde_json::json!({
                        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    }),
                );
                let raw =
                    tokenizers::Tokenizer::from_file(directory.join("tokenizer.json")).unwrap();
                assert_eq!(raw.encode("ab", false).unwrap().get_ids(), [257]);
                std::fs::write(
                    directory.join("config.json"),
                    format!(r#"{{"model_type":"{model_type}"}}"#),
                )
                .unwrap();
                std::fs::write(directory.join("tokenizer_config.json"), tokenizer_config).unwrap();
            };
            for (name, extra_vocab, added) in missing {
                let directory = tempfile::tempdir().unwrap();
                write(directory.path(), extra_vocab, added.clone());
                let case = format!("{model_type}, {name}");
                let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
                    Ok(_) => panic!("{case}: the rebuild must fail the load"),
                    Err(error) => error.to_string(),
                };
                assert!(error.contains("a##b"), "{case}: {error}");
            }
            let directory = tempfile::tempdir().unwrap();
            write(directory.path(), valid, serde_json::json!([]));
            let tokenizer = HuggingFaceTokenizer::from_directory(directory.path())
                .unwrap_or_else(|error| panic!("{model_type}, valid affixed: {error}"));
            assert_eq!(tokenizer.encode("ab").unwrap(), [64, 65], "{model_type}");
        }
    }

    /// A class rebuild replaces only the model, so an added token outside the
    /// model vocabulary survives it. Pinned from transformers 5.15.1 /
    /// tokenizers 0.22.2: both `Qwen2Tokenizer` and `LlamaTokenizer` encode
    /// `"ab<extra>ab"` as `[256, 258, 256]` and decode it back.
    #[test]
    fn class_rebuild_keeps_added_tokens_outside_the_model_vocabulary() {
        for (model_type, tokenizer_config) in [
            ("qwen2", r#"{"tokenizer_class":"Qwen2Tokenizer"}"#),
            (
                "llama",
                r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_bpe_model_fixture(
                directory.path(),
                &["ab", "unused"],
                serde_json::json!({"continuing_subword_prefix": "x", "merges": [["a", "b"]]}),
                serde_json::json!([
                    {"id": 258, "content": "<extra>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ]),
                serde_json::json!({
                    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                    "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
                }),
            );
            std::fs::write(
                directory.path().join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .unwrap();
            std::fs::write(
                directory.path().join("tokenizer_config.json"),
                tokenizer_config,
            )
            .unwrap();
            let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
            let ids = tokenizer.encode("ab<extra>ab").unwrap();
            assert_eq!(ids, [256, 258, 256], "{model_type}");
            assert_eq!(
                tokenizer.decode(&ids).unwrap(),
                "ab<extra>ab",
                "{model_type}"
            );
        }
    }

    /// The primary tokenizer is remote input too: reject a known-oversize file
    /// at the public loader instead of letting `tokenizers` read it without a
    /// bound. A sparse file keeps the regression cheap in disk space.
    #[test]
    fn oversized_primary_tokenizer_fails_at_read_bound() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(512 * 1024 * 1024 + 1).unwrap();
        drop(file);

        let error = match HuggingFaceTokenizer::from_file(&path) {
            Ok(_) => panic!("an oversized primary tokenizer must fail closed"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("536870912-byte read bound"), "{error}");
    }

    /// A file whose own merge target is missing fails `from_file`, before any
    /// class rebuild runs; the oracle fails the same load for both classes
    /// ("Token `ab` out of vocabulary").
    #[test]
    fn raw_file_with_a_missing_merge_target_fails_before_the_class_rebuild() {
        for (model_type, tokenizer_config) in [
            ("qwen2", r#"{"tokenizer_class":"Qwen2Tokenizer"}"#),
            (
                "llama",
                r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_bpe_model_fixture(
                directory.path(),
                &[],
                serde_json::json!({"merges": [["a", "b"]]}),
                serde_json::json!([]),
                serde_json::json!({"pre_tokenizer": null, "decoder": null}),
            );
            assert!(
                tokenizers::Tokenizer::from_file(directory.path().join("tokenizer.json")).is_err()
            );
            std::fs::write(
                directory.path().join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .unwrap();
            std::fs::write(
                directory.path().join("tokenizer_config.json"),
                tokenizer_config,
            )
            .unwrap();
            let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
                Ok(_) => panic!("{model_type}: the file must fail to load"),
                Err(error) => error.to_string(),
            };
            assert!(!error.contains("model rebuild"), "{model_type}: {error}");
        }
    }

    /// The boundary-splitting encoder follows the rebuilt pipeline, not the
    /// file's: the Qwen2 rebuild (NFC, its regex split and a regex-free
    /// `ByteLevel`, empty affixes) is a proven layout, `add_prefix_space`
    /// prepends a space the split cannot place, and Llama's `Metaspace` has
    /// no proven cut.
    #[test]
    fn class_rebuild_encoder_availability_follows_the_rebuilt_pipeline() {
        for (case, model_type, tokenizer_config, has_encoder) in [
            (
                "qwen2",
                r#"{"model_type":"qwen2"}"#,
                r#"{"tokenizer_class":"Qwen2Tokenizer"}"#,
                true,
            ),
            (
                "qwen2 add_prefix_space",
                r#"{"model_type":"qwen2"}"#,
                r#"{"tokenizer_class":"Qwen2Tokenizer","add_prefix_space":true}"#,
                false,
            ),
            (
                "llama",
                r#"{"model_type":"llama"}"#,
                r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
                false,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_class_fixture(directory.path(), Some(model_type), Some(tokenizer_config));
            let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
            assert_eq!(tokenizer.create_encoder().is_some(), has_encoder, "{case}");
        }
    }

    /// `LlamaTokenizer` rebuilds its BPE without the file's `unk_token`: with
    /// `<unk>` in the file and no byte tokens, the oracle (transformers
    /// 5.15.1 / tokenizers 0.22.2) encodes `"a b"` as `[64, 65]`, dropping the
    /// unknown `▁` rather than emitting `<unk>` (256).
    #[test]
    fn llama_rebuild_drops_the_file_unknown_token_like_the_oracle() {
        let directory = tempfile::tempdir().unwrap();
        write_bpe_model_fixture(
            directory.path(),
            &["<unk>"],
            serde_json::json!({"unk_token": "<unk>", "fuse_unk": true, "byte_fallback": true}),
            serde_json::json!([
                {"id": 256, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ]),
            serde_json::json!({"pre_tokenizer": null, "decoder": null}),
        );
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"model_type":"llama"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"LlamaTokenizerFast","legacy":true}"#,
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(tokenizer.encode("a b").unwrap(), [64, 65]);
        assert_eq!(tokenizer.encode("ab").unwrap(), [64, 65]);
    }

    #[cfg(unix)]
    #[test]
    fn dangling_model_config_symlink_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::os::unix::fs::symlink(
            directory.path().join("missing-blob"),
            directory.path().join("config.json"),
        )
        .unwrap();

        let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
            Ok(_) => panic!("a dangling config.json symlink must not read as an absent config"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("present but unreadable"), "{error}");
        // The underlying OS cause stays in the message: a damaged cache
        // snapshot must be diagnosable, not just labelled unreadable.
        assert!(
            error.contains("No such file or directory"),
            "the OS cause must survive: {error}"
        );
    }

    #[test]
    fn malformed_model_config_fails_closed_instead_of_selecting_a_pipeline() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("config.json"),
            br#"{"model_type":"deepseek_v3""#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"LlamaTokenizerFast"}"#,
        )
        .unwrap();

        let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
            Ok(_) => panic!("a malformed model config must fail closed"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("config.json"),
            "the malformed semantics-bearing config must be named: {error}"
        );
    }

    #[test]
    fn missing_model_config_still_loads_a_tokenizer_only_repository() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class":"LlamaTokenizerFast"}"#,
        )
        .unwrap();

        assert!(HuggingFaceTokenizer::from_directory(directory.path()).is_ok());
    }

    #[test]
    fn oversized_model_config_fails_closed_at_the_read_bound() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("config.json"),
            super::super::metadata::oversized_valid_json_document(),
        )
        .unwrap();

        let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
            Ok(_) => panic!("an oversized model config must fail closed"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("read bound"), "{error}");
    }

    #[test]
    fn oversized_tokenizer_config_fails_at_the_read_bound() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            super::super::metadata::oversized_valid_json_document(),
        )
        .unwrap();

        let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
            Ok(_) => panic!("an oversized tokenizer config must fail closed"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("read bound"), "{error}");
    }

    /// A present nonregular tokenizer config is damaged, not absent: all three
    /// entry types fail closed before class selection can use a default.
    #[cfg(unix)]
    #[test]
    fn nonregular_tokenizer_config_fails_closed() {
        use std::os::unix::ffi::OsStrExt;
        for entry_kind in ["directory", "dangling-symlink", "fifo"] {
            let directory = tempfile::tempdir().unwrap();
            write_bytelevel_fixture(directory.path());
            let path = directory.path().join("tokenizer_config.json");
            match entry_kind {
                "directory" => std::fs::create_dir(&path).unwrap(),
                "dangling-symlink" => {
                    std::os::unix::fs::symlink(directory.path().join("missing"), &path).unwrap();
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
            let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
                Ok(_) => panic!("{entry_kind} tokenizer_config.json must fail closed"),
                Err(error) => error.to_string(),
            };
            assert!(
                error.contains("tokenizer_config.json") && error.contains("present but unreadable"),
                "{entry_kind}: {error}"
            );
        }
    }

    #[test]
    fn malformed_tokenizer_config_remains_fatal() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(directory.path().join("tokenizer_config.json"), b"{not json").unwrap();
        let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
            Ok(_) => panic!("malformed tokenizer_config.json must fail closed"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("tokenizer_config.json"), "{error}");
    }

    /// A `config.json` FIFO must fail the load without blocking.
    ///
    /// `read_bounded` opens nonblocking and revalidates the descriptor, so the
    /// present-but-unreadable diagnostic must be derived from metadata: a
    /// second blocking `File::open` purely to recover the OS error could wait
    /// forever for a writer. The load runs on a worker thread so a regression
    /// fails this test instead of hanging the suite.
    #[cfg(unix)]
    #[test]
    fn a_config_json_fifo_fails_without_blocking() {
        use std::os::unix::ffi::OsStrExt;
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        let path = directory.path().join("config.json");
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .expect("a tempdir path contains no interior NUL");
        // SAFETY: `c_path` is a valid NUL-terminated path and the mode is a
        // literal permission mask; `mkfifo` neither reads nor writes the
        // pointed-to bytes.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let root = directory.path().to_path_buf();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(
                HuggingFaceTokenizer::from_directory(&root)
                    .map(|_| ())
                    .map_err(|error| error.to_string()),
            );
        });
        let message = match receiver.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(Err(message)) => message,
            other => panic!("a config.json FIFO must fail the load without blocking: {other:?}"),
        };
        assert!(
            message.contains("config.json") && message.contains("present but unreadable"),
            "the FIFO must be reported as a present but unreadable model config: {message}"
        );
    }

    #[test]
    fn oversized_special_tokens_map_preserves_the_model_config_fallback() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::oversized_special_tokens_map_preserves_the_model_config_fallback"
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"bos_token_id":7}"#,
        )
        .unwrap();
        let path = directory.path().join("special_tokens_map.json");
        std::fs::write(
            &path,
            super::super::metadata::oversized_valid_json_document(),
        )
        .unwrap();
        assert!(
            read_bounded(&path, MAX_METADATA_BYTES)
                .unwrap_err()
                .to_string()
                .contains("read bound")
        );

        let (tokenizer, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            HuggingFaceTokenizer::from_directory(directory.path())
        });
        let tokenizer = tokenizer.expect("optional special-token metadata remains best effort");
        // The degraded fallback must be announced, not silent: deleting the
        // warning would restore silent degradation and this assertion is what
        // fails then. It must name the file whose declarations are dropped.
        assert!(
            logs.contains("special_tokens_map.json")
                && logs.contains("ignoring unreadable tokenizer metadata"),
            "the oversized special-token map must be reported by name: {logs:?}"
        );
        assert_eq!(
            tokenizer.bos_token_id(),
            Some(7),
            "the degraded path must fall back to the model config's bos_token_id"
        );
    }

    #[test]
    fn special_token_fallback_bounds_and_ignores_oversized_json() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::special_token_fallback_bounds_and_ignores_oversized_json"
            ),
            &[],
        ) {
            return;
        }
        for name in ["config.json", "generation_config.json"] {
            let directory = tempfile::tempdir().unwrap();
            let tokenizer_path = write_bytelevel_fixture(directory.path());
            let raw = tokenizers::Tokenizer::from_file(tokenizer_path.to_str().unwrap()).unwrap();
            let inner = DynamoHuggingFaceTokenizer::from_tokenizer(raw);
            let path = directory.path().join(name);
            std::fs::write(
                &path,
                super::super::metadata::oversized_valid_json_document(),
            )
            .unwrap();

            let error = read_bounded(&path, MAX_METADATA_BYTES)
                .unwrap_err()
                .to_string();
            assert!(error.contains("read bound"), "{name}: {error}");
            let (value, read_logs) =
                aiperf_test_support::tracing_capture::capture_logs(|| read_json_file(&path));
            assert!(value.is_none(), "{name}");
            assert!(
                read_logs.contains(name)
                    && read_logs.contains("ignoring unreadable tokenizer metadata"),
                "read_json_file must report the oversized {name} by name: {read_logs:?}"
            );
            let (resolved, resolve_logs) =
                aiperf_test_support::tracing_capture::capture_logs(|| {
                    resolve_special_token(directory.path(), &inner, None, None, None, "bos")
                });
            assert_eq!(
                resolved, None,
                "the best-effort {name} fallback must stay non-fatal"
            );
            assert!(
                resolve_logs.contains(name)
                    && resolve_logs.contains("ignoring unreadable tokenizer metadata"),
                "the degraded {name} fallback must be reported by name: {resolve_logs:?}"
            );
        }
    }

    #[test]
    fn bytelevel_block_separator_is_an_ordinary_newline() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        let newline = tokenizer.encode("\n").unwrap();
        assert_eq!(newline.len(), 1);
        assert!(!tokenizer.special_token_ids().unwrap().contains(&newline[0]));
        assert_eq!(tokenizer.decode(&newline).unwrap(), "\n");
        assert_eq!(
            tokenizer.block_separation_token_id().unwrap(),
            Some(newline[0])
        );
        assert!(tokenizer.block_separator.get().is_some());
        assert_eq!(
            tokenizer.block_separation_token_id().unwrap(),
            Some(newline[0])
        );
    }

    #[test]
    fn configured_special_newline_disables_bytelevel_block_separator() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        let path = directory.path().join("tokenizer.json");
        let newline = HuggingFaceTokenizer::from_file(&path)
            .unwrap()
            .encode("\n")
            .unwrap();
        assert_eq!(newline.len(), 1);
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"model_max_length":1024}"#,
        )
        .unwrap();

        for configure_bos in [true, false] {
            let config = if configure_bos {
                serde_json::json!({"bos_token_id": newline[0]})
            } else {
                serde_json::json!({"eos_token_id": newline[0]})
            };
            std::fs::write(
                directory.path().join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
            let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
            assert!(
                !tokenizer.special_token_ids().unwrap().contains(&newline[0]),
                "the backend enumeration deliberately omits the configured id"
            );
            assert_eq!(tokenizer.block_separation_token_id().unwrap(), None);
        }
    }

    #[test]
    fn sentencepiece_multitoken_newline_disables_block_separator() {
        let directory = tempfile::tempdir().unwrap();
        let fixture = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true, "split": true, "str_rep": "▁"},
            "post_processor": null,
            "decoder": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true, "split": true, "str_rep": "▁"},
            "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": false, "vocab": [["<unk>", 0.0], ["▁", 0.0], ["a", 0.0]]}
        });
        let path = directory.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&fixture).unwrap()).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();

        let newline = tokenizer.encode("\n").unwrap();
        assert!(
            newline.len() > 1,
            "the SentencePiece-style prefix must make this newline multi-token: {newline:?}"
        );
        assert_eq!(tokenizer.block_separation_token_id().unwrap(), None);
        assert!(tokenizer.block_separator.get().is_some());
    }

    #[test]
    fn vocabulary_word_starts_require_visible_text_after_a_marker() {
        let directory = tempfile::tempdir().unwrap();
        let pieces = [
            "<unk>",
            "▁",
            "▁▁",
            "▁alpha",
            "▁\talpha",
            "▁\nalpha",
            "▁\ralpha",
            "Ġ",
            "ĠĊ",
            "Ġĉ",
            "Ġbeta",
            " ",
            "  ",
            " gamma",
            " \tgamma",
            "alpha",
        ];
        let vocab: Vec<_> = pieces
            .iter()
            .map(|piece| ((*piece).to_owned(), 0.0))
            .collect();
        let fixture = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true, "split": true, "str_rep": "▁"},
            "post_processor": null,
            "decoder": {"type": "Metaspace", "replacement": "▁", "add_prefix_space": true, "split": true, "str_rep": "▁"},
            "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": false, "vocab": vocab}
        });
        let path = directory.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&fixture).unwrap()).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();

        let starts = tokenizer.word_start_token_ids().unwrap();
        let mut sorted: Vec<_> = starts.iter().copied().collect();
        sorted.sort_unstable();
        assert_eq!(sorted, [3, 10, 13]);
        assert!(Arc::ptr_eq(
            &starts,
            &tokenizer.word_start_token_ids().unwrap()
        ));

        let no_markers_dir = tempfile::tempdir().unwrap();
        write_minimal_wordlevel(no_markers_dir.path(), 100, "[IMEND]");
        let no_markers =
            HuggingFaceTokenizer::from_file(no_markers_dir.path().join("tokenizer.json")).unwrap();
        assert_eq!(no_markers.word_start_token_ids(), None);
    }

    #[test]
    fn oracle_huggingface_word_start_set_matches_with_whitespace_controls() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../contracts/dataset/v1/trace_hash_scalar_goldens.json"
        ))
        .unwrap();
        let oracle = &fixture["tokenizer_word_starts"]["huggingface"];
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&oracle["tokenizer_json"]).unwrap(),
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();
        let actual = tokenizer.word_start_token_ids().unwrap();
        let expected: HashSet<u32> = serde_json::from_value(oracle["ids"].clone()).unwrap();
        let excluded: HashSet<u32> =
            serde_json::from_value(oracle["excluded_ids"].clone()).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().all(|id| expected.contains(id)));
        // Each excluded id is a falsifier: admitting even one whitespace-only
        // marker would violate this exact oracle-set membership check.
        assert!(excluded.iter().all(|id| !actual.contains(id)));
    }

    #[test]
    fn bytelevel_word_starts_use_visible_gpt2_space_markers() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_bytelevel_fixture(directory.path());
        let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();
        let starts = tokenizer.word_start_token_ids().unwrap();
        assert!(starts.contains(&258), "ĠAlpha is a word start");
        assert!(!starts.iter().any(|id| *id != 258));
    }

    #[test]
    fn strict_prompt_template_failure_is_not_absence() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        let absent = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(
            absent
                .encode_prompt_template(&[], false, std::time::UNIX_EPOCH)
                .unwrap(),
            None
        );
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            "{{ raise_exception('private-template-content') }}",
        )
        .unwrap();
        let broken = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let error = broken
            .encode_prompt_template(&[], false, std::time::UNIX_EPOCH)
            .unwrap_err();
        assert!(matches!(error, TokenizerError::Encode(_)));
        assert!(!error.to_string().contains("private-template-content"));
    }

    #[test]
    fn strict_prompt_template_uses_only_the_supplied_instant() {
        let directory = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(directory.path());
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            "{{ strftime_now('%Y-%m-%d') }}",
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let epoch = std::time::UNIX_EPOCH;
        let next_day = epoch + std::time::Duration::from_secs(86400);
        let date = |at| {
            chrono::DateTime::<chrono::Local>::from(at)
                .format("%Y-%m-%d")
                .to_string()
        };
        let first = tokenizer.encode_prompt_template(&[], false, epoch).unwrap();
        let second = tokenizer
            .encode_prompt_template(&[], false, next_day)
            .unwrap();
        assert_eq!(first, Some(tokenizer.encode(&date(epoch)).unwrap()));
        assert_eq!(second, Some(tokenizer.encode(&date(next_day)).unwrap()));
        assert_ne!(first, second);
    }

    #[test]
    fn hugging_face_count_matches_encode_length_for_existing_fixtures() {
        let bytelevel = tempfile::tempdir().unwrap();
        write_bytelevel_fixture(bytelevel.path());
        let wordlevel = tempfile::tempdir().unwrap();
        write_minimal_wordlevel(wordlevel.path(), 100, "[IMEND]");
        let base = tempfile::tempdir().unwrap();
        write_base_fixture(base.path());
        let texts = [
            "",
            "hello",
            "user hello assistant",
            " \t\r\n",
            "Alpha café e\u{301} 中文 🦀",
            "\0hello\0",
            "<特|>",
            "Alpha<特|>中文<特|>",
            "[IMEND]",
            "hello[IMEND]hello",
        ];
        for directory in [&bytelevel, &wordlevel, &base] {
            for tokenizer in [
                HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap(),
                HuggingFaceTokenizer::from_directory(directory.path()).unwrap(),
            ] {
                for text in texts {
                    let expected_ids = tokenizer.encode(text).unwrap();
                    for _ in 0..2 {
                        assert_eq!(
                            tokenizer.count(text).unwrap(),
                            expected_ids.len(),
                            "fixture {}: {text:?}",
                            directory.path().display()
                        );
                    }
                    assert_eq!(tokenizer.encode(text).unwrap(), expected_ids);
                }
                assert_eq!(tokenizer.count("").unwrap(), 0);
            }
        }
        let tokenizer = HuggingFaceTokenizer::from_directory(bytelevel.path()).unwrap();
        assert_eq!(tokenizer.encode("<特|>").unwrap(), vec![259]);
        assert_eq!(tokenizer.count("<特|>").unwrap(), 1);
        let tokenizer = HuggingFaceTokenizer::from_directory(wordlevel.path()).unwrap();
        assert_eq!(tokenizer.encode("[IMEND]").unwrap(), vec![100]);
        assert_eq!(tokenizer.count("[IMEND]").unwrap(), 1);
    }

    #[test]
    fn hugging_face_count_preserves_encode_error_variant_and_message() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        let path = directory.path().join("tokenizer.json");
        let mut fixture: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        fixture["model"]["unk_token"] = Value::String("[MISSING_UNK]".into());
        std::fs::write(&path, serde_json::to_vec(&fixture).unwrap()).unwrap();
        for tokenizer in [
            HuggingFaceTokenizer::from_file(&path).unwrap(),
            HuggingFaceTokenizer::from_directory(directory.path()).unwrap(),
        ] {
            for text in ["unknown", "中文 🦀", "hello unknown"] {
                for _ in 0..2 {
                    match (
                        tokenizer.encode(text).unwrap_err(),
                        tokenizer.count(text).unwrap_err(),
                    ) {
                        (TokenizerError::Encode(expected), TokenizerError::Encode(actual)) => {
                            assert_eq!(actual, expected);
                            assert_eq!(
                                actual,
                                "Error tokenizing input: WordLevel error: Missing [UNK] token from the vocabulary"
                            );
                        }
                        errors => panic!("unexpected encode/count error variants: {errors:?}"),
                    }
                }
            }
            for text in ["", "hello"] {
                assert_eq!(
                    tokenizer.count(text).unwrap(),
                    tokenizer.encode(text).unwrap().len()
                );
            }
        }
    }

    #[test]
    fn bytelevel_dense_decode_matches_the_library_for_every_id_and_window() {
        let directory = tempfile::tempdir().unwrap();
        let path = write_bytelevel_fixture(directory.path());
        let tokenizer = HuggingFaceTokenizer::from_file(&path).unwrap();
        assert!(tokenizer.dense_decoder.is_some());
        let reference = tokenizers::Tokenizer::from_file(path.to_str().unwrap()).unwrap();

        // Every id in range: single-token decode equality, including the
        // added token with a non-alphabet character (raw-byte fallback).
        let mut rng_state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            rng_state = rng_state
                .wrapping_mul(0x6364136223846793)
                .wrapping_add(0x144269812322)
                >> 11;
            rng_state
        };
        let probe = |ids: &[u32]| {
            let expected = reference.decode(ids, false).map(|text| text.to_string());
            let expected = match expected {
                Ok(text) => Ok(DecodeCleanup::Verbatim.apply(text)),
                Err(error) => Err(error.to_string()),
            };
            let actual = tokenizer.decode(ids).map_err(|error| error.to_string());
            match (expected, actual) {
                (Ok(a), Ok(b)) => assert_eq!(a, b, "ids {ids:?}"),
                (Err(_), Err(_)) => {}
                (expected, actual) => panic!("ids {ids:?}: {expected:?} vs {actual:?}"),
            }
        };
        let with_added = reference.get_vocab_size(true);
        for id in 0..with_added as u32 {
            probe(&[id]);
        }
        // Random windows, including out-of-range ids (gap/error path).
        let maxlen = with_added as u64 + 8;
        for _ in 0..2000 {
            let len = (next() % 40) as usize;
            let window: Vec<u32> = (0..len).map(|_| (next() % maxlen) as u32).collect();
            probe(&window);
        }
        probe(&[u32::MAX]);
    }

    #[test]
    fn non_bytelevel_decoders_keep_the_library_path() {
        let directory = tempfile::tempdir().unwrap();
        write_minimal_wordlevel(directory.path(), 100, "[IMEND]");
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        assert!(tokenizer.dense_decoder.is_none());
    }

    // Oracle divergence: the oracle loads a repo
    // carrying only `tokenizer.model` + `tokenizer_config.json` when online
    // (transformers converts the SentencePiece proto, e.g. LlamaTokenizer).
    // The native HF backend has no SPM conversion path, so the same directory
    // must fail closed with an error naming the missing `tokenizer.json` —
    // never a silent wrong answer.
    #[test]
    fn sentencepiece_only_directory_fails_closed_naming_tokenizer_json() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer.model"),
            b"not a real proto",
        )
        .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"bos_token": "<s>", "eos_token": "</s>"}"#,
        )
        .unwrap();

        let error = match HuggingFaceTokenizer::from_directory(directory.path()) {
            Ok(_) => panic!("a sentencepiece-only directory must fail closed"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            message.contains("tokenizer.json"),
            "fail-closed error must name the missing tokenizer.json: {message}"
        );
    }

    #[test]
    fn hugging_face_batch_encoding_matches_scalar_order() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer.json"),
            r#"{
  "version":"1.0",
  "truncation":null,
  "padding":null,
  "added_tokens":[
    {"id":0,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
  ],
  "normalizer":null,
  "pre_tokenizer":{"type":"Whitespace"},
  "post_processor":null,
  "decoder":null,
  "model":{"type":"WordLevel","vocab":{"[UNK]":0,"<s>":1,"</s>":2,"user":3,"hello":4,"assistant":5},"unk_token":"[UNK]"}
}"#,
        )
        .unwrap();
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        let texts = ["assistant hello", "", "user hello assistant", "hello"];
        let scalar = texts
            .iter()
            .map(|text| tokenizer.encode(text))
            .collect::<TokenizerResult<Vec<_>>>()
            .unwrap();

        assert_eq!(tokenizer.encode_batch(&texts).unwrap(), scalar);
        assert_eq!(tokenizer.encode_batch(&[]).unwrap(), Vec::<Vec<u32>>::new());
    }

    #[test]
    fn hugging_face_template_is_rendered_and_tokenized_natively() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer.json"),
            r#"{
  "version":"1.0",
  "truncation":null,
  "padding":null,
  "added_tokens":[
    {"id":0,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
  ],
  "normalizer":null,
  "pre_tokenizer":{"type":"Whitespace"},
  "post_processor":null,
  "decoder":null,
  "model":{"type":"WordLevel","vocab":{"[UNK]":0,"<s>":1,"</s>":2,"user":3,"hello":4,"assistant":5},"unk_token":"[UNK]"}
}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{
  "bos_token":"<s>",
  "eos_token":"</s>",
  "chat_template":"{{ bos_token }} {% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
}"#,
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let bare = tokenizer.encode("hello").unwrap();
        let templated = tokenizer
            .apply_chat_template(
                &[serde_json::json!({"role":"user","content":"hello"})],
                true,
            )
            .unwrap()
            .unwrap();

        assert_eq!(bare.len(), 1);
        assert_eq!(templated.len(), 4);
        assert_eq!(tokenizer.bos_token_id(), Some(1));
        assert_eq!(tokenizer.eos_token_id(), Some(2));
    }

    #[test]
    fn hugging_face_allowed_random_tokens_exclude_added_special_ids() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer.json"),
            r#"{
  "version":"1.0",
  "truncation":null,
  "padding":null,
  "added_tokens":[
    {"id":0,"content":"[UNK]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
  ],
  "normalizer":null,
  "pre_tokenizer":{"type":"Whitespace"},
  "post_processor":null,
  "decoder":null,
  "model":{"type":"WordLevel","vocab":{"[UNK]":0,"<s>":1,"</s>":2,"user":3,"hello":4,"assistant":5},"unk_token":"[UNK]"}
}"#,
        )
        .unwrap();

        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        let allowed = tokenizer
            .allowed_random_token_ids()
            .expect("HF tokenizer should expose an allowed token subset");

        assert_eq!(allowed.as_ref(), &[3, 4, 5]);
    }

    // The newer HF layout stores the chat template in a sibling
    // `chat_template.jinja` rather than inline in `tokenizer_config.json`
    // (what `save_pretrained` emits, and what many recent repos ship). The
    // formatter must still build from that file.
    #[test]
    fn chat_template_jinja_sidecar_is_used() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer.json"),
            r#"{"version":"1.0","truncation":null,"padding":null,
  "added_tokens":[{"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
  "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
  "model":{"type":"WordLevel","vocab":{"<s>":1,"user":3,"hello":4,"assistant":5},"unk_token":"<s>"}}"#,
        )
        .unwrap();
        // tokenizer_config.json carries NO chat_template.
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"bos_token":"<s>"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}",
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let templated = tokenizer
            .apply_chat_template(
                &[serde_json::json!({"role":"user","content":"hello"})],
                true,
            )
            .unwrap()
            .expect("sidecar chat_template.jinja must build a formatter");
        // "user hello assistant" -> [3, 4, 5].
        assert_eq!(templated, vec![3, 4, 5]);
    }

    /// A template that rejects a non-leading `system` turn and consecutive
    /// `user` turns, as strict families (Qwen3.5) do.
    fn write_strict_template(directory: &Path) {
        std::fs::write(
            directory.join("tokenizer.json"),
            r#"{"version":"1.0","truncation":null,"padding":null,
  "added_tokens":[{"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
  "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
  "model":{"type":"WordLevel","vocab":{"<s>":1,"user":3,"hello":4,"assistant":5,"s0":6,"u":7,"s1":8,"u0":9,"u1":10},"unk_token":"<s>"}}"#,
        )
        .unwrap();
        std::fs::write(
            directory.join("tokenizer_config.json"),
            r#"{"bos_token":"<s>"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.join("chat_template.jinja"),
            concat!(
                "{% for message in messages %}",
                "{% if message['role'] == 'system' and not loop.first %}",
                "{{ raise_exception('System must be first') }}",
                "{% endif %}",
                "{% if message['role'] == 'user' and not loop.first ",
                "and messages[loop.index0 - 1]['role'] == 'user' %}",
                "{{ raise_exception('Conversation roles must alternate') }}",
                "{% endif %}",
                "{{ message['role'] }} {{ message['content'] }} ",
                "{% endfor %}",
                "{% if add_generation_prompt %}assistant{% endif %}",
            ),
        )
        .unwrap();
    }

    /// The oracle lets `apply_chat_template` raise on a shape the template
    /// rejects and counts the bare extraction; the strict render never
    /// rewrites the conversation into a shape the template accepts.
    #[test]
    fn template_rejected_shapes_fall_back_to_bare_text() {
        let directory = tempfile::tempdir().unwrap();
        write_strict_template(directory.path());
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();

        let sys = |c: &str| serde_json::json!({"role":"system","content":c});
        let usr = |c: &str| serde_json::json!({"role":"user","content":c});

        // The accepted shape still renders.
        assert!(
            tokenizer
                .apply_chat_template(&[sys("s0"), usr("u")], true)
                .unwrap()
                .is_some(),
            "a shape the template accepts must still render"
        );

        // A non-leading system turn and consecutive user turns both fall back.
        assert!(
            tokenizer
                .apply_chat_template(&[sys("s0"), usr("u"), sys("s1")], true)
                .unwrap()
                .is_none(),
            "a rejected non-leading system turn must fall back to bare text"
        );
        assert!(
            tokenizer
                .apply_chat_template(&[sys("s0"), usr("u0"), usr("u1")], true)
                .unwrap()
                .is_none(),
            "rejected consecutive user turns must fall back to bare text"
        );
    }

    // Validates the downloaded tokenizer against known GPT-2 BPE token IDs.
    // Network-gated because it fetches `gpt2` from the Hugging Face hub.
    #[cfg(feature = "hub-download")]
    #[test]
    #[ignore = "downloads the gpt2 tokenizer from the Hugging Face hub"]
    fn gpt2_download_encodes_to_known_ids() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let directory = runtime
            .block_on(crate::tokenizers::hf_hub::download_hugging_face_tokenizer(
                "gpt2",
            ))
            .expect("download gpt2 tokenizer");

        let tokenizer = HuggingFaceTokenizer::from_directory(&directory).unwrap();
        // Canonical GPT-2 BPE encoding of "Hello world".
        let tokens = tokenizer.encode("Hello world").unwrap();
        assert_eq!(tokens, vec![15496, 995]);
        assert_eq!(tokenizer.decode(&tokens).unwrap(), "Hello world");
        assert_eq!(tokenizer.vocab_size(), Some(50257));
        // gpt2 declares `<|endoftext|>` (id 50256) as both bos and eos.
        assert_eq!(tokenizer.eos_token_id(), Some(50256));
    }

    /// Write a minimal known-model post-processor shape without Hub access.
    /// `prefix`/`suffix` are the special tokens around sequence A; `None` models
    /// GPT-2's null post-processor. Expected counts come from the Python oracle,
    /// not from values derived through the native implementation.
    fn write_special_count_fixture(
        directory: &Path,
        tokens: &[&str],
        wrapping: Option<(&[&str], &[&str])>,
    ) {
        let added_tokens: Vec<Value> = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| {
                serde_json::json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let mut vocab = serde_json::Map::new();
        for (id, token) in tokens.iter().enumerate() {
            vocab.insert((*token).to_owned(), id.into());
        }
        vocab.insert("a".to_owned(), tokens.len().into());
        let special_tokens: serde_json::Map<String, Value> = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| {
                (
                    (*token).to_owned(),
                    serde_json::json!({"id": token, "ids": [id], "tokens": [token]}),
                )
            })
            .collect();
        let post_processor = wrapping.map_or(Value::Null, |(prefix, suffix)| {
            let special =
                |token: &&str| serde_json::json!({"SpecialToken": {"id": token, "type_id": 0}});
            let mut single: Vec<Value> = prefix.iter().map(special).collect();
            single.push(serde_json::json!({"Sequence": {"id": "A", "type_id": 0}}));
            single.extend(suffix.iter().map(special));
            serde_json::json!({
                "type": "TemplateProcessing",
                "single": single.clone(),
                "pair": single,
                "special_tokens": special_tokens,
            })
        });
        let fixture = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": post_processor,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": tokens[0],
            }
        });
        std::fs::write(
            directory.join("tokenizer.json"),
            serde_json::to_vec(&fixture).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn bert_cls_sep_adds_two_special_tokens() {
        let directory = tempfile::tempdir().unwrap();
        write_special_count_fixture(
            directory.path(),
            &["[CLS]", "[SEP]", "[UNK]"],
            Some((&["[CLS]"], &["[SEP]"])),
        );
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.num_special_tokens_to_add(), 2);
    }

    #[test]
    fn llama_bos_adds_one_special_token() {
        let directory = tempfile::tempdir().unwrap();
        write_special_count_fixture(directory.path(), &["<s>", "<unk>"], Some((&["<s>"], &[])));
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.num_special_tokens_to_add(), 1);
    }

    #[test]
    fn gpt2_null_postprocessor_adds_zero_special_tokens() {
        let directory = tempfile::tempdir().unwrap();
        write_special_count_fixture(directory.path(), &["<|endoftext|>"], None);
        let tokenizer =
            HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
        assert_eq!(tokenizer.num_special_tokens_to_add(), 0);
    }

    fn write_minimal_wordlevel(directory: &Path, special_id: u32, special_text: &str) {
        std::fs::write(
            directory.join("tokenizer.json"),
            format!(
                r#"{{"version":"1.0","truncation":null,"padding":null,
  "added_tokens":[{{"id":{special_id},"content":"{special_text}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],
  "normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,
  "model":{{"type":"WordLevel","vocab":{{"hello":1,"{special_text}":{special_id}}},"unk_token":"{special_text}"}}}}"#
            ),
        )
        .unwrap();
    }

    // --- chat_template source precedence and multi-template forms
    // (oracle: transformers tokenization_utils_base) ---

    const TEMPLATE_USER: &str =
        "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}";
    const TEMPLATE_ASSISTANT: &str =
        "{% for message in messages %}{{ 'assistant' }} {{ message['content'] }} {% endfor %}";

    fn write_base_fixture(directory: &Path) {
        std::fs::write(
            directory.join("tokenizer.json"),
            r#"{"version":"1.0","truncation":null,"padding":null,
  "added_tokens":[],
  "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
  "model":{"type":"WordLevel","vocab":{"user":3,"hello":4,"assistant":5},"unk_token":"hello"}}"#,
        )
        .unwrap();
    }

    #[test]
    fn selected_clock_rendering_templates_disable_input_count_reuse() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        let config = serde_json::json!({"chat_template": {
            "default": TEMPLATE_USER,
            "tool_use": "{{ strftime_now('%Y-%m-%d') }}"
        }});
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert!(!tokenizer.has_dynamic_chat_template());
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            "{{ strftime_now('%Y-%m-%d') }}",
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert!(tokenizer.has_dynamic_chat_template());
        assert!(
            tokenizer
                .apply_chat_template(
                    &[serde_json::json!({"role": "user", "content": "hello"})],
                    false
                )
                .unwrap()
                .is_some()
        );
        std::fs::remove_file(directory.path().join("chat_template.jinja")).unwrap();
        let config = serde_json::json!({"chat_template": "{{ strftime_now('%Y-%m-%d') }}"});
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        assert!(
            HuggingFaceTokenizer::from_directory(directory.path())
                .unwrap()
                .has_dynamic_chat_template()
        );
    }

    /// Preparation captures the owned messages and the render instant without
    /// rendering; the deferred count renders strictly at that instant, so even
    /// a template that always raises yields a captured request whose count is
    /// unavailable rather than a failed preparation.
    #[test]
    fn preparation_defers_the_strict_render_to_the_count() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            "{{ strftime_now('%s') }} hello",
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let messages = [serde_json::json!({"role":"user", "content":"hello"})];
        let prepared = PreparedChatTemplate::Deferred(ChatTemplateRequest {
            messages: messages.to_vec(),
            add_generation_prompt: true,
            captured_at: std::time::UNIX_EPOCH,
        });
        let PreparedChatTemplate::Deferred(request) = &prepared else {
            panic!("native preparation must defer the render");
        };
        assert_eq!(request.messages, messages);
        assert!(request.add_generation_prompt);
        // The deferred render reads the captured instant, not the clock now.
        let mut pinned = request.clone();
        pinned.captured_at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(5);
        assert_eq!(
            tokenizer.apply_prepared_chat_template(&pinned).unwrap(),
            Some(tokenizer.encode("5 hello").unwrap())
        );
        assert_eq!(
            prepared.count(&tokenizer),
            tokenizer
                .apply_prepared_chat_template(request)
                .unwrap()
                .map(|tokens| tokens.len())
        );

        std::fs::write(directory.path().join("chat_template.jinja"), TEMPLATE_USER).unwrap();
        let static_template = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let prepared = PreparedChatTemplate::Deferred(ChatTemplateRequest {
            messages: messages.to_vec(),
            add_generation_prompt: true,
            captured_at: std::time::UNIX_EPOCH,
        });
        assert_eq!(
            prepared.count(&static_template),
            static_template
                .apply_chat_template(&messages, true)
                .unwrap()
                .map(|tokens| tokens.len())
        );

        std::fs::write(
            directory.path().join("chat_template.jinja"),
            "{{ raise_exception('no template') }}",
        )
        .unwrap();
        let raising = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        let prepared = PreparedChatTemplate::Deferred(ChatTemplateRequest {
            messages: messages.to_vec(),
            add_generation_prompt: true,
            captured_at: std::time::UNIX_EPOCH,
        });
        assert_eq!(prepared.count(&raising), None);
        assert!(
            raising
                .apply_chat_template(&messages, true)
                .unwrap()
                .is_none()
        );

        std::fs::remove_file(directory.path().join("chat_template.jinja")).unwrap();
        let untemplated = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert!(
            untemplated
                .apply_prepared_chat_template(&ChatTemplateRequest {
                    messages: messages.to_vec(),
                    add_generation_prompt: true,
                    captured_at: std::time::UNIX_EPOCH,
                })
                .unwrap()
                .is_none()
        );
    }

    fn templated_ids(tokenizer: &HuggingFaceTokenizer) -> Vec<u32> {
        tokenizer
            .apply_chat_template(
                &[serde_json::json!({"role": "user", "content": "hello"})],
                false,
            )
            .unwrap()
            .expect("a formatter must exist for these fixtures")
    }

    // transformers gives a sibling chat_template.jinja PRIORITY over an inline
    // chat_template key when both exist, so a repo whose two copies disagree
    // must render the file's template.
    #[test]
    fn chat_template_jinja_file_wins_over_the_inline_key() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::json!({"chat_template": TEMPLATE_USER}).to_string(),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            TEMPLATE_ASSISTANT,
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(
            templated_ids(&tokenizer),
            vec![5, 4],
            "the file must win: expected the assistant-arm template's ids"
        );
    }

    // An inline `"chat_template": null` must count as absent, not suppress the
    // sibling file.
    #[test]
    fn chat_template_inline_null_does_not_suppress_the_jinja_file() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::json!({"chat_template": null}).to_string(),
        )
        .unwrap();
        std::fs::write(
            directory.path().join("chat_template.jinja"),
            TEMPLATE_ASSISTANT,
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(templated_ids(&tokenizer), vec![5, 4]);
    }

    // transformers v5 save_pretrained writes multi-template models as a JSON
    // object; the no-tools render selects "default" (tokenization_utils_base
    // :3247-3263), so the object form must build a formatter rather than
    // dropping to bare-text.
    #[test]
    fn chat_template_object_form_selects_default() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::json!({
                "chat_template": {
                    "default": TEMPLATE_USER,
                    "tool_use": TEMPLATE_ASSISTANT
                }
            })
            .to_string(),
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(templated_ids(&tokenizer), vec![3, 4]);
    }

    // The older HF convention is a list of {"name", "template"} entries;
    // the no-tools render selects the "default" entry, so the list form must
    // register that entry's template rather than the map keys.
    #[test]
    fn chat_template_list_form_selects_the_default_entry() {
        let directory = tempfile::tempdir().unwrap();
        write_base_fixture(directory.path());
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::json!({
                "chat_template": [
                    {"name": "tool_use", "template": TEMPLATE_ASSISTANT},
                    {"name": "default", "template": TEMPLATE_USER}
                ]
            })
            .to_string(),
        )
        .unwrap();
        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(templated_ids(&tokenizer), vec![3, 4]);
    }

    // Qwen-style curation: tokenizer_config.json declares eos (and pad) but
    // deliberately omits bos, while the model config.json declares
    // bos_token_id. The oracle answers bos=None (transformers uses the
    // tokenizer class's attributes; Qwen declares no BOS): a curated
    // tokenizer config must not be back-filled from the model config.
    #[test]
    fn curated_tokenizer_config_is_not_back_filled_from_model_config() {
        let directory = tempfile::tempdir().unwrap();
        write_minimal_wordlevel(directory.path(), 100, "[IMEND]");
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"eos_token": "[IMEND]", "pad_token": "[PAD]"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"bos_token_id": 42, "eos_token_id": 100}"#,
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(tokenizer.eos_token_id(), Some(100));
        assert_eq!(
            tokenizer.bos_token_id(),
            None,
            "a curated tokenizer config must not back-fill bos from config.json"
        );
    }

    // The bare GPT-2 shape: tokenizer_config.json carries only
    // {"model_max_length": N}, so config.json supplies the special ids —
    // the case the fallback exists for. Guard pin: this must keep working.
    #[test]
    fn bare_tokenizer_config_falls_back_to_model_config_special_ids() {
        let directory = tempfile::tempdir().unwrap();
        write_minimal_wordlevel(directory.path(), 99, "[ENDOFTEXT]");
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"model_max_length": 1024}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"bos_token_id": 99, "eos_token_id": 99}"#,
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(tokenizer.bos_token_id(), Some(99));
        assert_eq!(tokenizer.eos_token_id(), Some(99));
    }

    // A special_tokens_map.json curation carries the same weight: when it
    // declares eos (and not bos), config.json must not back-fill bos.
    #[test]
    fn special_tokens_map_curation_also_blocks_the_model_config_fallback() {
        let directory = tempfile::tempdir().unwrap();
        write_minimal_wordlevel(directory.path(), 100, "[IMEND]");
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"model_max_length": 1024}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("special_tokens_map.json"),
            r#"{"eos_token": "[IMEND]"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("config.json"),
            r#"{"bos_token_id": 42}"#,
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_eq!(tokenizer.eos_token_id(), Some(100));
        assert_eq!(tokenizer.bos_token_id(), None);
    }
}
