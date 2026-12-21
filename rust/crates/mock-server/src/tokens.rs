// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tokenization and response generation.
//!
//! Character-based tokenization, bounded caching, deterministic generation,
//! token budgets, and reasoning-token accounting.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use dashmap::{DashMap, mapref::entry::Entry};
use once_cell::sync::{Lazy, OnceCell};
use serde_json::Value;

use crate::models::{
    ChatCompletionRequest, ChatEmbeddingRequest, CohereRerankRequest, CompletionRequest,
    CreateEmbeddingRequest, HFTEIRerankRequest, ImageGenerationRequest, ImageRetrievalRequest,
    MessagesRequest, OllamaEmbedRequest, OllamaEmbeddingsRequest, RankingRequest, SolidoRAGRequest,
    TGIGenerateRequest, embedding_inputs, reasoning_tokens,
};
use dynamo_protocols::types::Prompt;

/// Entry-count admission threshold for map metadata; concurrent misses can
/// overshoot it. The separate atomic byte budget remains strict.
const TOKENIZE_CACHE_CAP: usize = 16_384;
const TOKENIZE_CACHE_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Larger prompts bypass the cache. This also keeps cached byte offsets in u32.
const TOKENIZE_CACHE_MAX_BYTES: usize = 256 * 1024;

/// Tokens partition the key, so cumulative byte ends replace separately allocated
/// token strings. The byte budget charges key text and the boxed offset slice;
/// the entry threshold additionally limits hash-table metadata growth.
struct TokenizeCache {
    entries: DashMap<String, Box<[u32]>>,
    bytes: AtomicUsize,
    budget_bytes: usize,
}

impl TokenizeCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            entries: DashMap::with_capacity_and_shard_amount(1024, 64),
            bytes: AtomicUsize::new(0),
            budget_bytes,
        }
    }

    fn tokenize(&self, text: &str) -> Vec<String> {
        // Hashing costs more than splitting very short strings. Large prompts
        // are recomputed rather than monopolizing the retained byte budget.
        if text.len() <= 8 || text.len() > TOKENIZE_CACHE_MAX_BYTES {
            return tokenize_uncached(text);
        }
        if let Some(entry) = self.entries.get(text) {
            let mut start = 0;
            return entry
                .value()
                .iter()
                .map(|&end| {
                    let end = end as usize;
                    let token = entry.key()[start..end].to_owned();
                    start = end;
                    token
                })
                .collect();
        }
        let tokens = tokenize_uncached(text);
        let cost = text.len() + tokens.len() * std::mem::size_of::<u32>();
        if cost
            > self
                .budget_bytes
                .saturating_sub(self.bytes.load(Ordering::Relaxed))
            || self.entries.len() >= TOKENIZE_CACHE_CAP
        {
            return tokens;
        }
        // Prepare the allocation outside the shard write lock. Admission below
        // must still reserve atomically: other shards can consume the budget.
        let mut end = 0;
        let ends: Box<[u32]> = tokens
            .iter()
            .map(|token| {
                end += token.len();
                // Admission limits text to 256KiB; both tokenizers partition
                // it at UTF-8 boundaries without omissions.
                end as u32
            })
            .collect();
        debug_assert_eq!(ends.last().copied(), Some(text.len() as u32));
        if let Entry::Vacant(slot) = self.entries.entry(text.to_owned())
            && self
                .bytes
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |bytes| {
                    bytes
                        .checked_add(cost)
                        .filter(|&total| total <= self.budget_bytes)
                })
                .is_ok()
        {
            slot.insert(ends);
        }
        tokens
    }
}

static TOKENIZE_CACHE: Lazy<TokenizeCache> =
    Lazy::new(|| TokenizeCache::new(TOKENIZE_CACHE_BUDGET_BYTES));

/// Populated exactly once at startup, read on every generation call after
/// that — `OnceCell` gives lock-free reads (just a loaded-check + pointer
/// deref) instead of an `RwLock` acquisition on every request, since there's
/// never a writer contending with readers in steady state.
static CORPUS_TOKENS: OnceCell<Option<Vec<String>>> = OnceCell::new();

/// Loads the optional Shakespeare corpus once.
pub fn load_corpus() {
    if CORPUS_TOKENS.get().is_some() {
        return;
    }

    let path = find_corpus_path();
    let tokens = match path {
        Some(p) => match std::fs::read_to_string(&p) {
            Ok(text) => {
                let normalized: String = text
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                let tokens = tokenize_uncached(&normalized);
                tracing::info!(
                    "Corpus loaded: {} tokens from {}",
                    tokens.len(),
                    p.display()
                );
                Some(tokens)
            }
            Err(e) => {
                tracing::warn!("Failed to read corpus at {}: {}", p.display(), e);
                None
            }
        },
        None => {
            tracing::warn!("Corpus file not found, falling back to prompt cycling");
            None
        }
    };

    // `set` fails if another thread raced us and already populated it; that's
    // fine, the loser's `tokens` is simply dropped — first writer wins.
    let _ = CORPUS_TOKENS.set(tokens);
}

fn find_corpus_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("AIPERF_MOCK_CORPUS_PATH") {
        let p = PathBuf::from(override_path);
        if p.exists() {
            return Some(p);
        }
    }

    let candidates = [
        workspace_corpus_path(),
        PathBuf::from("crates/workloads/assets/dataset_synthesis/shakespeare.txt"),
    ];
    candidates.into_iter().find(|path| path.exists())
}

fn workspace_corpus_path() -> PathBuf {
    // Walk up from this crate rather than counting `..` segments, so the lookup
    // survives the crate moving between topic directories and the flat
    // `crates/<name>/` layout.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .ancestors()
        .find_map(|dir| {
            let candidate = dir.join("crates/workloads/assets/dataset_synthesis/shakespeare.txt");
            candidate.is_file().then_some(candidate)
        })
        .unwrap_or_else(|| {
            manifest_dir.join("../workloads/assets/dataset_synthesis/shakespeare.txt")
        })
}

/// Splits at roughly four characters per token, preferring nearby whitespace.
fn tokenize_uncached(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }

    // Byte scanning is safe for ASCII; Unicode input uses character boundaries.
    if text.is_ascii() {
        tokenize_ascii(text)
    } else {
        tokenize_unicode(text)
    }
}

/// `text` is all ASCII, so every byte index is a char boundary and the token
/// slices below are always valid `str` ranges.
fn tokenize_ascii(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    let len = bytes.len();
    while i < len {
        let mut end = (i + 4).min(len);
        if end < len && !(bytes[end] as char).is_whitespace() {
            let limit = (end + 2).min(len);
            #[allow(clippy::needless_range_loop)]
            for j in end..limit {
                if (bytes[j] as char).is_whitespace() {
                    end = j + 1;
                    break;
                }
            }
        }
        tokens.push(text[i..end].to_string());
        i = end;
    }
    tokens
}

fn tokenize_unicode(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    let len = chars.len();
    while i < len {
        let mut end = (i + 4).min(len);
        if end < len && !chars[end].is_whitespace() {
            let limit = (end + 2).min(len);
            #[allow(clippy::needless_range_loop)]
            for j in end..limit {
                if chars[j].is_whitespace() {
                    end = j + 1;
                    break;
                }
            }
        }
        tokens.push(chars[i..end].iter().collect());
        i = end;
    }
    tokens
}

pub fn tokenize(text: &str) -> Vec<String> {
    TOKENIZE_CACHE.tokenize(text)
}

#[cfg(test)]
pub fn count_tokens(text: &str) -> usize {
    tokenize(text).len()
}

/// Counts tokens under the same splitting rule as [`tokenize`] without
/// allocating the token strings.
///
/// Prompt-token accounting walks every message of a multi-turn request, which
/// on an agent replay means re-counting a multi-kilobyte system prompt and a
/// growing tool-call history on every request. Allocating (or cloning out of
/// the tokenize cache) one `String` per token there would dominate the hot
/// path, and the counts are all that is needed.
///
/// The ASCII fast path counts in place. Non-ASCII text falls back to the
/// allocating tokenizer so the character-boundary rule stays in exactly one
/// place; non-ASCII prompts are rare on this path.
fn count_tokens_in(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    if bytes.iter().all(u8::is_ascii) {
        count_ascii_tokens(bytes)
    } else {
        tokenize_unicode(text).len()
    }
}

/// Mirrors [`tokenize_ascii`]'s boundary rule, counting instead of collecting.
fn count_ascii_tokens(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    let len = bytes.len();
    while i < len {
        let mut end = (i + 4).min(len);
        if end < len && !(bytes[end] as char).is_whitespace() {
            let limit = (end + 2).min(len);
            if let Some(offset) = bytes[end..limit]
                .iter()
                .position(|byte| (*byte as char).is_whitespace())
            {
                end += offset + 1;
            }
        }
        count += 1;
        i = end;
    }
    count
}

/// Tokenized output for a generated request.
#[derive(Debug, Clone, Default)]
pub struct TokenizedText {
    pub tokens: Vec<String>,
    pub prompt_token_count: usize,
    pub reasoning_tokens: usize,
    pub reasoning_content_tokens: Vec<String>,
    pub finish_reason: &'static str,
    /// Deterministic seed derived from the extracted prompt text, driving the
    /// fabricated usage detail values in [`TokenizedText::usage`]. The oracle
    /// seeds from a per-process salted `hash()`, so exact
    /// values are not reproducible even oracle-to-oracle; a stable seed here
    /// matches the oracle's shape and presence while staying deterministic.
    pub usage_seed: u32,
}

impl TokenizedText {
    pub fn count(&self) -> usize {
        self.tokens.len()
    }

    pub fn content(&self) -> String {
        self.tokens.concat()
    }

    pub fn reasoning_content(&self) -> Option<String> {
        if self.reasoning_content_tokens.is_empty() {
            None
        } else {
            Some(self.reasoning_content_tokens.concat())
        }
    }

    /// The oracle's `create_usage`: both detail blocks are
    /// ALWAYS present. `prompt_tokens_details.cached_tokens` fabricates a
    /// 30-60% cache hit and `completion_tokens_details` carries
    /// `reasoning_tokens` plus accepted (5-20%) / rejected (2-10%) prediction
    /// estimates over the content tokens — all derived deterministically from
    /// the prompt text. `RequestCtx::build` rewrites `cached_tokens` when
    /// `--cache-reporting` selects the real prefix-cache simulation (`always`),
    /// a forced zero (`zero`), or omission (`off`).
    pub fn usage(&self) -> crate::models::Usage {
        let completion = self.count() + self.reasoning_tokens;
        let seed = self.usage_seed as usize;
        let cached_tokens = self.prompt_token_count * (30 + seed % 31) / 100;
        let (accepted_prediction_tokens, rejected_prediction_tokens) = if self.count() > 0 {
            (
                self.count() * (5 + (seed >> 8) % 16) / 100,
                self.count() * (2 + (seed >> 16) % 9) / 100,
            )
        } else {
            (0, 0)
        };
        crate::models::Usage {
            prompt_tokens: self.prompt_token_count,
            completion_tokens: completion,
            total_tokens: self.prompt_token_count + completion,
            completion_tokens_details: Some(crate::models::CompletionTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
                accepted_prediction_tokens: Some(accepted_prediction_tokens),
                rejected_prediction_tokens: Some(rejected_prediction_tokens),
                ..Default::default()
            }),
            prompt_tokens_details: Some(crate::models::PromptTokensDetails {
                cached_tokens,
                audio_tokens: None,
            }),
            // Optional extended usage accounting, populated by RequestCtx::build
            // from the `--usage-*` config knobs (absent by default).
            cache_creation_input_tokens: None,
            prompt_cache_miss_tokens: None,
            tool_use_prompt_token_count: None,
            prompt_audio_seconds: None,
            cache_read_input_tokens: None,
        }
    }

    pub fn stop() -> Self {
        Self {
            finish_reason: "stop",
            ..Self::default()
        }
    }
}

pub enum GenRequest<'a> {
    Chat(&'a ChatCompletionRequest),
    Messages(&'a MessagesRequest),
    Completion(&'a CompletionRequest),
    TGI(&'a TGIGenerateRequest),
    Embedding(&'a CreateEmbeddingRequest),
    OllamaEmbed(&'a OllamaEmbedRequest),
    OllamaEmbeddings(&'a OllamaEmbeddingsRequest),
    ChatEmbedding(&'a ChatEmbeddingRequest),
    Ranking(&'a RankingRequest),
    HFTEIRerank(&'a HFTEIRerankRequest),
    CohereRerank(&'a CohereRerankRequest),
    ImageGeneration(&'a ImageGenerationRequest),
    ImageRetrieval(&'a ImageRetrievalRequest),
    SolidoRAG(&'a SolidoRAGRequest),
}

impl GenRequest<'_> {
    pub fn model(&self) -> &str {
        match self {
            GenRequest::Chat(r) => &r.model,
            GenRequest::Messages(r) => &r.model,
            GenRequest::Completion(r) => &r.model,
            GenRequest::TGI(r) => &r.model,
            GenRequest::Embedding(r) => &r.model,
            GenRequest::OllamaEmbed(r) => &r.model,
            GenRequest::OllamaEmbeddings(r) => &r.model,
            GenRequest::ChatEmbedding(r) => &r.model,
            GenRequest::Ranking(r) => &r.model,
            GenRequest::HFTEIRerank(r) => &r.model,
            GenRequest::CohereRerank(r) => &r.model,
            GenRequest::ImageGeneration(r) => &r.model,
            GenRequest::ImageRetrieval(_) => "image-retrieval",
            GenRequest::SolidoRAG(r) => &r.inference_model,
        }
    }

    /// Request priority for the `priority` KV-cache eviction policy.
    pub fn priority(&self) -> i64 {
        match self {
            GenRequest::Chat(r) => r.priority.unwrap_or(0),
            GenRequest::Messages(r) => r.priority.unwrap_or(0),
            GenRequest::Completion(r) => r.priority.unwrap_or(0),
            _ => 0,
        }
    }
}

/// The user-role text of a chat request, used as the accuracy-dataset lookup
/// key, the prefix-cache key, and the seed for generated output.
///
/// The user-role restriction is deliberate for those three consumers: the
/// question being asked identifies the request. It is *not* the prompt size —
/// see [`non_user_prompt_token_count`] for the rest of the billed prompt.
fn extract_chat_text(messages: &[crate::models::Message]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for m in messages {
        if m.role != "user" {
            continue;
        }
        match &m.content {
            Value::String(s) => parts.push(s.clone()),
            Value::Array(items) => {
                for item in items {
                    if let Some(obj) = item.as_object()
                        && obj.get("type").and_then(Value::as_str) == Some("text")
                        && let Some(t) = obj.get("text").and_then(Value::as_str)
                    {
                        parts.push(t.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    parts.join("\n")
}

/// Tokens contributed by one message's `content`, which is either a plain
/// string or an array of typed parts. Only `text` parts are counted; media
/// parts have no defined token cost in this mock.
fn content_token_count(content: &Value) -> usize {
    match content {
        Value::String(s) => count_tokens_in(s),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                let obj = item.as_object()?;
                (obj.get("type").and_then(Value::as_str) == Some("text"))
                    .then(|| obj.get("text").and_then(Value::as_str))
                    .flatten()
            })
            .map(count_tokens_in)
            .sum(),
        _ => 0,
    }
}

/// Tokens contributed by an arbitrary JSON payload (a `tool_calls` entry or the
/// `tools` schema array), approximating how a chat template renders it: every
/// string value and object key counts, structural punctuation and numeric
/// literals do not.
fn json_token_count(value: &Value) -> usize {
    match value {
        Value::String(s) => count_tokens_in(s),
        Value::Array(items) => items.iter().map(json_token_count).sum(),
        Value::Object(obj) => obj
            .iter()
            .map(|(key, val)| count_tokens_in(key) + json_token_count(val))
            .sum(),
        _ => 0,
    }
}

/// Prompt tokens a chat request carries beyond the user-role text that
/// [`extract_chat_text`] returns: every non-user message's content, every
/// message's `tool_calls`, and the declared `tools` schema.
///
/// A real OpenAI-compatible server bills the whole rendered prompt, so a
/// multi-turn agent replay must see `usage.prompt_tokens` grow as the system
/// prompt and the assistant/tool history accumulate.
fn non_user_prompt_token_count(
    messages: &[crate::models::Message],
    tools: Option<&Value>,
) -> usize {
    let mut count = 0usize;
    for message in messages {
        if message.role != "user" {
            count += content_token_count(&message.content);
        }
        if let Some(tool_calls) = &message.tool_calls {
            count += json_token_count(tool_calls);
        }
    }
    count + tools.map_or(0, json_token_count)
}

/// Prompt tokens that `extract_content`'s extracted text does not cover.
///
/// Only the chat-shaped requests carry multi-role history; every other request
/// shape puts its entire prompt in the extracted text. The oracle never bills
/// these (the oracle's `_extract_prompt_tokens` counts user-role text
/// only); they apply only under the opt-in `--usage-bill-full-prompt`.
fn extra_prompt_token_count(req: &GenRequest<'_>) -> usize {
    match req {
        // A token-in chat request's prompt is fully covered by its token IDs;
        // the placeholder messages are not billed.
        GenRequest::Chat(r) if r.token_data().is_some() => 0,
        GenRequest::Chat(r) => non_user_prompt_token_count(&r.messages, r.tools.as_ref()),
        // Anthropic Messages carries its system prompt in a separate top-level
        // field the mock does not model; only the message history applies.
        GenRequest::Messages(r) => non_user_prompt_token_count(&r.messages, None),
        _ => 0,
    }
}

fn extract_content(req: &GenRequest<'_>) -> (String, Option<usize>) {
    match req {
        // A `nvext_token_data` chat request's prompt is its exact token IDs, not
        // the placeholder messages: the joined id strings stand in for the
        // prompt text (accuracy lookup, prefix-cache key, usage seed).
        GenRequest::Chat(r) => match r.token_data() {
            Some(ids) => (
                ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
                r.max_output_tokens(),
            ),
            None => (extract_chat_text(&r.messages), r.max_output_tokens()),
        },
        GenRequest::Messages(r) => (extract_chat_text(&r.messages), Some(r.max_tokens)),
        GenRequest::Completion(r) => (r.prompt_text(), r.max_tokens),
        GenRequest::TGI(r) => (r.prompt_text(), r.max_tokens()),
        GenRequest::Embedding(r) => (embedding_inputs(r).join("\n"), None),
        GenRequest::OllamaEmbed(r) => (r.inputs().join("\n"), None),
        GenRequest::OllamaEmbeddings(r) => (r.prompt.clone(), None),
        GenRequest::ChatEmbedding(r) => (r.text_inputs().join("\n"), None),
        GenRequest::Ranking(r) => {
            let mut t = r.query_text().to_string();
            for p in r.passage_texts() {
                t.push('\n');
                t.push_str(p);
            }
            (t, None)
        }
        GenRequest::HFTEIRerank(r) => {
            let mut t = r.query_text().to_string();
            for p in r.passage_texts() {
                t.push('\n');
                t.push_str(p);
            }
            (t, None)
        }
        GenRequest::CohereRerank(r) => {
            let mut t = r.query_text().to_string();
            for p in r.passage_texts() {
                t.push('\n');
                t.push_str(p);
            }
            (t, None)
        }
        GenRequest::ImageGeneration(r) => (r.prompt.clone(), None),
        GenRequest::ImageRetrieval(_) => (String::new(), None),
        GenRequest::SolidoRAG(r) => (r.query.join(" "), None),
    }
}

/// Generate a deterministic seed from the first five prompt tokens.
/// zlib-compatible CRC-32 (IEEE 802.3 reflected, poly 0xEDB88320, init/final
/// XOR 0xFFFFFFFF). Hand-rolled to avoid a dependency for a handful of bytes
/// per request.
fn crc32_zlib(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

/// The oracle's `_generate_seed`: zlib
/// crc32 of the first five prompt tokens joined by `\x1f`, mod 1000. The pin
/// switched from salted `hash()` precisely so output lengths are stable
/// across processes and platforms — deriving the same stream here makes the
/// seeded output counts (and, with no corpus loaded, the cycled content)
/// byte-identical for the same prompt.
fn generate_seed(prompt_tokens: &[String]) -> u64 {
    if prompt_tokens.is_empty() {
        return 0;
    }
    let joined = prompt_tokens
        .iter()
        .take(5)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("\x1f");
    u64::from(crc32_zlib(joined.as_bytes()) % 1000)
}

fn cycle_tokens(prompt_tokens: &[String], num_tokens: usize, offset: usize) -> Vec<String> {
    if num_tokens == 0 {
        return Vec::new();
    }
    if let Some(corpus) = CORPUS_TOKENS.get().and_then(|o| o.as_ref()) {
        if corpus.is_empty() {
            return cycle_prompt(prompt_tokens, num_tokens, offset);
        }
        let seed = generate_seed(prompt_tokens) as usize;
        let start = (seed + offset) % corpus.len();
        let mut out = Vec::with_capacity(num_tokens);
        for i in 0..num_tokens {
            out.push(corpus[(start + i) % corpus.len()].clone());
        }
        out
    } else {
        cycle_prompt(prompt_tokens, num_tokens, offset)
    }
}

fn cycle_prompt(prompt_tokens: &[String], num_tokens: usize, offset: usize) -> Vec<String> {
    // When there is no prompt to cycle (e.g. NativeGraph start node with empty
    // inputs), fall back to a static placeholder so the mock still emits valid
    // streaming content. An empty return causes parsed_content=false downstream,
    // which the transport classifies as a failed reply even on HTTP 200.
    static FALLBACK: &[&str] = &["ok", " "];

    let fallback_owned: Vec<String>;
    let source: &[String] = if prompt_tokens.is_empty() {
        fallback_owned = FALLBACK.iter().map(|s| s.to_string()).collect();
        &fallback_owned
    } else {
        prompt_tokens
    };
    (0..num_tokens)
        .map(|i| source[(offset + i) % source.len()].clone())
        .collect()
}

fn cycle_tokens_reversed(prompt_tokens: &[String], num_tokens: usize) -> Vec<String> {
    if num_tokens == 0 {
        return Vec::new();
    }
    let offset = CORPUS_TOKENS
        .get()
        .and_then(|o| o.as_ref())
        .map(|c| c.len() / 2)
        .unwrap_or(0);
    cycle_tokens(prompt_tokens, num_tokens, offset)
}

#[derive(Debug)]
struct TokenBudget {
    min_tokens: usize,
    max_tokens: usize,
}

fn calculate_budget(
    prompt_token_count: usize,
    max_tokens: Option<usize>,
    min_tokens: Option<usize>,
) -> TokenBudget {
    let max_budget = match max_tokens {
        Some(m) => m,
        None => (prompt_token_count * 2).max(16),
    };
    let min_budget = match min_tokens {
        Some(m) => m.min(max_budget),
        None => {
            let floor = ((prompt_token_count as f64) * 0.8) as usize;
            let base = floor.max(1);
            base.min(max_budget)
        }
    };
    TokenBudget {
        min_tokens: min_budget,
        max_tokens: max_budget,
    }
}

fn calculate_variable_token_count(
    prompt_tokens: &[String],
    prompt_token_count: usize,
    min_tokens: Option<usize>,
    max_tokens: Option<usize>,
    budget: &TokenBudget,
) -> usize {
    let seed = generate_seed(prompt_tokens);
    let target_max = if max_tokens.is_some() || min_tokens.is_some() {
        budget.max_tokens
    } else {
        let ceiling = ((prompt_token_count as f64) * 1.2) as usize;
        let capped = ceiling.min(budget.max_tokens);
        capped.max(budget.min_tokens)
    };
    let range_size = target_max
        .saturating_sub(budget.min_tokens)
        .saturating_add(1);
    if range_size == 0 {
        return budget.min_tokens;
    }
    budget.min_tokens + (seed as usize % range_size)
}

fn generate_output_tokens(
    prompt_tokens: &[String],
    prompt_token_count: usize,
    max_tokens: Option<usize>,
    min_tokens: Option<usize>,
    ignore_eos: bool,
) -> (Vec<String>, &'static str) {
    let budget = calculate_budget(prompt_token_count, max_tokens, min_tokens);
    if ignore_eos {
        return (cycle_tokens(prompt_tokens, budget.max_tokens, 0), "length");
    }
    let num = calculate_variable_token_count(
        prompt_tokens,
        prompt_token_count,
        min_tokens,
        max_tokens,
        &budget,
    );
    let reason = if num == budget.max_tokens {
        "length"
    } else {
        "stop"
    };
    (cycle_tokens(prompt_tokens, num, 0), reason)
}

/// Deterministically choose the output length and emit integer output token IDs
/// for the token-native vLLM Generate endpoint.
///
/// Reuses the exact same budget/variable-count logic as the text path
/// (`calculate_budget` / `calculate_variable_token_count`) keyed on the input
/// token IDs, so a tuned run with `sampling_params.max_tokens = N` and a
/// sufficiently long prompt (`0.8 * ISL >= N`) yields exactly `N` output tokens —
/// the same exact-OSL property the chat/completions e2e paths rely on. `ignore_eos`
/// fills to `max_tokens`. Output IDs cycle the input IDs (a stable, in-range
/// sequence); an empty input falls back to a monotonic sequence so the array is
/// never empty when tokens are requested.
pub fn generate_output_token_ids(
    input_token_ids: &[u32],
    max_tokens: Option<usize>,
    min_tokens: Option<usize>,
    ignore_eos: bool,
) -> (Vec<u32>, &'static str) {
    let prompt_token_count = input_token_ids.len();
    // Render IDs as strings so text and token-native generation share seed logic.
    let seed_repr: Vec<String> = input_token_ids
        .iter()
        .take(5)
        .map(|id| id.to_string())
        .collect();
    let budget = calculate_budget(prompt_token_count, max_tokens, min_tokens);
    let (count, reason) = if ignore_eos {
        (budget.max_tokens, "length")
    } else {
        let num = calculate_variable_token_count(
            &seed_repr,
            prompt_token_count,
            min_tokens,
            max_tokens,
            &budget,
        );
        let reason = if num == budget.max_tokens {
            "length"
        } else {
            "stop"
        };
        (num, reason)
    };
    let out = if input_token_ids.is_empty() {
        (0..count).map(|i| i as u32).collect()
    } else {
        (0..count)
            .map(|i| input_token_ids[i % input_token_ids.len()])
            .collect()
    };
    (out, reason)
}

struct ReasoningResult {
    token_count: usize,
    content_tokens: Vec<String>,
    remaining_budget: Option<usize>,
}

fn is_reasoning_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("gpt-oss") || lower.contains("qwen")
}

fn generate_reasoning_tokens(
    req: &GenRequest<'_>,
    prompt_tokens: &[String],
    prompt_token_count: usize,
    max_tokens: Option<usize>,
) -> ReasoningResult {
    let no_reasoning = || ReasoningResult {
        token_count: 0,
        content_tokens: Vec::new(),
        remaining_budget: max_tokens,
    };
    match req {
        GenRequest::Chat(chat) => {
            if !is_reasoning_model(&chat.model) {
                return no_reasoning();
            }
            let requested = chat
                .reasoning_effort
                .as_ref()
                .map(reasoning_tokens)
                .unwrap_or(250);
            let total_budget = max_tokens.unwrap_or_else(|| (prompt_token_count * 2).max(16));
            let actual = requested.min(total_budget);
            let tokens = cycle_tokens_reversed(prompt_tokens, actual);
            ReasoningResult {
                token_count: actual,
                content_tokens: tokens,
                remaining_budget: Some(total_budget - actual),
            }
        }
        // The pin's `_generate_anthropic_thinking_tokens`:
        // Anthropic thinking is opt-in per request via `thinking:
        // {"type": "enabled", "budget_tokens": N}` — not model-name-gated like
        // the OpenAI reasoning path. The spend is capped at `max_tokens - 1`
        // so the text block that follows always keeps at least one token.
        GenRequest::Messages(messages) => {
            let budget_tokens = messages
                .thinking
                .as_ref()
                .filter(|t| t.get("type").and_then(Value::as_str) == Some("enabled"))
                .and_then(|t| t.get("budget_tokens"))
                .and_then(Value::as_u64)
                .filter(|&budget| budget > 0);
            let (Some(budget_tokens), Some(max_tokens)) = (budget_tokens, max_tokens) else {
                return no_reasoning();
            };
            let actual = (budget_tokens as usize).min(max_tokens.saturating_sub(1));
            let tokens = cycle_tokens_reversed(prompt_tokens, actual);
            ReasoningResult {
                token_count: actual,
                content_tokens: tokens,
                remaining_budget: Some(max_tokens - actual),
            }
        }
        _ => no_reasoning(),
    }
}

fn min_tokens_of(req: &GenRequest<'_>) -> Option<usize> {
    match req {
        GenRequest::Chat(r) => r.min_tokens,
        GenRequest::Messages(r) => r.min_tokens,
        GenRequest::Completion(r) => r.min_tokens,
        GenRequest::TGI(r) => r.min_tokens,
        GenRequest::SolidoRAG(r) => r.min_tokens,
        _ => None,
    }
}

fn ignore_eos_of(req: &GenRequest<'_>) -> bool {
    match req {
        GenRequest::Chat(r) => r.ignore_eos,
        GenRequest::Messages(r) => r.ignore_eos,
        GenRequest::Completion(r) => r.ignore_eos,
        GenRequest::TGI(r) => r.ignore_eos,
        GenRequest::SolidoRAG(r) => r.ignore_eos,
        _ => false,
    }
}

pub fn tokenize_request(req: &GenRequest<'_>) -> TokenizedText {
    tokenize_request_with_fixed_output_tokens(req, None, false).1
}

/// The oracle's `_extract_prompt_tokens`: a
/// token-id-array completions prompt IS the prompt tokens (one token string
/// per id — seeding, budgeting, and cycling all run over the ids, not over
/// the char-chunked rendering); every other request char-chunks the extracted
/// text.
fn extract_prompt_tokens(req: &GenRequest<'_>, text: &str) -> Vec<String> {
    match req {
        GenRequest::Completion(request) => match &request.prompt {
            Prompt::IntegerArray(ids) => {
                return ids.iter().map(u32::to_string).collect();
            }
            Prompt::ArrayOfIntegerArray(ids) => {
                return ids.iter().flatten().map(u32::to_string).collect();
            }
            Prompt::String(_) | Prompt::StringArray(_) => {}
        },
        // A `nvext_token_data` chat request's prompt IS its token IDs: one token
        // string per id, exactly as for an id-array completions prompt, so
        // seeding, budgeting, and cycling run over the ids rather than the
        // placeholder messages.
        GenRequest::Chat(request) => {
            if let Some(ids) = request.token_data() {
                return ids.iter().map(u32::to_string).collect();
            }
        }
        _ => {}
    }
    tokenize(text)
}

/// Return the extracted prompt separately from its prepared generated output.
///
/// Callers can release the prompt after accuracy/cache preparation, without
/// retaining it throughout response pacing. The optional output override does
/// not rewrite the parsed request cap used by request-capture assertions.
/// `bill_full_prompt` (`--usage-bill-full-prompt`) opts into billing non-user
/// roles and tool schemas in `prompt_token_count`; the default matches the
/// oracle's user-role-only billing.
pub fn tokenize_request_with_fixed_output_tokens(
    req: &GenRequest<'_>,
    fixed_output_tokens: Option<usize>,
    bill_full_prompt: bool,
) -> (String, TokenizedText) {
    // Token-id completions prompts are token-native: the ids ARE the prompt
    // tokens, and the joined prompt text is derived from those same strings, so
    // the id -> String conversion runs once instead of twice per request.
    let (text, max_tokens, prompt_tokens) = match req {
        GenRequest::Completion(r)
            if matches!(
                r.prompt,
                Prompt::IntegerArray(_) | Prompt::ArrayOfIntegerArray(_)
            ) =>
        {
            // `extract_prompt_tokens` ignores its text argument for id prompts.
            let tokens = extract_prompt_tokens(req, "");
            (tokens.join(" "), r.max_tokens, tokens)
        }
        _ => {
            let (text, max_tokens) = extract_content(req);
            let tokens = extract_prompt_tokens(req, &text);
            (text, max_tokens, tokens)
        }
    };
    // Two distinct counts. `generation_token_count` covers only the extracted
    // (user-role) text and keeps driving the mock's "reply length tracks query
    // length" budget heuristic, so generated output is unchanged either way.
    // The reported `prompt_token_count` matches the oracle (user-role text
    // only) unless `bill_full_prompt` opts into real-server billing of the
    // whole rendered prompt (system prompt, assistant/tool history, and the
    // tool schemas).
    let generation_token_count = prompt_tokens.len();
    let prompt_token_count = if bill_full_prompt {
        generation_token_count + extra_prompt_token_count(req)
    } else {
        generation_token_count
    };
    // Seed for the fabricated usage detail values (see `TokenizedText::usage`).
    let usage_seed = if text.is_empty() {
        0
    } else {
        crc32_zlib(text.as_bytes()) & 0x7FFF_FFFF
    };

    if matches!(
        req,
        GenRequest::Embedding(_)
            | GenRequest::OllamaEmbed(_)
            | GenRequest::OllamaEmbeddings(_)
            | GenRequest::ChatEmbedding(_)
            | GenRequest::Ranking(_)
            | GenRequest::HFTEIRerank(_)
            | GenRequest::CohereRerank(_)
            | GenRequest::ImageGeneration(_)
            | GenRequest::ImageRetrieval(_)
    ) {
        return (
            text,
            TokenizedText {
                tokens: Vec::new(),
                prompt_token_count,
                reasoning_tokens: 0,
                reasoning_content_tokens: Vec::new(),
                finish_reason: "stop",
                usage_seed,
            },
        );
    }

    if let Some(output_tokens) = fixed_output_tokens {
        return (
            text,
            TokenizedText {
                tokens: cycle_tokens(&prompt_tokens, output_tokens, 0),
                prompt_token_count,
                reasoning_tokens: 0,
                reasoning_content_tokens: Vec::new(),
                finish_reason: "length",
                usage_seed,
            },
        );
    }

    if prompt_tokens.is_empty() {
        // Requests with no extractable text (e.g. NativeGraph start node with
        // empty messages) still carry max_tokens from the model binding, so
        // honour it: emit output tokens seeded from an empty prompt so the
        // transport sees non-zero content and classifies the reply as
        // Completed rather than Failed.
        let (output_tokens, finish_reason) = generate_output_tokens(
            &prompt_tokens,
            0,
            max_tokens,
            min_tokens_of(req),
            ignore_eos_of(req),
        );
        return (
            text,
            TokenizedText {
                tokens: output_tokens,
                prompt_token_count,
                reasoning_tokens: 0,
                reasoning_content_tokens: Vec::new(),
                finish_reason,
                usage_seed,
            },
        );
    }

    let reasoning =
        generate_reasoning_tokens(req, &prompt_tokens, generation_token_count, max_tokens);
    let (output_tokens, finish_reason) = generate_output_tokens(
        &prompt_tokens,
        generation_token_count,
        reasoning.remaining_budget,
        min_tokens_of(req),
        ignore_eos_of(req),
    );

    (
        text,
        TokenizedText {
            tokens: output_tokens,
            prompt_token_count,
            reasoning_tokens: reasoning.token_count,
            reasoning_content_tokens: reasoning.content_tokens,
            finish_reason,
            usage_seed,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ChatCompletionRequest, Message, ReasoningEffort};
    use dynamo_protocols::types::EmbeddingInput;

    #[test]
    fn compact_cache_preserves_token_boundaries_and_bypass_limits() {
        let cache = TokenizeCache::new(4 * 1024 * 1024);
        for text in [
            String::new(),
            "a".repeat(7),
            "a".repeat(8),
            "a".repeat(9),
            "abcd ef\tgh\nijk lmno".to_owned(),
            "é🙂界 abc\u{2003}def\n".repeat(10),
            "x".repeat(TOKENIZE_CACHE_MAX_BYTES),
            "y".repeat(TOKENIZE_CACHE_MAX_BYTES + 1),
        ] {
            let expected = tokenize_uncached(&text);
            let before = cache.entries.len();
            assert_eq!(cache.tokenize(&text), expected);
            assert_eq!(cache.tokenize(&text), expected);
            if text.len() <= 8 || text.len() > TOKENIZE_CACHE_MAX_BYTES {
                assert_eq!(cache.entries.len(), before);
            } else {
                let entry = cache.entries.get(&text).unwrap();
                assert_eq!(entry.value().len(), expected.len());
                assert_eq!(entry.value().last().copied(), Some(text.len() as u32));
            }
        }
    }

    #[test]
    fn cache_budget_exhaustion_preserves_output() {
        let text = "a moderately sized prompt";
        let tokens = tokenize_uncached(text);
        let cost = text.len() + tokens.len() * std::mem::size_of::<u32>();
        let cache = TokenizeCache::new(cost);
        assert_eq!(cache.tokenize(text), tokens);
        assert_eq!(cache.bytes.load(Ordering::Relaxed), cost);
        let other = "another equally sized prompt";
        assert_eq!(cache.tokenize(other), tokenize_uncached(other));
        assert!(!cache.entries.contains_key(other));
        assert_eq!(cache.tokenize(text), tokens);
        assert_eq!(cache.bytes.load(Ordering::Relaxed), cost);
    }

    #[test]
    fn concurrent_cache_admission_charges_each_key_once_within_budget() {
        let cache = TokenizeCache::new(16 * 1024);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for i in 0..256 {
                        let text = format!("shared-{i:04} {}", "abcd ".repeat(20));
                        assert_eq!(cache.tokenize(&text), tokenize_uncached(&text));
                    }
                });
            }
        });
        let charged: usize = cache
            .entries
            .iter()
            .map(|entry| entry.key().len() + std::mem::size_of_val(entry.value().as_ref()))
            .sum();
        assert!(!cache.entries.is_empty());
        assert!(cache.entries.len() < 256);
        assert_eq!(cache.bytes.load(Ordering::Relaxed), charged);
        assert!(charged <= cache.budget_bytes);
    }

    fn chat(model: &str, content: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.into(),
            messages: vec![Message {
                role: "user".into(),
                tool_calls: None,
                tool_call_id: None,
                content: Value::String(content.into()),
            }],
            stream: false,
            stream_options: None,
            max_tokens: None,
            max_completion_tokens: None,
            ignore_eos: false,
            min_tokens: None,
            reasoning_effort: None,
            priority: None,
            mock_first_chunk_tokens: 1,
            return_token_ids: false,
            tools: None,
            nvext: None,
            return_spec_tokens_details: false,
        }
    }

    #[test]
    fn messages_expose_min_tokens_and_ignore_eos_to_generation() {
        let request: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 20,
            "min_tokens": 20,
            "ignore_eos": true,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        assert_eq!(min_tokens_of(&GenRequest::Messages(&request)), Some(20));
        assert!(ignore_eos_of(&GenRequest::Messages(&request)));
    }

    #[test]
    fn tokenize_simple_ascii_splits_on_4_chars() {
        let tokens = tokenize("hello world");
        assert!(!tokens.is_empty());
        assert_eq!(tokens.concat(), "hello world");
    }

    #[test]
    fn tokenize_empty_returns_empty() {
        assert!(tokenize("").is_empty());
    }

    #[test]
    fn workspace_corpus_path_is_discoverable() {
        let path = workspace_corpus_path()
            .canonicalize()
            .expect("native dataset corpus path should be canonicalizable");
        assert!(path.ends_with("crates/workloads/assets/dataset_synthesis/shakespeare.txt"));
        assert!(path.is_file());
    }

    #[test]
    fn reasoning_model_produces_reasoning_tokens() {
        let mut req = chat("openai/gpt-oss-120b", "Hello there! Think about this hard.");
        req.max_tokens = Some(1000);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.reasoning_tokens, 250);
    }

    #[test]
    fn reasoning_high_effort() {
        let mut req = chat("qwen", "short");
        req.reasoning_effort = Some(ReasoningEffort::High);
        req.max_tokens = Some(1000);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.reasoning_tokens, 500);
    }

    #[test]
    fn generate_seed_matches_the_oracle_crc32_vectors() {
        // Pin 62510dc2b `_generate_seed`: zlib crc32 of
        // the first five prompt tokens joined by \x1f, mod 1000 — switched
        // from salted hash() precisely so output lengths are stable across
        // processes and platforms. Vectors computed with CPython zlib.crc32.
        let owned = |toks: &[&str]| toks.iter().map(|t| t.to_string()).collect::<Vec<_>>();
        assert_eq!(generate_seed(&owned(&["hello ", "worl", "d"])), 197);
        assert_eq!(generate_seed(&owned(&["hell", "o"])), 553);
        assert_eq!(generate_seed(&owned(&["a"])), 907);
        assert_eq!(generate_seed(&owned(&[] as &[&str])), 0);
    }

    #[test]
    fn prompt_cycle_generation_is_byte_identical_to_the_oracle_no_tokenizer_mode() {
        // Both sides skip the corpus under --no-tokenizer (the oracle
        // vs native main.rs), so generation cycles the prompt tokens to the
        // seeded budget. With the crc32 seed, the seeded count and the cycled
        // content are byte-identical for the same prompt (oracle capture
        // lifecycle/chat cases, 2026-10-10).
        let mut req = chat("m", "hello world");
        req.max_tokens = Some(4);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.tokens.concat(), "hello worldhello ");
        assert_eq!(out.finish_reason, "length");
        let usage = out.usage();
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 4);
        assert_eq!(usage.total_tokens, 7);

        // max_tokens=3 on "hello": the oracle yields 2 tokens ("hello") with
        // finish "stop" (seed 553 -> num = 1 + 553 % 3 = 2).
        let mut req = chat("m", "hello");
        req.max_tokens = Some(3);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.tokens.concat(), "hello");
        assert_eq!(out.finish_reason, "stop");
        assert_eq!(out.usage().completion_tokens, 2);
    }

    #[test]
    fn nvext_token_data_prompt_is_the_token_data_ids() {
        // A `nvext_token_data` chat request's prompt is `nvext.token_data`, not
        // the placeholder messages: ISL is the ID count and the seed/budget
        // run over the IDs, exactly like an id-array completions prompt.
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "shape replay"}],
            "max_tokens": 8,
            "ignore_eos": true,
            "nvext": {"token_data": [11, 22, 33, 44, 55]},
        }))
        .unwrap();
        assert_eq!(req.token_data(), Some(&[11u32, 22, 33, 44, 55][..]));
        let req_gen = GenRequest::Chat(&req);
        let (text, out) = tokenize_request_with_fixed_output_tokens(&req_gen, None, false);
        assert_eq!(out.prompt_token_count, 5, "ISL is the token-ID count");
        assert_eq!(text, "11 22 33 44 55");
        // ignore_eos => the output is exactly the max_tokens budget, so the
        // (large) token-in prompt does not change the generation budget.
        assert_eq!(out.count(), 8);
        assert_eq!(out.finish_reason, "length");
        assert_eq!(out.usage().prompt_tokens, 5);
    }

    #[test]
    fn nvext_token_data_bill_full_prompt_does_not_bill_placeholders() {
        // The placeholder messages are not the prompt, so even under
        // `--usage-bill-full-prompt` they add nothing to the token-ID ISL.
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "a system prompt that would bill"},
                {"role": "user", "content": "shape replay"},
            ],
            "nvext": {"token_data": [1, 2, 3]},
        }))
        .unwrap();
        let req_gen = GenRequest::Chat(&req);
        let (_, out) = tokenize_request_with_fixed_output_tokens(&req_gen, None, true);
        assert_eq!(out.prompt_token_count, 3);
    }

    #[test]
    fn empty_token_data_falls_back_to_the_message_prompt() {
        // An empty `token_data` array is treated as absent, so the ordinary
        // message path still tokenizes the user text.
        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello world"}],
            "nvext": {"token_data": []},
        }))
        .unwrap();
        assert_eq!(req.token_data(), None);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.prompt_token_count, 3);
    }

    #[test]
    fn reasoning_clamps_to_budget() {
        let req = chat("qwen", "short");
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.reasoning_tokens, 16);
    }

    #[test]
    fn explicit_none_reasoning_effort_keeps_content_budget() {
        // The audio-transcription handler wraps its fixed "transcribe" prompt
        // in a chat request and requests `none` explicitly. A reasoning-capable
        // model must spend no reasoning tokens, leaving the whole (small)
        // budget for the content the handler serializes as `text`.
        let mut req = chat("openai/gpt-oss-120b", "transcribe");
        req.reasoning_effort = Some(ReasoningEffort::None);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.reasoning_tokens, 0);
        assert!(
            !out.tokens.is_empty(),
            "content budget must not be exhausted"
        );
    }

    #[test]
    fn non_reasoning_model_no_reasoning_tokens() {
        let req = chat("gpt-4", "hello");
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.reasoning_tokens, 0);
    }

    #[test]
    fn ignore_eos_fills_max_tokens() {
        let mut req = chat("gpt-4", "hello world this is content");
        req.max_tokens = Some(100);
        req.ignore_eos = true;
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert_eq!(out.tokens.len(), 100);
        assert_eq!(out.finish_reason, "length");
    }

    #[test]
    fn deterministic_for_same_input() {
        let req = chat("gpt-4", "same input");
        let req_gen = GenRequest::Chat(&req);
        let a = tokenize_request(&req_gen);
        let b = tokenize_request(&req_gen);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.count(), b.count());
    }

    #[test]
    fn empty_messages_still_yields_output_tokens() {
        // A request with no extractable text (e.g. NativeGraph start node with
        // empty messages or an empty-string user message) must still return
        // output tokens so the transport classifies the reply as Completed
        // rather than Failed. The explicit 64-token cap below bounds the reply.
        let mut req = chat("gpt-4", "");
        req.max_tokens = Some(64);
        let req_gen = GenRequest::Chat(&req);
        let out = tokenize_request(&req_gen);
        assert!(
            !out.tokens.is_empty(),
            "empty prompt must still generate output tokens"
        );
        assert!(out.tokens.len() <= 64, "must respect max_tokens");
        assert_eq!(out.prompt_token_count, 0);
    }

    #[test]
    fn embedding_has_no_output_tokens() {
        let req = CreateEmbeddingRequest {
            model: "emb".into(),
            input: EmbeddingInput::String("hello world".into()),
            encoding_format: None,
            user: None,
            dimensions: None,
        };
        let req_gen = GenRequest::Embedding(&req);
        let out = tokenize_request(&req_gen);
        assert!(out.tokens.is_empty());
        assert!(out.prompt_token_count > 0);
    }

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: Value::String(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    #[test]
    fn count_tokens_in_matches_tokenize() {
        for text in [
            "",
            "a",
            "hello world",
            "the quick brown fox jumps over the lazy dog",
            "  leading and   irregular\twhitespace\n\nhere ",
            "unicode: héllo wörld ünïcode padding text",
        ] {
            assert_eq!(
                count_tokens_in(text),
                tokenize(text).len(),
                "count mismatch for {text:?}"
            );
        }
    }

    #[test]
    fn prompt_tokens_bill_user_role_only_by_default() {
        // Oracle parity (`_extract_prompt_tokens`): the
        // default bills user-role text only — system prompts, assistant/tool
        // history, and tool schemas do not move `prompt_token_count`.
        let mut req = chat("gpt-4", "do the thing");
        let user_only = tokenize_request(&GenRequest::Chat(&req)).prompt_token_count;
        req.messages.insert(
            0,
            Message {
                role: "system".into(),
                content: serde_json::json!([
                    {"type": "text", "text": "you are a helpful assistant"},
                    {"type": "image_url", "image_url": {"url": "http://example.invalid/x.png"}},
                ]),
                tool_calls: None,
                tool_call_id: None,
            },
        );
        req.tools = Some(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the sandbox filesystem",
            },
        }]));
        req.messages.push({
            let mut assistant = message("assistant", "");
            assistant.tool_calls = Some(serde_json::json!([{
                "id": "call_0",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\": \"/tmp/example\"}"},
            }]));
            assistant
        });
        req.messages
            .push(message("tool", "the file contents for this turn"));
        let with_history = tokenize_request(&GenRequest::Chat(&req)).prompt_token_count;
        assert_eq!(
            with_history, user_only,
            "default billing must ignore non-user roles and tool schemas"
        );
    }

    #[test]
    fn prompt_tokens_bill_every_role_and_grow_across_turns_with_opt_in() {
        // `--usage-bill-full-prompt`: a multi-turn agent replay sees
        // `usage.prompt_tokens` grow as the system prompt and the
        // assistant/tool history accumulate, the way a real server bills.
        let full = |req: &ChatCompletionRequest| {
            tokenize_request_with_fixed_output_tokens(&GenRequest::Chat(req), None, true)
                .1
                .prompt_token_count
        };
        let mut req = chat("gpt-4", "do the thing");
        let user_only = full(&req);

        // A non-user message counts, including its structured text parts; the
        // media part alongside them has no defined cost.
        req.messages.insert(
            0,
            Message {
                role: "system".into(),
                content: serde_json::json!([
                    {"type": "text", "text": "you are a helpful assistant"},
                    {"type": "image_url", "image_url": {"url": "http://example.invalid/x.png"}},
                ]),
                tool_calls: None,
                tool_call_id: None,
            },
        );
        let with_system = full(&req);
        assert_eq!(
            with_system,
            user_only + count_tokens_in("you are a helpful assistant")
        );

        // The declared tool schemas are part of the rendered prompt too.
        req.tools = Some(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the sandbox filesystem",
            },
        }]));
        let mut previous = full(&req);
        assert!(
            previous > with_system,
            "tool schemas must bill prompt tokens"
        );

        for turn in 0..3 {
            let mut assistant = message("assistant", "");
            assistant.tool_calls = Some(serde_json::json!([{
                "id": format!("call_{turn}"),
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\": \"/tmp/example\"}"},
            }]));
            req.messages.push(assistant);
            req.messages
                .push(message("tool", "the file contents for this turn"));
            let current = full(&req);
            assert!(
                current > previous,
                "turn {turn}: prompt tokens must grow ({previous} -> {current})"
            );
            previous = current;
        }
    }

    #[test]
    fn generated_output_is_unchanged_by_extra_roles() {
        // Reply length stays keyed on the user-role text: adding history must
        // move usage accounting (under the opt-in) without perturbing
        // generation.
        let req = chat("gpt-4", "hello world this is the query");
        let baseline = tokenize_request(&GenRequest::Chat(&req));
        let mut req = req;
        req.messages
            .insert(0, message("system", "a lengthy system preamble goes here"));
        let with_system = tokenize_request(&GenRequest::Chat(&req));
        assert_eq!(baseline.tokens, with_system.tokens);
        assert_eq!(
            with_system.prompt_token_count, baseline.prompt_token_count,
            "default billing is user-role only"
        );
        let with_system_full =
            tokenize_request_with_fixed_output_tokens(&GenRequest::Chat(&req), None, true).1;
        assert!(
            with_system_full.prompt_token_count > baseline.prompt_token_count,
            "opt-in full billing counts the system preamble"
        );
    }
}
