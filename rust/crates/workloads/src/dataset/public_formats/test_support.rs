// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared test-only harness for the public dataset formats: registry and
//! compose helpers, tokenizer and fetcher stubs, the per-format tests, and
//! the MT-Bench oracle-golden consumer.

use std::io::Cursor;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dataset::DatasetSource;
use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::pick_hf_coordinates;
use crate::dataset::loader::{
    DatasetLoader, LoadConfig, RawRow, RowCapBoundedSourceCell, RowOrigin, TypedRowPayload,
};
use crate::dataset::loaders::compose::{
    ComposeConfig, Composer, SessionIdGenerator, WindowComposer,
};
use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
use crate::dataset::model::{Conversation, Turn};
use crate::dataset::public_formats::BuiltinPublicDatasetFormats;
use crate::dataset::public_formats::accuracy::{AccuracyComposer, AccuracyDatasetLoader};
use crate::dataset::public_formats::benchmarks::{
    MmvuComposer, MmvuDatasetLoader, MtBenchComposer, MtBenchDatasetLoader, SpecBenchComposer,
    SpecBenchDatasetLoader, SpeedBenchComposer, SpeedBenchDatasetLoader, prepass_pool_threads,
    prepass_thread_cap, selected_prompt_bytes,
};
use crate::dataset::public_formats::huggingface::{
    HfAutoComposer, HfAutoDatasetLoader, HfConversationComposer, HfConversationDatasetLoader,
    HfInstructionComposer, HfInstructionDatasetLoader, MULTI_TURN_PREPASS_MIN_ROWS,
    PARALLEL_PREPASS_MIN_ROWS,
};
use crate::dataset::public_formats::sharegpt::{
    SHAREGPT_TOKENIZER_BATCH_SIZE, ShareGptComposer, ShareGptDatasetLoader,
};
use crate::dataset::public_formats::support::compose_text_turn;
use crate::input::dataset_builders::build_public_dataset;
use crate::input::dataset_input::PublicDatasetSpec;
#[cfg(not(windows))]
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::TokenizerError;
use aiperf_core::model::exchange::TokenizerResult;
use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_core::rng::{RngRoot, SamplingDistribution};
use aiperf_core::segment_store::{ContentMetadata, LayeredSegmentBuilder, MediaKind, SegmentStore};
use aiperf_core::tokenizers::TiktokenTokenizer;
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::{Map, Value, json};

fn registry_with_public_formats() -> LoaderRegistry {
    let mut registry = LoaderRegistry::with_core_formats().unwrap();
    BuiltinPublicDatasetFormats::apply(&mut registry).unwrap();
    registry
}

#[test]
fn actual_oracle_row_type_detection() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/dataset/v1/detection_goldens.json"
    ))
    .unwrap();
    assert_eq!(
        fixture["oracle_revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    let registry = registry_with_public_formats();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let source = DatasetSource::Inline(case["row"].clone());
        let probe = registry.probe(&source).unwrap();
        assert!(
            !registry.get("h_cua_perf").unwrap().loader.can_load(&probe),
            "{name}: public-only h_cua_perf must not claim a file row"
        );
        assert!(
            !registry.get("mooncake_hf").unwrap().loader.can_load(&probe),
            "{name}: public-only mooncake_hf must not claim a file row"
        );
        let result = registry
            .detect(&probe, name)
            .map(|format| format.name.clone());
        if let Some(expected) = case["composer"]["detected"].as_str() {
            assert_eq!(result.unwrap(), expected, "{name}");
        } else {
            assert!(result.is_err(), "{name}: {result:?}");
        }
    }
}

#[test]
fn public_format_bundle_preserves_declaration_order() {
    const PUBLIC_FORMATS: &[&str] = &[
        "accuracy",
        "sharegpt",
        "hf_instruction_response",
        "hf_conversation",
        "hf",
        "mt_bench",
        "mmvu",
        "spec_bench",
        "speed_bench",
        "h_cua_perf",
        "speed_bench_qualitative",
        "speed_bench_throughput_1k",
        "speed_bench_throughput_2k",
        "speed_bench_throughput_8k",
        "speed_bench_throughput_16k",
        "speed_bench_throughput_32k",
        "speed_bench_throughput_100k",
        "mooncake_hf",
    ];

    let registry = registry_with_public_formats();
    let names = registry
        .names()
        .filter(|name| PUBLIC_FORMATS.contains(name))
        .collect::<Vec<_>>();

    assert_eq!(names, PUBLIC_FORMATS);
}

fn word_tokens(text: &str) -> Vec<u32> {
    text.split_whitespace()
        .map(|word| {
            word.bytes().fold(1_u32, |hash, byte| {
                hash.wrapping_mul(31).wrapping_add(u32::from(byte))
            })
        })
        .collect()
}

struct ScalarWordTokenizer;

impl TextTokenizer for ScalarWordTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(word_tokens(text))
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "scalar-word"
    }
}

/// Counts scalar `encode` calls so a test can prove a composer encodes each
/// prompt once — on the prepass — instead of encoding it again on the serial
/// compose pass.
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

    fn count(&self) -> usize {
        self.encodes.load(Ordering::Relaxed)
    }
}

impl TextTokenizer for CountingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.encodes.fetch_add(1, Ordering::Relaxed);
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

    fn name(&self) -> &str {
        self.inner.name()
    }
}

/// Records the OS thread name of every `encode` call, so a test can assert
/// *where* the encoding ran and not merely how often.
struct ThreadRecordingTokenizer {
    inner: TiktokenTokenizer,
    threads: Mutex<Vec<Option<String>>>,
}

impl ThreadRecordingTokenizer {
    fn new() -> Self {
        Self {
            inner: TiktokenTokenizer::builtin(),
            threads: Mutex::new(Vec::new()),
        }
    }

    fn thread_names(&self) -> Vec<Option<String>> {
        self.threads
            .lock()
            .expect("thread recorder lock is never poisoned")
            .clone()
    }
}

impl TextTokenizer for ThreadRecordingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.threads
            .lock()
            .expect("thread recorder lock is never poisoned")
            .push(std::thread::current().name().map(str::to_owned));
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

    fn name(&self) -> &str {
        self.inner.name()
    }
}

/// A real [`TiktokenTokenizer`] whose batch decision is either delegated to it
/// or pinned to the serial per-text loop, with both encode entry points
/// counted.
///
/// The mock gate tokenizers prove the composer *consults* the gate. This
/// wrapper drives the production backend so a test can prove the gate's two
/// paths produce identical ids on real tokenization, not only on a stub whose
/// batch and scalar paths both return the same canned vector.
struct RealTokenGateTokenizer {
    inner: TiktokenTokenizer,
    /// Force the serial per-text loop regardless of the corpus total, so the
    /// reference leg runs the same real backend through the other path.
    pin_serial: bool,
    scalar_calls: AtomicUsize,
    batch_calls: AtomicUsize,
}

impl RealTokenGateTokenizer {
    /// The production decision: a corpus at or above the spawn threshold takes
    /// the batch path on a cold backend.
    fn real() -> Self {
        Self {
            inner: TiktokenTokenizer::builtin(),
            pin_serial: false,
            scalar_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
        }
    }

    /// The same real backend, pinned to the serial per-text loop.
    fn serial() -> Self {
        Self {
            inner: TiktokenTokenizer::builtin(),
            pin_serial: true,
            scalar_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
        }
    }

    fn scalar_calls(&self) -> usize {
        self.scalar_calls.load(Ordering::Relaxed)
    }

    fn batch_calls(&self) -> usize {
        self.batch_calls.load(Ordering::Relaxed)
    }
}

impl TextTokenizer for RealTokenGateTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.scalar_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.encode(text)
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.encode_batch(texts)
    }

    fn count(&self, text: &str) -> TokenizerResult<usize> {
        self.inner.count(text)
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

    fn prefers_batch_encode(&self) -> bool {
        !self.pin_serial && self.inner.prefers_batch_encode()
    }

    fn prefers_batch_encode_for(&self, total_bytes: usize) -> bool {
        !self.pin_serial && self.inner.prefers_batch_encode_for(total_bytes)
    }

    fn prepare_encode_path(&self, total_bytes: usize) {
        if !self.pin_serial {
            self.inner.prepare_encode_path(total_bytes);
        }
    }

    fn prepare_batch_for(&self, total_bytes: usize, parallelism: usize) -> bool {
        if self.pin_serial {
            false
        } else {
            self.inner.prepare_batch_for(total_bytes, parallelism)
        }
    }

    fn count_batch_parallelism(&self) -> usize {
        self.inner.count_batch_parallelism()
    }

    fn name(&self) -> &str {
        if self.pin_serial {
            "real-token-gate-serial"
        } else {
            "real-token-gate"
        }
    }
}

/// One observable tokenizer call, in the order it happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrepareEvent {
    /// The seam published the encode path for this batch total.
    Prepare(usize),
    /// `encode` was called.
    Encode,
}

/// The production seam's serial break-even for the `cl100k_base` family.
///
/// `serial_amortize_bytes` in the core crate's `tokenizers::tiktoken` module,
/// mirrored so [`PrepareRecordingTokenizer`] publishes exactly where a
/// `cl100k_base` `TiktokenTokenizer` would. (`o200k_base`'s is four times
/// larger; this double has no encoding, so it mirrors the smaller one.)
const SEAM_AMORTIZE_BYTES: usize = 512 * 1024;

/// The width at which the production seam's publication break-even stops
/// growing, for the `cl100k_base` family.
///
/// `width_saturation` in the core crate's `tokenizers::tiktoken` module.
const SEAM_WIDTH_SATURATION: usize = 8;

/// Records the batch totals a composer states and the encodes that follow, in
/// call order.
///
/// The prompt-list prepass must state the whole batch's byte total once, before
/// its first encode, so a cold build can publish a backend's one-time
/// encode-path setup. Recording the interleaved sequence — not just the totals —
/// makes that ordering executable: a prepare moved after the first encode
/// changes the log. The widths stated to the seam are recorded too, because the
/// seam scales its publication bound by the caller's own pool.
struct PrepareRecordingTokenizer {
    events: Mutex<Vec<PrepareEvent>>,
    widths: Mutex<Vec<usize>>,
}

impl PrepareRecordingTokenizer {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
            widths: Mutex::new(Vec::new()),
        }
    }

    fn events(&self) -> Vec<PrepareEvent> {
        self.events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn prepares(&self) -> Vec<usize> {
        self.events()
            .into_iter()
            .filter_map(|event| match event {
                PrepareEvent::Prepare(total) => Some(total),
                PrepareEvent::Encode => None,
            })
            .collect()
    }

    fn widths(&self) -> Vec<usize> {
        self.widths
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn encode_count(&self) -> usize {
        self.events()
            .iter()
            .filter(|event| matches!(event, PrepareEvent::Encode))
            .count()
    }

    fn record_prepare(&self, total_bytes: usize) {
        self.events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(PrepareEvent::Prepare(total_bytes));
    }
}

impl TextTokenizer for PrepareRecordingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.events
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(PrepareEvent::Encode);
        Ok(word_tokens(text))
    }

    fn prepare_encode_path(&self, total_bytes: usize) {
        self.record_prepare(total_bytes);
    }

    fn prepare_batch_for(&self, total_bytes: usize, parallelism: usize) -> bool {
        // Mirror `TiktokenTokenizer::prepare_batch_for`: the serial walk is
        // published only when the caller's own pool can repay it, at
        // `SEAM_AMORTIZE_BYTES * min(parallelism, SEAM_WIDTH_SATURATION)`.
        self.widths
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(parallelism);
        if total_bytes
            >= SEAM_AMORTIZE_BYTES.saturating_mul(parallelism.clamp(1, SEAM_WIDTH_SATURATION))
        {
            self.record_prepare(total_bytes);
        }
        false
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "prepare-recording"
    }
}

struct BatchOnlyTokenizer {
    expected_batch_sizes: &'static [usize],
    next_batch: AtomicUsize,
}

impl BatchOnlyTokenizer {
    fn accepting_any_bounded_batch() -> Self {
        Self {
            expected_batch_sizes: &[],
            next_batch: AtomicUsize::new(0),
        }
    }

    fn expecting(expected_batch_sizes: &'static [usize]) -> Self {
        Self {
            expected_batch_sizes,
            next_batch: AtomicUsize::new(0),
        }
    }
}

impl TextTokenizer for BatchOnlyTokenizer {
    fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
        Err(TokenizerError::Encode(
            "scalar encoding is forbidden".into(),
        ))
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        if texts.len() > SHAREGPT_TOKENIZER_BATCH_SIZE {
            return Err(TokenizerError::Encode(format!(
                "batch contains {} texts, maximum is {SHAREGPT_TOKENIZER_BATCH_SIZE}",
                texts.len()
            )));
        }
        let batch = self.next_batch.fetch_add(1, Ordering::Relaxed);
        if !self.expected_batch_sizes.is_empty()
            && self.expected_batch_sizes.get(batch).copied() != Some(texts.len())
        {
            return Err(TokenizerError::Encode(format!(
                "batch {batch} contained {} texts, expected {:?}",
                texts.len(),
                self.expected_batch_sizes.get(batch)
            )));
        }
        Ok(texts.iter().map(|text| word_tokens(text)).collect())
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "batch-only"
    }
}

struct ShortBatchTokenizer;

impl TextTokenizer for ShortBatchTokenizer {
    fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
        Err(TokenizerError::Encode(
            "scalar encoding is forbidden".into(),
        ))
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        let mut encodings = texts
            .iter()
            .map(|text| word_tokens(text))
            .collect::<Vec<_>>();
        encodings.pop();
        Ok(encodings)
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "short-batch"
    }
}

/// A tokenizer whose batch preference is configurable and whose two encode
/// entry points are counted, so a test can prove which path a composer took.
///
/// With both preferences `false` the batch entry point also fails: a composer
/// that ignores the gate cannot silently succeed through it.
struct GateCountingTokenizer {
    prefers_batch: bool,
    /// The total-aware seam's answer, which a cold backend can report as `true`
    /// while its short-batch preference stays `false`.
    prefers_batch_for_total: bool,
    scalar_calls: AtomicUsize,
    batch_calls: AtomicUsize,
}

impl GateCountingTokenizer {
    fn new(prefers_batch: bool) -> Self {
        Self {
            prefers_batch,
            prefers_batch_for_total: prefers_batch,
            scalar_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
        }
    }

    /// A cold backend: no short-batch preference, but the batch is cheaper once
    /// the whole corpus total repays its setup.
    fn new_total_aware() -> Self {
        Self {
            prefers_batch: false,
            prefers_batch_for_total: true,
            scalar_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
        }
    }

    fn scalar_calls(&self) -> usize {
        self.scalar_calls.load(Ordering::Relaxed)
    }

    fn batch_calls(&self) -> usize {
        self.batch_calls.load(Ordering::Relaxed)
    }
}

impl TextTokenizer for GateCountingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.scalar_calls.fetch_add(1, Ordering::Relaxed);
        Ok(word_tokens(text))
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        if !self.prefers_batch && !self.prefers_batch_for_total {
            return Err(TokenizerError::Encode(
                "batch encoding must not run for a serial-only backend".into(),
            ));
        }
        Ok(texts.iter().map(|text| word_tokens(text)).collect())
    }

    fn prefers_batch_encode(&self) -> bool {
        self.prefers_batch
    }

    fn prefers_batch_encode_for(&self, _total_bytes: usize) -> bool {
        self.prefers_batch_for_total
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        if self.prefers_batch {
            "gate-counting-batch"
        } else if self.prefers_batch_for_total {
            "gate-counting-total-aware"
        } else {
            "gate-counting-serial"
        }
    }
}

struct MockRevisionFetcher {
    info: Bytes,
    file: Bytes,
    urls: Mutex<Vec<String>>,
}

struct StaticFetcher(Bytes);

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for StaticFetcher {
    async fn fetch(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        Ok(self.0.clone())
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for MockRevisionFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        self.urls.lock().unwrap().push(url.to_string());
        if url.contains("/revision/") {
            Ok(self.info.clone())
        } else if url.contains("/resolve/") {
            Ok(self.file.clone())
        } else {
            Err(DatasetError::Validation(format!(
                "unexpected mock URL {url}"
            )))
        }
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

async fn build(
    loader: Arc<dyn DatasetLoader>,
    composer: Arc<dyn Composer>,
    source: Value,
    options: Map<String, Value>,
) -> Result<crate::dataset::Dataset> {
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options;
    build_with_config(
        loader,
        composer,
        source,
        &compose,
        &TiktokenTokenizer::builtin(),
    )
    .await
}

async fn build_with_config(
    loader: Arc<dyn DatasetLoader>,
    composer: Arc<dyn Composer>,
    source: Value,
    compose: &ComposeConfig,
    tokenizer: &dyn TextTokenizer,
) -> Result<crate::dataset::Dataset> {
    let mut registry = LoaderRegistry::new();
    let name = loader.name().to_string();
    registry.register(DatasetFormatRegistration::new(loader, composer))?;
    registry
        .build_dataset(
            Some(&name),
            &LoadConfig::new(DatasetSource::Inline(source)),
            compose,
            tokenizer,
        )
        .await
}

#[tokio::test]
async fn accuracy_carries_real_correlation_and_both_chat_completion_views() {
    let mut options = Map::new();
    options.insert(
        "accuracy_system_prompt".into(),
        Value::String("brief".into()),
    );
    let dataset = build(
            Arc::new(AccuracyDatasetLoader),
            Arc::new(AccuracyComposer),
            json!([{"prompt":"Q?","task":"math","correlation_id":"problem-1","metadata":{"generation_size":5},"extra_body":{"temperature":0.2,"stop":["Q:"]}}]),
            options,
        ).await.unwrap();
    let conversation = &dataset.conversations()[0];
    assert_eq!(
        conversation
            .accuracy
            .as_ref()
            .unwrap()
            .correlation_id
            .as_str(),
        "problem-1"
    );
    assert!(conversation.turns[0].raw_messages.is_some());
    assert_eq!(conversation.turns[0].max_tokens, Some(5));
    assert!(!conversation.turns[0].content.is_empty());
    assert!(conversation.turns[0].extra_body.is_some());
}

/// Compose accuracy rows directly, bypassing the registry.
///
/// The loader/registry path performs unrelated per-run setup, so a test that
/// measures or inspects composition calls this instead.
fn compose_accuracy_rows(tasks: &[String]) -> Result<Vec<Conversation>> {
    let rows = tasks
        .iter()
        .map(|task| {
            // One prompt for every row keeps all other per-row allocation
            // identical between fixtures that differ only in their tasks.
            json!({"prompt": "the same prompt for every row", "task": task})
        })
        .collect();
    compose_accuracy_values(rows)
}

/// Compose already-authored accuracy row values through the real composer.
fn compose_accuracy_values(rows: Vec<Value>) -> Result<Vec<Conversation>> {
    let rows = rows
        .into_iter()
        .enumerate()
        .map(|(index, value)| RawRow {
            source_scope: None,
            value,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index },
        })
        .collect();
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));
    let tokenizer = TiktokenTokenizer::builtin();
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    AccuracyComposer.compose(
        rows,
        &config,
        &tokenizer,
        &mut segments,
        &mut programs,
        &mut session_ids,
    )
}

/// The default accuracy body is `[{"role":"user","content":prompt}]`, which the
/// interned prompt text already renders byte-for-byte. Interning a second
/// `raw_messages` wire for it forces every resident lowering pass to parse the
/// wire into a `Value` tree, clone each message, and re-serialize it.

#[test]
fn accuracy_default_body_interns_text_without_a_raw_messages_wire() {
    let conversations = compose_accuracy_rows(&["math".to_owned()]).unwrap();
    let turn = &conversations[0].turns[0];
    assert!(
        turn.raw_messages.is_none(),
        "the default single-message body must render from the interned text, not a raw_messages wire"
    );
    assert_eq!(turn.role.as_deref(), Some("user"));
    assert!(
        !turn.content.is_empty(),
        "the prompt text must still be interned for the formatter to render"
    );
    assert!(
        turn.input_tokens.is_some_and(|tokens| tokens > 0),
        "the prompt's authoritative token count must survive the fast path"
    );
}

/// An authored `raw_messages` array (or a configured system prompt) still needs
/// the wire: the text path renders one message, and only the wire preserves the
/// authored message structure.
#[test]
fn accuracy_authored_messages_still_intern_the_wire() {
    let conversations = compose_accuracy_values(vec![json!({
        "prompt": "Q?",
        "task": "math",
        "raw_messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "Q?"}
        ],
    })])
    .unwrap();
    assert!(
        conversations[0].turns[0].raw_messages.is_some(),
        "authored message structure must keep its wire"
    );
}

#[test]
fn accuracy_shares_the_task_handle_between_problems_with_the_same_task() {
    let tasks = ["alpha", "alpha", "beta", "alpha", "beta"]
        .map(str::to_owned)
        .to_vec();
    let conversations = compose_accuracy_rows(&tasks).unwrap();
    let task = |index: usize| {
        conversations[index]
            .accuracy
            .as_ref()
            .expect("composed accuracy conversation carries an association")
            .task
            .clone()
    };

    assert_eq!(&*task(0), "alpha");
    assert_eq!(&*task(2), "beta");
    assert!(
        Arc::ptr_eq(&task(0), &task(1)),
        "problems naming the same task must share one allocation"
    );
    assert!(Arc::ptr_eq(&task(2), &task(4)));
    assert!(
        !Arc::ptr_eq(&task(0), &task(2)),
        "problems naming different tasks must not share an allocation"
    );
}

/// Fails on the pre-interning composer, where every problem allocated its own
/// task string and the two fixtures cost the same.
#[cfg(not(windows))]
#[test]
fn accuracy_interning_allocates_task_once_per_distinct_value() {
    const ROWS: usize = 16;
    let distinct: Vec<String> = (0..ROWS).map(|index| format!("task-{index:02}")).collect();
    let repeated: Vec<String> = (0..ROWS)
        .map(|index| ["alpha", "beta", "gamma", "delta"][index % 4].to_owned())
        .collect();

    // Warm up one-time shared state (tokenizer construction, lazy singletons)
    // so it is not charged to whichever fixture is measured first.
    compose_accuracy_rows(&distinct).unwrap();
    compose_accuracy_rows(&repeated).unwrap();

    let probe = AllocationProbe::start();
    let repeated_conversations = compose_accuracy_rows(&repeated).unwrap();
    let repeated_sample = probe.finish();
    drop(repeated_conversations);

    let probe = AllocationProbe::start();
    let distinct_conversations = compose_accuracy_rows(&distinct).unwrap();
    let distinct_sample = probe.finish();
    drop(distinct_conversations);

    assert!(
        distinct_sample.allocation_count >= repeated_sample.allocation_count + (ROWS as u64 / 2),
        "interning must allocate once per distinct task: repeated={repeated_sample:?} \
         distinct={distinct_sample:?}"
    );
}

/// The documented `--accuracy-benchmark` path emits `raw_messages`, so the
/// composer encodes each row's prompt twice: once for the interned segment's
/// count and once inside the payload walk that prices `input_tokens`. A
/// configured system prompt is a third text, and it is the same text on every
/// row.
///
/// Fails on the pre-memo composer, which made `2 * rows` encodes without a
/// system prompt and `3 * rows` with one.
#[test]
fn accuracy_token_memo_encodes_each_distinct_text_once() {
    struct CountingTokenizer {
        inner: TiktokenTokenizer,
        calls: AtomicUsize,
    }
    impl TextTokenizer for CountingTokenizer {
        fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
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
        fn name(&self) -> &str {
            self.inner.name()
        }
    }

    const ROWS: usize = 8;
    const SYSTEM: &str = "Please reason step by step.";
    let prompts: Vec<String> = (0..ROWS)
        .map(|index| format!("Question: {index}?\nAnswer:"))
        .collect();
    let reference = TiktokenTokenizer::builtin();
    let tokens = |text: &str| reference.encode(text).unwrap().len() as u64;

    let compose_with = |system: Option<&str>, tokenizer: &dyn TextTokenizer| {
        let rows: Vec<RawRow> = prompts
            .iter()
            .enumerate()
            .map(|(index, prompt)| RawRow {
                source_scope: None,
                value: json!({
                    "prompt": prompt,
                    "task": "gsm8k",
                    "raw_messages": [{"role": "user", "content": prompt}],
                }),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            })
            .collect();
        let mut config = ComposeConfig::new("model", RngRoot::new(Some(5)));
        if let Some(system) = system {
            config
                .format_options
                .insert("accuracy_system_prompt".into(), json!(system));
        }
        let mut segments = LayeredSegmentBuilder::new();
        let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
        let mut session_ids = SessionIdGenerator::new("session");
        AccuracyComposer
            .compose(
                rows,
                &config,
                tokenizer,
                &mut segments,
                &mut programs,
                &mut session_ids,
            )
            .unwrap()
    };

    // No system prompt: the prompt is the only distinct text on each row.
    let tokenizer = CountingTokenizer {
        inner: TiktokenTokenizer::builtin(),
        calls: AtomicUsize::new(0),
    };
    let conversations = compose_with(None, &tokenizer);
    assert_eq!(
        tokenizer.calls.load(Ordering::Relaxed),
        ROWS,
        "a row's prompt must be encoded once, not once per count"
    );
    for (conversation, prompt) in conversations.iter().zip(&prompts) {
        assert_eq!(conversation.turns[0].input_tokens, Some(tokens(prompt)));
    }

    // With a system prompt: the prompt, the `"{system}\n\n{prompt}"` composite
    // that becomes the segment text, and the one shared system prompt.
    let tokenizer = CountingTokenizer {
        inner: TiktokenTokenizer::builtin(),
        calls: AtomicUsize::new(0),
    };
    let conversations = compose_with(Some(SYSTEM), &tokenizer);
    assert_eq!(
        tokenizer.calls.load(Ordering::Relaxed),
        2 * ROWS + 1,
        "the shared system prompt must be encoded once for the whole load"
    );
    for (conversation, prompt) in conversations.iter().zip(&prompts) {
        assert_eq!(
            conversation.turns[0].input_tokens,
            Some(tokens(SYSTEM) + tokens(prompt))
        );
    }
}

#[tokio::test]
async fn accuracy_rejects_non_object_generation_extras() {
    let error = build(
        Arc::new(AccuracyDatasetLoader),
        Arc::new(AccuracyComposer),
        json!([{"prompt":"Q?","task":"math","extra_body":[]}]),
        Map::new(),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("extra_body must be an object"));
}

#[tokio::test]
async fn sharegpt_uses_every_adjacent_human_gpt_pair() {
    let dataset = build(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        json!([{"conversations":[
            {"from":"human","value":"one two three four"},
            {"from":"gpt","value":"a b c d"},
            {"from":"human","value":"five six seven eight"},
            {"from":"gpt","value":"e f g h"}
        ]}]),
        Map::new(),
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations()[0].turns.len(), 2);
}

#[tokio::test]
async fn sharegpt_batch_reconstruction_preserves_semantics() {
    let valid_row = json!({"conversations":[
        {"from":"human","value":"one two three four"},
        {"from":"gpt","value":"five six seven"},
        {"from":"human","value":"eight nine"},
        {"from":"gpt","value":"ten eleven"}
    ]});
    let mixed_source = Value::Array(vec![
        json!({"conversations":[
            {"from":"human","value":"short"},
            {"from":"gpt","value":"two words"}
        ]}),
        valid_row.clone(),
        json!({"conversations":[
            {"from":"human","value":"one two three four five"},
            {"from":"gpt","value":"six seven"}
        ]}),
        json!({"conversations":[
            {"from":"human","value":"one two three four"},
            {"from":"gpt","value":"five six seven eight"}
        ]}),
        json!({"conversations":[{"from":"human","value":"malformed only"}]}),
    ]);
    let configured = || {
        let mut config = ComposeConfig::new("model", RngRoot::new(Some(5)));
        config
            .format_options
            .insert("min_sequence_tokens".into(), Value::from(2));
        config
            .format_options
            .insert("max_prompt_tokens".into(), Value::from(4));
        config
            .format_options
            .insert("max_total_tokens".into(), Value::from(7));
        config
    };

    let scalar = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        mixed_source.clone(),
        &configured(),
        &ScalarWordTokenizer,
    )
    .await
    .unwrap();
    let batched = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        mixed_source,
        &configured(),
        &BatchOnlyTokenizer::accepting_any_bounded_batch(),
    )
    .await
    .unwrap();
    let valid_only = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        Value::Array(vec![valid_row]),
        &configured(),
        &ScalarWordTokenizer,
    )
    .await
    .unwrap();

    assert_eq!(batched.conversations(), scalar.conversations());
    assert_eq!(batched.conversations().len(), 1);
    assert_eq!(
        batched.conversations()[0].session_id,
        valid_only.conversations()[0].session_id
    );
    let turns = &batched.conversations()[0].turns;
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].input_tokens, Some(4));
    assert_eq!(turns[0].max_tokens, Some(3));
    assert_eq!(turns[1].input_tokens, Some(2));
    assert_eq!(turns[1].max_tokens, Some(2));
    let first = turns[0].content[0].handles[0];
    let second = turns[1].content[0].handles[0];
    for (handle, token_count) in [(first, 4), (second, 2)] {
        let node = batched.segments().node(handle).unwrap();
        assert_eq!(node.role(), Some("user"));
        assert_eq!(node.token_count(), Some(token_count));
    }
    assert_eq!(batched.segments().len(), scalar.segments().len());
    for handle in batched.segments().handles() {
        let actual = batched.segments().node(handle).unwrap();
        let expected = scalar.segments().node(handle).unwrap();
        assert_eq!(actual.metadata, expected.metadata);
        assert_eq!(
            batched.segments().bytes(actual.bytes.unwrap()).unwrap(),
            scalar.segments().bytes(expected.bytes.unwrap()).unwrap()
        );
    }

    let mut override_config = configured();
    override_config.output_length_distribution = Some(SamplingDistribution::fixed(9.0).unwrap());
    let overridden = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        json!([{"conversations":[
            {"from":"human","value":"one two"},
            {"from":"gpt","value":"short"}
        ]}]),
        &override_config,
        &BatchOnlyTokenizer::accepting_any_bounded_batch(),
    )
    .await
    .unwrap();
    assert_eq!(overridden.conversations().len(), 1);
    assert_eq!(overridden.conversations()[0].turns[0].max_tokens, Some(1));
}

#[tokio::test]
async fn sharegpt_batch_encoding_is_bounded_at_4096_texts() {
    let mut rows = (0..2_047)
        .map(|index| {
            json!({"conversations":[
                {"from":"human","value":format!("prompt {index} alpha beta")},
                {"from":"gpt","value":"completion gamma delta epsilon"}
            ]})
        })
        .collect::<Vec<_>>();
    rows.push(json!({"conversations":[
        {"from":"human","value":"short"},
        {"from":"gpt","value":"invalid first completion has four"},
        {"from":"human","value":"valid second prompt words"},
        {"from":"gpt","value":"valid second completion words"}
    ]}));
    rows.push(json!({"conversations":[
        {"from":"human","value":"final prompt has exactly six words"},
        {"from":"gpt","value":"final completion has five words"}
    ]}));
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));
    let tokenizer = BatchOnlyTokenizer::expecting(&[4096, 4]);
    let dataset = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        Value::Array(rows),
        &config,
        &tokenizer,
    )
    .await
    .unwrap();

    assert_eq!(dataset.conversations().len(), 2_048);
    assert_eq!(dataset.conversations()[0].turns[0].input_tokens, Some(4));
    assert_eq!(dataset.conversations()[0].turns[0].max_tokens, Some(4));
    assert_eq!(
        dataset.conversations()[2_047].turns[0].input_tokens,
        Some(6)
    );
    assert_eq!(dataset.conversations()[2_047].turns[0].max_tokens, Some(5));
}

/// Fold a built dataset's authored content into a blake3 content digest.
///
/// Covers session identity and, per turn, the authored token counts plus every
/// interned content node's role, token count and bytes. Two builds whose digest
/// matches carry the same ids and the same text.
fn dataset_content_digest(dataset: &crate::dataset::Dataset) -> String {
    let store: &dyn SegmentStore = dataset.segments().as_ref();
    let mut hasher = blake3::Hasher::new();
    for conversation in dataset.conversations() {
        hasher.update(b"conversation\0");
        hasher.update(conversation.session_id.as_str().as_bytes());
        for turn in &conversation.turns {
            hasher.update(b"turn\0");
            hasher.update(&turn.input_tokens.unwrap_or(0).to_le_bytes());
            hasher.update(&turn.max_tokens.unwrap_or(0).to_le_bytes());
            for group in &turn.content {
                hasher.update(b"group\0");
                hasher.update(group.kind.as_str().as_bytes());
                for &handle in &group.handles {
                    let node = store.node(handle).expect("composed handle must resolve");
                    hasher.update(b"node\0");
                    hasher.update(node.role().unwrap_or("").as_bytes());
                    hasher.update(&(node.token_count().unwrap_or(0) as u64).to_le_bytes());
                    if let Some(view) = node.bytes {
                        hasher.update(store.bytes(view).expect("composed bytes must resolve"));
                    }
                }
            }
        }
    }
    hasher.finalize().to_hex().to_string()
}

/// Mixed text lengths, so a path that misaligns ids is caught rather than
/// hidden by every pair tokenizing to the same count.
fn sharegpt_gate_fixture() -> Value {
    json!([
        {"conversations":[
            {"from":"human","value":"short"},
            {"from":"gpt","value":"two words"}
        ]},
        {"conversations":[
            {"from":"human","value":"one two three four five six seven"},
            {"from":"gpt","value":"a"},
            {"from":"human","value":"eight nine"},
            {"from":"gpt","value":"ten eleven twelve thirteen fourteen"}
        ]},
        {"conversations":[
            {"from":"human","value":"one two three four"},
            {"from":"gpt","value":"five six seven eight"}
        ]}
    ])
}

#[tokio::test]
async fn sharegpt_consults_the_batch_encode_gate() {
    // The gate selects a cheaper path that must produce the same ids: the
    // serial build below must take the per-text loop and never touch the batch
    // entry point, the batch build must take the batch entry point, and both
    // must yield byte-identical content.
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));

    let serial_tokenizer = Arc::new(GateCountingTokenizer::new(false));
    let serial = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        sharegpt_gate_fixture(),
        &config,
        &*serial_tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(
        serial_tokenizer.batch_calls(),
        0,
        "a serial-only backend must never reach encode_batch"
    );
    // Four prompt/completion pairs across the fixture, two texts each.
    assert_eq!(serial_tokenizer.scalar_calls(), 8);

    let batch_tokenizer = Arc::new(GateCountingTokenizer::new(true));
    let batched = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        sharegpt_gate_fixture(),
        &config,
        &*batch_tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(
        batch_tokenizer.batch_calls(),
        1,
        "a batch backend must take the batch entry point once for this fixture"
    );
    assert_eq!(
        batch_tokenizer.scalar_calls(),
        0,
        "the all-success batch path must not fall back to per-text encodes"
    );

    assert_eq!(batched.conversations(), serial.conversations());
    let serial_digest = dataset_content_digest(&serial);
    let batched_digest = dataset_content_digest(&batched);
    assert_eq!(
        batched_digest, serial_digest,
        "serial and batch encode paths must produce identical dataset content"
    );
    assert_eq!(
        serial_digest, "2cbb809748fdf973f1b6e886efbe326e8438364c54bc511cb21176d6ae43f4c4",
        "pin the composed content digest so unrelated drift is visible"
    );
}

#[tokio::test]
async fn sharegpt_takes_the_batch_path_when_the_total_repays_it() {
    // A cold backend reports no short-batch preference, but it does prefer the
    // batch once the whole corpus total repays its setup. The composer states
    // that total before it encodes, so it must honour the total-aware answer:
    // gating on `prefers_batch_encode()` alone silently takes the serial loop
    // and roughly doubles the wall time on a large corpus.
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));

    let tokenizer = Arc::new(GateCountingTokenizer::new_total_aware());
    let dataset = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        sharegpt_gate_fixture(),
        &config,
        &*tokenizer,
    )
    .await
    .unwrap();

    assert_eq!(
        tokenizer.batch_calls(),
        1,
        "a backend that prefers the batch for this total must take encode_batch"
    );
    assert_eq!(
        tokenizer.scalar_calls(),
        0,
        "the total-aware batch path must not fall back to per-text encodes"
    );

    // The gate only selects a cheaper path: the ids must be identical to the
    // serial loop's.
    let serial_tokenizer = Arc::new(GateCountingTokenizer::new(false));
    let serial = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        sharegpt_gate_fixture(),
        &config,
        &*serial_tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(
        dataset_content_digest(&dataset),
        dataset_content_digest(&serial),
        "the total-aware batch path must produce identical dataset content"
    );
}

/// A ShareGPT corpus whose combined prompt+completion bytes clear
/// `BATCH_SPAWN_AMORTIZE_BYTES` (512 KiB, the core crate's `tokenizers::
/// tiktoken` module), so a real cold `TiktokenTokenizer` takes the total-aware
/// batch path.
///
/// 140 rows of 2 x ~2.3 KB keeps every half well inside `TokenBudget`'s
/// 1024-prompt / 2048-total token caps while the corpus total stays above the
/// spawn threshold.
fn sharegpt_above_spawn_threshold_fixture() -> Value {
    let half = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu "
        .repeat(14);
    let rows: Vec<Value> = (0..140)
        .map(|_| {
            json!({"conversations":[
                {"from":"human","value": half},
                {"from":"gpt","value": half}
            ]})
        })
        .collect();
    let total_bytes = rows.len() * (half.len() + half.len());
    assert!(
        total_bytes > 512 * 1024,
        "fixture must clear the 512 KiB spawn threshold, got {total_bytes} bytes"
    );
    Value::Array(rows)
}

#[tokio::test]
async fn sharegpt_total_aware_gate_matches_a_real_tiktoken_serial_loop() {
    // The mock gate tokenizers prove the composer consults the gate; this
    // drives the production `TiktokenTokenizer` so the identity claim rests on
    // real ids. The corpus clears the 512 KiB spawn threshold, so the
    // total-aware decision takes `encode_batch` — whose trait default is
    // `texts.par_iter().map(encode)`. The reference pins the same real backend
    // to the serial per-text loop, so identical content shows the two paths
    // agree on real tokenization.
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));

    let batched_tokenizer = RealTokenGateTokenizer::real();
    let batched = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        sharegpt_above_spawn_threshold_fixture(),
        &config,
        &batched_tokenizer,
    )
    .await
    .unwrap();
    assert!(
        batched_tokenizer.batch_calls() > 0,
        "a real backend above the spawn threshold must take encode_batch"
    );
    assert_eq!(
        batched_tokenizer.scalar_calls(),
        0,
        "the all-success batch path must not fall back to per-text encodes"
    );

    let serial_tokenizer = RealTokenGateTokenizer::serial();
    let serial = build_with_config(
        Arc::new(ShareGptDatasetLoader),
        Arc::new(ShareGptComposer),
        sharegpt_above_spawn_threshold_fixture(),
        &config,
        &serial_tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(
        serial_tokenizer.batch_calls(),
        0,
        "the pinned serial reference must never reach encode_batch"
    );

    assert_eq!(
        dataset_content_digest(&batched),
        dataset_content_digest(&serial),
        "the total-aware batch path must produce identical ids to the serial loop on a real backend"
    );
}

#[tokio::test]
async fn sharegpt_reencodes_per_text_when_batch_cardinality_mismatches() {
    // `encode_texts_in_order` re-encodes individually when a batch returns the
    // wrong number of vectors. A failing scalar encode must still surface as a
    // tokenizer error before any text is interned.
    let load = LoadConfig::new(DatasetSource::Inline(json!([{"conversations":[
        {"from":"human","value":"one two three four"},
        {"from":"gpt","value":"five six seven eight"}
    ]}])));
    let rows = ShareGptDatasetLoader.load(&load).await.unwrap();
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");

    let error = ShareGptComposer
        .compose(
            rows,
            &config,
            &ShortBatchTokenizer,
            &mut segments,
            &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
            &mut session_ids,
        )
        .unwrap_err();

    assert!(matches!(error, DatasetError::Tokenizer(_)));
    assert!(error.to_string().contains("scalar encoding is forbidden"));
    assert_eq!(segments.freeze().unwrap().len(), 0);
}

/// Records the texts of every batch the composer asks the tokenizer to encode.
struct RecordingBatchTokenizer {
    batches: Mutex<Vec<Vec<String>>>,
}

impl RecordingBatchTokenizer {
    fn new() -> Self {
        Self {
            batches: Mutex::new(Vec::new()),
        }
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.batches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

impl TextTokenizer for RecordingBatchTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(word_tokens(text))
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        self.batches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(texts.iter().map(|text| (*text).to_owned()).collect());
        Ok(texts.iter().map(|text| word_tokens(text)).collect())
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "recording-batch"
    }
}

/// Streaming the encode must not regroup it: the same texts, in the same order,
/// in the same 4096-text batches as the whole-corpus flattening.
///
/// The corpus spans two batches (4,400 texts) with a pair-less row in the
/// middle, so a cursor that reorders rows, skips a row's completions, or closes
/// a batch at a different boundary changes the recorded grouping. It also
/// covers the final partial batch, whose texts must still be encoded together.
#[test]
fn sharegpt_batches_match_the_whole_corpus_flattening() {
    const ROWS: usize = 1_100;
    let raw_row = |index: usize, value: Value| crate::dataset::loader::RawRow {
        value,
        wire: None,
        session_id: None,
        group_key: None,
        typed: None,
        source_scope: None,
        origin: crate::dataset::loader::RowOrigin::Inline { index },
    };

    let mut rows = Vec::new();
    let mut expected = Vec::new();
    for index in 0..ROWS {
        if index == ROWS / 2 {
            // A row with no adjacent human/gpt pair contributes no texts.
            rows.push(raw_row(
                index,
                json!({"conversations":[{"from":"human","value":"dangling"}]}),
            ));
        }
        let mut messages = Vec::new();
        for pair in 0..2 {
            let prompt = format!("p{index} q{pair} r s");
            let completion = format!("c{index} d{pair} e f");
            messages.push(json!({"from":"human","value":prompt}));
            messages.push(json!({"from":"gpt","value":completion}));
            expected.push(prompt);
            expected.push(completion);
        }
        rows.push(raw_row(index, json!({"conversations":messages})));
    }

    let tokenizer = RecordingBatchTokenizer::new();
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = ShareGptComposer
        .compose(
            rows,
            &config,
            &tokenizer,
            &mut segments,
            &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
            &mut session_ids,
        )
        .unwrap();

    let expected_batches = expected
        .chunks(SHAREGPT_TOKENIZER_BATCH_SIZE)
        .map(<[String]>::to_vec)
        .collect::<Vec<_>>();
    assert_eq!(expected.len(), 2 * 2 * ROWS);
    assert_eq!(expected_batches.len(), 2);
    assert_eq!(tokenizer.batches(), expected_batches);
    assert_eq!(conversations.len(), ROWS);
}

struct WindowedHfFetcher {
    pages: Mutex<Vec<(usize, usize)>>,
}

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for WindowedHfFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        if url.contains("/info?") {
            return Ok(Bytes::from(
                json!({"dataset_info": {"default": {"splits": {"train": {}}}}}).to_string(),
            ));
        }
        assert!(
            url.contains("/rows?") && url.contains("config=default") && url.contains("split=train")
        );
        let parameter = |key: &str| -> usize {
            url.split('?')
                .nth(1)
                .unwrap()
                .split('&')
                .find_map(|pair| {
                    let (name, value) = pair.split_once('=')?;
                    (name == key).then(|| value.parse().unwrap())
                })
                .unwrap()
        };
        let offset = parameter("offset");
        let length = parameter("length");
        self.pages.lock().unwrap().push((offset, length));
        let rows: Vec<_> = (offset..(offset + length).min(7))
            .map(|index| json!({"row": {"prompt": format!("prompt {index}")}}))
            .collect();
        Ok(Bytes::from(
            json!({"num_rows_total": 7, "rows": rows}).to_string(),
        ))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

#[tokio::test]
async fn hf_windowed_registry_preserves_content_caps_and_resets_the_real_loader() {
    for cap in [None, Some(5), Some(9)] {
        let fetcher = Arc::new(WindowedHfFetcher {
            pages: Mutex::new(Vec::new()),
        });
        let mut load = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/ds".into(),
            config: String::new(),
            split: String::new(),
            max_rows: cap,
            revision: None,
        });
        load.fetcher = fetcher.clone();
        load.window_size = Some(3);
        load.max_rows = cap;
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        compose.format_options = hf_auto_options(json!({"min_sequence_tokens": 0}));
        let registry = registry_with_public_formats();
        let count = cap.unwrap_or(7).min(7);
        let expected: Vec<_> = (0..count)
            .map(|index| vec![format!("prompt {index}").into_bytes()])
            .collect();
        // Both a mid-walk cap and terminal exhaustion must be reset by a new build.
        for _ in 0..2 {
            let dataset = registry
                .build_dataset(Some("hf"), &load, &compose, &ScalarWordTokenizer)
                .await
                .unwrap();
            assert_eq!(interned_texts(&dataset), expected);
        }
        let one_walk: &[(usize, usize)] = if cap == Some(5) {
            &[(0, 3), (3, 3)]
        } else {
            &[(0, 3), (3, 3), (6, 1)]
        };
        let expected_pages: Vec<_> = one_walk
            .iter()
            .copied()
            .chain(one_walk.iter().copied())
            .collect();
        assert_eq!(*fetcher.pages.lock().unwrap(), expected_pages);
    }
}

fn hf_auto_options(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

/// Exercises the real HF loader, pager, composer and dataset freeze. The
/// fetcher only replaces network I/O; it never supplies a mock loader cursor.
struct HfAutoRowsFetcher {
    rows: Vec<Value>,
    urls: Mutex<Vec<String>>,
    fail_viewer: bool,
    reports_total: bool,
    /// How many rows live in the first artifact shard. `None` keeps every row
    /// there and leaves the second shard empty, which is the exact-fit shape.
    shard_boundary: Option<usize>,
    /// The artifact shard (0 or 1) whose download fails.
    failing_shard: Option<usize>,
    /// A shard and the task-level failure its blocking read returns.
    task_failure: Option<(usize, &'static str)>,
}

impl HfAutoRowsFetcher {
    fn new(rows: Vec<Value>) -> Self {
        Self {
            rows,
            urls: Mutex::new(Vec::new()),
            fail_viewer: false,
            reports_total: true,
            shard_boundary: None,
            failing_shard: None,
            task_failure: None,
        }
    }

    /// Split the artifact rows across the two declared shards at `boundary`.
    fn with_shard_boundary(mut self, boundary: usize) -> Self {
        self.shard_boundary = Some(boundary);
        self
    }

    fn shard_boundary(&self) -> usize {
        self.shard_boundary
            .unwrap_or(self.rows.len())
            .min(self.rows.len())
    }

    fn offsets(&self) -> Vec<usize> {
        self.urls
            .lock()
            .unwrap()
            .iter()
            .filter(|url| url.contains("/rows?"))
            .map(|url| hf_query_usize(url, "offset"))
            .collect()
    }
}

fn hf_query_usize(url: &str, name: &str) -> usize {
    url.split('?')
        .nth(1)
        .unwrap()
        .split('&')
        .find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == name).then(|| value.parse().unwrap())
        })
        .unwrap()
}

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for HfAutoRowsFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        self.urls.lock().unwrap().push(url.to_owned());
        if url.contains("/rows?") {
            if self.fail_viewer {
                return Err(DatasetError::Validation(
                    "fixture Viewer unavailable".into(),
                ));
            }
            let offset = hf_query_usize(url, "offset");
            let length = hf_query_usize(url, "length");
            let rows: Vec<Value> = self
                .rows
                .iter()
                .skip(offset)
                .take(length)
                .map(|row| json!({"row": row}))
                .collect();
            let mut page = json!({"rows": rows});
            if self.reports_total {
                page["num_rows_total"] = json!(self.rows.len());
            }
            return Ok(Bytes::from(page.to_string()));
        }
        if url.contains("/info?") {
            return Ok(Bytes::from(
                json!({"dataset_info": {"default": {"splits": {"train": {}}}}}).to_string(),
            ));
        }
        if url.contains("/api/datasets/") {
            return Ok(Bytes::from(
                json!({
                    "sha": "0123456789abcdef0123456789abcdef01234567",
                    "siblings": [
                        {"rfilename": "data/train-00000.jsonl"},
                        {"rfilename": "data/train-00001.jsonl"}
                    ]
                })
                .to_string(),
            ));
        }
        for (index, shard) in ["/data/train-00000.jsonl", "/data/train-00001.jsonl"]
            .into_iter()
            .enumerate()
        {
            if url.ends_with(shard) {
                if self.failing_shard == Some(index) {
                    return Err(DatasetError::Validation("fixture shard unavailable".into()));
                }
                if let Some((failed_index, reason)) = self.task_failure
                    && failed_index == index
                {
                    return Err(DatasetError::TaskFailed {
                        task: format!("fixture shard {index}"),
                        reason,
                    });
                }
            }
        }
        if url.ends_with("/data/train-00000.jsonl") {
            let boundary = self.shard_boundary();
            return Ok(Bytes::from(
                self.rows[..boundary]
                    .iter()
                    .map(|row| format!("{row}\n"))
                    .collect::<String>(),
            ));
        }
        // The second shard is empty unless the caller split the rows across
        // shards. A read whose cap equals the first shard's row count consumes
        // that shard, and the one probe row the cap+1 read still has in budget
        // is what asks the next shard whether the source holds anything more.
        if url.ends_with("/data/train-00001.jsonl") {
            let boundary = self.shard_boundary();
            return Ok(Bytes::from(
                self.rows[boundary..]
                    .iter()
                    .map(|row| format!("{row}\n"))
                    .collect::<String>(),
            ));
        }
        Err(DatasetError::Validation(format!(
            "unexpected fixture URL {url}"
        )))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

fn hf_auto_load(fetcher: Arc<HfAutoRowsFetcher>, cap: usize) -> LoadConfig {
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/auto-fixture".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: Some(cap),
        revision: None,
    });
    load.max_rows = Some(cap);
    load.fetcher = fetcher;
    load
}

fn hf_auto_compose() -> ComposeConfig {
    let mut config = ComposeConfig::new("a", RngRoot::new(Some(7)));
    config.models = vec!["a".into(), "b".into(), "c".into()];
    config.format_options = hf_auto_options(json!({"min_sequence_tokens": 0}));
    config
}

fn hf_prompts(count: usize) -> Vec<Value> {
    (0..count)
        .map(|index| json!({"prompt": format!("prompt {index}")}))
        .collect()
}

#[tokio::test]
async fn hf_auto_explicit_windows_preserve_layout_and_finalizer_state() {
    let rows = vec![
        json!({"prompt": "prompt 0"}),
        json!({"question": "do not switch prompt columns"}),
        json!({"prompt": "prompt 2"}),
    ];
    let fetcher = Arc::new(HfAutoRowsFetcher::new(rows.clone()));
    let mut load = hf_auto_load(fetcher, rows.len());
    load.window_size = Some(1);
    let config = hf_auto_compose();
    let actual = registry_with_public_formats()
        .build_dataset(Some("hf"), &load, &config, &ScalarWordTokenizer)
        .await
        .unwrap();
    let expected = build_with_config(
        Arc::new(HfAutoDatasetLoader::default()),
        Arc::new(HfAutoComposer),
        json!(rows),
        &config,
        &ScalarWordTokenizer,
    )
    .await
    .unwrap();

    assert_eq!(interned_texts(&actual), interned_texts(&expected));
    assert_eq!(actual.conversations().len(), 2);
    assert_eq!(actual.conversations().len(), expected.conversations().len());
    for (actual, expected) in actual.conversations().iter().zip(expected.conversations()) {
        assert_eq!(actual.session_id, expected.session_id);
        assert_eq!(actual.turns[0].model, expected.turns[0].model);
        assert_eq!(actual.turns[0].max_tokens, expected.turns[0].max_tokens);
    }
}

#[tokio::test]
async fn hf_auto_real_loader_caps_beyond_source_without_duplicate_content_and_resets() {
    for count in [30, 200, 250] {
        for reports_total in [true, false] {
            for unresolved in [false, true] {
                let mut fetcher = HfAutoRowsFetcher::new(hf_prompts(count));
                fetcher.reports_total = reports_total;
                let fetcher = Arc::new(fetcher);
                let mut load = hf_auto_load(fetcher.clone(), 1_000);
                if unresolved
                    && let DatasetSource::HuggingFace { config, split, .. } = &mut load.source
                {
                    config.clear();
                    split.clear();
                }
                let registry = registry_with_public_formats();
                let config = hf_auto_compose();
                let expected: Vec<Vec<Vec<u8>>> = (0..count)
                    .map(|index| vec![format!("prompt {index}").into_bytes()])
                    .collect();
                // Same registry/loader twice: the first walk is exhausted.
                for _ in 0..2 {
                    let dataset = registry
                        .build_dataset(Some("hf"), &load, &config, &ScalarWordTokenizer)
                        .await
                        .unwrap();
                    assert_eq!(interned_texts(&dataset), expected);
                    assert_eq!(dataset.segments().len(), count);
                }
                // Unknown totals add one offset-0 length-1 probe per build.
                assert_eq!(
                    fetcher
                        .offsets()
                        .iter()
                        .filter(|&&offset| offset == 0)
                        .count(),
                    if reports_total { 2 } else { 4 },
                );
                assert!(
                    fetcher
                        .urls
                        .lock()
                        .unwrap()
                        .iter()
                        .filter(|url| url.contains("/rows?"))
                        .all(|url| url.contains("config=default") && url.contains("split=train"))
                );
            }
        }
    }
}

#[tokio::test]
async fn hf_auto_real_loader_keeps_layout_and_skips_wholly_filtered_pages() {
    let mut rows = hf_prompts(305);
    // A recognizable but different layout must not replace the corpus layout.
    rows[100] = json!({"question": "do not switch prompt columns"});
    for row in &mut rows[101..200] {
        *row = json!({"prompt": "short"});
    }
    // No recognizable prompt at the start of the following page either.
    rows[200] = json!({"metadata": "missing prompt"});
    let fetcher = Arc::new(HfAutoRowsFetcher::new(rows.clone()));
    let load = hf_auto_load(fetcher.clone(), 130);
    let mut config = hf_auto_compose();
    config
        .format_options
        .insert("min_sequence_tokens".into(), json!(2));
    let registry = registry_with_public_formats();
    let dataset = registry
        .build_dataset(Some("hf"), &load, &config, &ScalarWordTokenizer)
        .await
        .unwrap();
    let expected: Vec<Vec<Vec<u8>>> = (0..100)
        .chain(201..231)
        .map(|index| vec![format!("prompt {index}").into_bytes()])
        .collect();
    assert_eq!(interned_texts(&dataset), expected);
    assert_eq!(fetcher.offsets(), vec![0, 100, 200]);
    // No discarded survivors from the overshoot page may reach the store.
    assert_eq!(dataset.segments().len(), 130);
    // A new build stopped mid-cursor must also restart from row zero.
    let again = registry
        .build_dataset(Some("hf"), &load, &config, &ScalarWordTokenizer)
        .await
        .unwrap();
    assert_eq!(interned_texts(&again), expected);

    let full = build_with_config(
        Arc::new(HfAutoDatasetLoader::default()),
        Arc::new(HfAutoComposer),
        json!(&rows[..231]),
        &config,
        &ScalarWordTokenizer,
    )
    .await
    .unwrap();
    assert_eq!(dataset.programs().len(), full.programs().len());
    for (actual, expected) in dataset.conversations().iter().zip(full.conversations()) {
        assert_eq!(actual.session_id, expected.session_id);
        assert_eq!(actual.turns[0].model, expected.turns[0].model);
        assert_eq!(actual.turns[0].max_tokens, expected.turns[0].max_tokens);
    }
}

#[tokio::test]
async fn hf_auto_real_loader_applies_contexts_in_corpus_order_and_keeps_random_selection() {
    let rows = hf_prompts(240);
    let load = hf_auto_load(Arc::new(HfAutoRowsFetcher::new(rows.clone())), 205);
    let mut config = hf_auto_compose();
    config.model_selector = Arc::new(crate::dataset::loaders::compose::RandomModelSelectorFactory);
    config.user_context_prompts = (0..205).map(|index| format!("context {index}")).collect();
    config.shared_system_prompt = Some("shared system".into());
    let registry = registry_with_public_formats();
    let dataset = registry
        .build_dataset(Some("hf"), &load, &config, &ScalarWordTokenizer)
        .await
        .unwrap();
    let full = build_with_config(
        Arc::new(HfAutoDatasetLoader::default()),
        Arc::new(HfAutoComposer),
        json!(&rows[..205]),
        &config,
        &ScalarWordTokenizer,
    )
    .await
    .unwrap();
    assert_eq!(interned_texts(&dataset), interned_texts(&full));
    for (index, (actual, expected)) in dataset
        .conversations()
        .iter()
        .zip(full.conversations())
        .enumerate()
    {
        assert_eq!(actual.turns[0].model, expected.turns[0].model);
        assert_eq!(actual.session_id, expected.session_id);
        let context = dataset
            .segments()
            .node(actual.user_context.unwrap())
            .unwrap();
        assert_eq!(
            dataset.segments().bytes(context.bytes.unwrap()).unwrap(),
            format!("context {index}").as_bytes()
        );
        let system = dataset.segments().node(actual.system.unwrap()).unwrap();
        assert_eq!(
            dataset.segments().bytes(system.bytes.unwrap()).unwrap(),
            b"shared system"
        );
    }
}

#[tokio::test]
async fn hf_auto_real_loader_reports_empty_only_at_corpus_exhaustion() {
    let rows = vec![json!({"prompt": ""}); 205];
    let fetcher = Arc::new(HfAutoRowsFetcher::new(rows));
    let load = hf_auto_load(fetcher.clone(), 3);
    let error = registry_with_public_formats()
        .build_dataset(Some("hf"), &load, &hf_auto_compose(), &ScalarWordTokenizer)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("no valid samples"));
    // The cap (3) sizes the first request; the walk then pages the split at the
    // window size, because a conversation-bounded consumer must be able to
    // refill rows its composer drops.
    assert_eq!(fetcher.offsets(), vec![0, 3, 103, 203]);
}

#[tokio::test]
async fn hf_auto_real_loader_keeps_artifact_pinned_local_and_fallback_reads_bounded() {
    use aiperf_core::env::hf_route::HfRoute;

    for (route, revision, fail_viewer) in [
        (HfRoute::Auto, None, false),
        (HfRoute::Viewer, Some("pin"), false),
        (HfRoute::Artifact, Some("pin"), false),
        (HfRoute::Viewer, None, true),
    ] {
        let mut fetcher = HfAutoRowsFetcher::new(hf_prompts(4));
        fetcher.fail_viewer = fail_viewer;
        let fetcher = Arc::new(fetcher);
        let mut load = hf_auto_load(fetcher.clone(), 2);
        // Both bounds survive dispatch, including the tighter source cap.
        load.max_rows = Some(3);
        load.hf_route = route;
        if let DatasetSource::HuggingFace { revision: pin, .. } = &mut load.source {
            *pin = revision.map(str::to_owned);
        }
        let registry = registry_with_public_formats();
        let loader = &registry.get("hf").unwrap().loader;
        assert_eq!(loader.supports_windowed_load(&load), fail_viewer);
        let dataset = registry
            .build_dataset(Some("hf"), &load, &hf_auto_compose(), &ScalarWordTokenizer)
            .await
            .unwrap();
        assert_eq!(
            interned_texts(&dataset),
            vec![vec![b"prompt 0".to_vec()], vec![b"prompt 1".to_vec()]]
        );
        let urls = fetcher.urls.lock().unwrap().clone();
        assert_eq!(
            urls.iter().filter(|url| url.contains("/resolve/")).count(),
            1
        );
        assert!(urls.iter().all(|url| !url.ends_with("train-00001.jsonl")));
        assert_eq!(fetcher.offsets().is_empty(), !fail_viewer);
        if fail_viewer {
            let calls = urls.len();
            for _ in 0..2 {
                assert!(loader.load_window(&load, 100).await.unwrap().is_empty());
            }
            assert_eq!(fetcher.urls.lock().unwrap().len(), calls);
        }
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.jsonl");
    std::fs::write(
        &path,
        "{\"prompt\":\"local 0\"}\n{\"prompt\":\"local 1\"}\nnot json\n",
    )
    .unwrap();
    let mut load = LoadConfig::new(DatasetSource::Path(path));
    load.max_rows = Some(2);
    assert!(!HfAutoDatasetLoader::default().supports_windowed_load(&load));
    let dataset = registry_with_public_formats()
        .build_dataset(Some("hf"), &load, &hf_auto_compose(), &ScalarWordTokenizer)
        .await
        .unwrap();
    assert_eq!(
        interned_texts(&dataset),
        vec![vec![b"local 0".to_vec()], vec![b"local 1".to_vec()]]
    );
}

/// The Viewer-unavailable fallback returns one row-bounded batch and exhausts
/// the cursor, so a conversation-capped streaming build cannot refill the rows
/// its composer drops. The bound it applied, and the rows it actually returned,
/// must be disclosed or the short corpus is silent.
#[test]
fn hf_auto_viewer_fallback_discloses_the_row_bound_it_applied() {
    // The warning callsite must not be cached `never` by a sibling test thread,
    // so this runs in its own child process.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(hf_auto_viewer_fallback_discloses_the_row_bound_it_applied)
        ),
        &[],
    ) {
        return;
    }
    let mut fetcher = HfAutoRowsFetcher::new(hf_prompts(4));
    fetcher.fail_viewer = true;
    let mut load = hf_auto_load(Arc::new(fetcher), 2);
    // A conversation cap wider than the source cap: the fallback takes the
    // tighter of the two as its row bound and must report that one.
    load.max_rows = Some(3);
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(registry_with_public_formats().build_dataset(
            Some("hf"),
            &load,
            &hf_auto_compose(),
            &ScalarWordTokenizer,
        ))
    });
    assert!(result.is_ok(), "the fallback must still compose");
    assert!(
        logs.contains("returned 2 rows under its 2-row bound in one batch"),
        "the fallback's bound and row count must be disclosed: {logs:?}"
    );
    assert!(
        logs.contains("The bound is a row bound, not a conversation bound"),
        "the fallback's conversation-cap shortfall is undisclosed: {logs:?}"
    );
}

/// Four single-turn rows, one of which the token budget drops.
///
/// `min_sequence_tokens = 2` keeps `prompt 0` (two scalar-word tokens) and
/// drops `short` (one), so the composer produces three of the four rows it is
/// handed and the shortfall diagnostic has something to report.
fn hf_shortfall_rows() -> Vec<Value> {
    let mut rows = hf_prompts(4);
    rows[2] = json!({"prompt": "short"});
    rows
}

/// Six single-turn rows, one of which the token budget drops.
///
/// Deliberately larger than the cap its caller applies. A source that fits the
/// cap exactly is exhausted, not truncated, so a test that claims the cap is
/// the remedy must hand the loader more rows than the cap allows.
fn hf_truncated_fallback_rows() -> Vec<Value> {
    let mut rows = hf_prompts(6);
    rows[2] = json!({"prompt": "short"});
    rows
}

/// The `LoadConfig`/`ComposeConfig` pair `build_public_dataset` wires for a
/// capped streaming public load.
///
/// The requested bound stays visible, the static truncation flag is false (the
/// Viewer walk drains past the cap), and one runtime cell is shared so a
/// Viewer artifact fallback can correct the cause.
fn hf_auto_streaming_shortfall_load(
    fetcher: Arc<HfAutoRowsFetcher>,
    cap: usize,
) -> (LoadConfig, ComposeConfig) {
    let mut load = hf_auto_load(fetcher, cap);
    let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
    load.row_cap_bounded_source_cell = Some(cell.clone());
    let mut config = hf_auto_compose();
    config
        .format_options
        .insert("min_sequence_tokens".into(), json!(2));
    config.dataset_format = Some("hf".into());
    config.public_row_bound = Some(cap);
    config.row_cap_bounded_source = false;
    config.row_cap_bounded_source_cell = Some(cell);
    (load, config)
}

/// The successful Viewer walk drains past the row cap, so a shortfall there is
/// source exhaustion and the diagnostic must keep saying so.
#[test]
fn hf_auto_viewer_walk_shortfall_names_source_exhaustion() {
    // The warning callsite must not be cached `never` by a sibling test thread,
    // so this runs in its own child process.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(hf_auto_viewer_walk_shortfall_names_source_exhaustion)
        ),
        &[],
    ) {
        return;
    }
    let fetcher = Arc::new(HfAutoRowsFetcher::new(hf_shortfall_rows()));
    let (load, config) = hf_auto_streaming_shortfall_load(fetcher, 4);
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(registry_with_public_formats().build_dataset(
            Some("hf"),
            &load,
            &config,
            &ScalarWordTokenizer,
        ))
    });
    let dataset = result.expect("the Viewer walk must compose");
    assert_eq!(dataset.conversations().len(), 3, "one row is dropped");
    assert!(
        logs.contains("the composer was handed the whole source"),
        "the Viewer walk drained the split, so the shortfall is source exhaustion: {logs:?}"
    );
    assert!(
        !logs.contains("Raise --num-conversations"),
        "the Viewer walk never truncated, so the cap is not the remedy: {logs:?}"
    );
}

/// The Viewer-unavailable fallback returns one row-cap-bounded batch, so the
/// diagnostic must not claim the composer saw the whole source.
///
/// The fallback already warns about the bound it applied
/// (`warn_viewer_fallback_row_cap`); this pins that the shortfall diagnostic
/// agrees with it instead of contradicting it.
///
/// The source holds more rows than the cap, so the fallback really does cut
/// rows away. A source that fits the cap exactly would be exhausted instead,
/// and the "cap is the remedy" assertion would be false.
#[test]
fn hf_auto_viewer_fallback_shortfall_does_not_claim_exhaustion() {
    // The warning callsite must not be cached `never` by a sibling test thread,
    // so this runs in its own child process.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(hf_auto_viewer_fallback_shortfall_does_not_claim_exhaustion)
        ),
        &[],
    ) {
        return;
    }
    let mut fetcher = HfAutoRowsFetcher::new(hf_truncated_fallback_rows());
    fetcher.fail_viewer = true;
    let (load, config) = hf_auto_streaming_shortfall_load(Arc::new(fetcher), 4);
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(registry_with_public_formats().build_dataset(
            Some("hf"),
            &load,
            &config,
            &ScalarWordTokenizer,
        ))
    });
    let dataset = result.expect("the fallback must still compose");
    assert_eq!(dataset.conversations().len(), 3, "one row is dropped");
    assert!(
        !logs.contains("the composer was handed the whole source"),
        "the fallback batch was row-capped, so this is not source exhaustion: {logs:?}"
    );
    assert!(
        logs.contains("Raise --num-conversations"),
        "the cap truncated the fallback batch, so the cap is the remedy: {logs:?}"
    );
    // The fallback warning and the shortfall diagnostic must agree. The probe
    // row proved the split holds more, so the warning must not call it
    // exhausted while the diagnostic calls it cap-truncated.
    assert!(
        !logs.contains("exhausted it"),
        "the probe row proved rows remain, so the fallback warning must not claim \
         exhaustion: {logs:?}"
    );
    assert!(
        logs.contains("stopped before the end of the split"),
        "the fallback warning must name the bound as the reason the batch stopped: {logs:?}"
    );
}

/// The probe row may live in the next artifact shard, so the truncation proof
/// has to survive a shard boundary.
///
/// The read has one row more budget than the cap. An exact-fit first shard
/// consumes the cap, and that leftover row is the probe that asks the next
/// shard whether the source holds anything more. When it does, the cap
/// truncated the source and the diagnostic must say so — and the probe row must
/// not reach the composed corpus.
#[test]
fn hf_auto_viewer_fallback_probe_row_in_the_next_shard_proves_truncation() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hf_auto_viewer_fallback_probe_row_in_the_next_shard_proves_truncation"
        ),
        &[],
    ) {
        return;
    }
    // Six rows split 4 + 2 across the two declared shards. The cap-4 read has
    // five rows of budget, so shard one consumes four and the fifth is the probe
    // that finds row five in shard two. The cap-6 read drains both shards and
    // must not claim truncation.
    let composed: [Vec<Vec<u8>>; 5] = [
        vec![b"prompt 0".to_vec()],
        vec![b"prompt 1".to_vec()],
        vec![b"prompt 3".to_vec()],
        vec![b"prompt 4".to_vec()],
        vec![b"prompt 5".to_vec()],
    ];
    for (cap, truncated) in [(3usize, true), (4, true), (6, false)] {
        let mut fetcher =
            HfAutoRowsFetcher::new(hf_truncated_fallback_rows()).with_shard_boundary(4);
        fetcher.fail_viewer = true;
        let fetcher = Arc::new(fetcher);
        let (load, config) = hf_auto_streaming_shortfall_load(Arc::clone(&fetcher), cap);
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(registry_with_public_formats().build_dataset(
                Some("hf"),
                &load,
                &config,
                &ScalarWordTokenizer,
            ))
        });
        let dataset = result.expect("the fallback must still compose");
        let urls = fetcher.urls.lock().unwrap();
        let second_shard_fetches = urls
            .iter()
            .filter(|url| url.ends_with("/data/train-00001.jsonl"))
            .count();
        assert_eq!(
            second_shard_fetches,
            usize::from(cap >= 4),
            "cap {cap}: only a probe that reaches the shard boundary may download shard two: {urls:?}"
        );
        drop(urls);
        let expected = &composed[..cap - 1];
        assert_eq!(
            interned_texts(&dataset),
            expected.to_vec(),
            "cap {cap}: the composed corpus must be the first {cap} rows minus the \
             token-budget drop, and must never include the probe row from shard two"
        );
        if truncated {
            assert!(
                !logs.contains("the composer was handed the whole source"),
                "cap {cap}: shard two held a row, so the cap truncated: {logs:?}"
            );
            assert!(
                logs.contains("Raise --num-conversations"),
                "cap {cap}: the cap is the remedy: {logs:?}"
            );
        } else {
            assert!(
                logs.contains("the composer was handed the whole source"),
                "cap {cap}: the source fits the cap, so this is exhaustion: {logs:?}"
            );
            assert!(
                !logs.contains("Raise --num-conversations"),
                "cap {cap}: nothing was cut, so the cap is not the remedy: {logs:?}"
            );
            // The other half of the warning/diagnostic agreement: an exact fit
            // really did exhaust the split, so the warning must say so and must
            // not claim the bound stopped it short.
            assert!(
                logs.contains("exhausted it"),
                "cap {cap}: the source fits the cap, so the fallback warning must \
                 report exhaustion: {logs:?}"
            );
            assert!(
                !logs.contains("stopped before the end of the split"),
                "cap {cap}: nothing was cut, so the warning must not claim the bound \
                 stopped the batch short: {logs:?}"
            );
        }
    }
}

/// Drive one Viewer-unavailable artifact fallback through either public route:
/// the windowed cursor's first window, or the whole load.
async fn hf_viewer_fallback_rows(load: &LoadConfig, windowed: bool) -> Result<Vec<RawRow>> {
    if windowed {
        let cursor = Mutex::new(None);
        crate::dataset::huggingface::load_public_rows_windowed(&cursor, load, 100).await
    } else {
        crate::dataset::huggingface::load_public_rows(load).await
    }
}

/// The probe row past the cap is diagnostic only, so a shard read solely for
/// it must not cost the requested rows.
///
/// Six rows split 4 + 2 across the two declared shards with a cap of 4: the
/// first shard holds every requested row and the second holds only the probe
/// row. When the second shard fails to download, both fallback routes still
/// return the four requested rows and record the cap outcome as unknown —
/// neither truncated nor exhausted — with a warning naming the failure. The
/// control fails the first shard instead, which holds requested rows, and the
/// load must still fail.
#[test]
fn hf_viewer_fallback_probe_only_shard_failure_keeps_the_requested_rows() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hf_viewer_fallback_probe_only_shard_failure_keeps_the_requested_rows"
        ),
        &[("AIPERF_DATASET_HF_ROUTE", None)],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for windowed in [true, false] {
        let mut fetcher = HfAutoRowsFetcher::new(hf_prompts(6)).with_shard_boundary(4);
        fetcher.fail_viewer = true;
        fetcher.failing_shard = Some(1);
        let mut load = hf_auto_load(Arc::new(fetcher), 4);
        let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
        load.row_cap_bounded_source_cell = Some(cell.clone());
        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            runtime.block_on(hf_viewer_fallback_rows(&load, windowed))
        });
        let rows = result.unwrap_or_else(|error| {
            panic!(
                "windowed {windowed}: a probe-only shard failure must not fail the \
                 load: {error}"
            )
        });
        let prompts: Vec<Value> = rows.iter().map(|row| row.value["prompt"].clone()).collect();
        assert_eq!(
            prompts,
            vec![
                json!("prompt 0"),
                json!("prompt 1"),
                json!("prompt 2"),
                json!("prompt 3")
            ],
            "windowed {windowed}: the requested rows must be returned in order"
        );
        assert_eq!(
            cell.truncation_outcome(),
            Some(crate::dataset::loader::RowCapOutcome::Unknown),
            "windowed {windowed}: a failed probe proves neither truncation nor exhaustion"
        );
        assert!(
            logs.contains("reading one row past the bound failed"),
            "windowed {windowed}: the failed probe must be disclosed: {logs:?}"
        );
        assert!(
            logs.contains("fixture shard unavailable"),
            "windowed {windowed}: the disclosure must name the probe's failure: {logs:?}"
        );
        assert!(
            !logs.contains("and stopped before the end of the split")
                && !logs.contains("exhausted it"),
            "windowed {windowed}: an unknown outcome must claim neither truncation nor \
             exhaustion: {logs:?}"
        );
    }

    // Control: the failing shard holds requested rows, so the load fails.
    for windowed in [true, false] {
        let mut fetcher = HfAutoRowsFetcher::new(hf_prompts(6)).with_shard_boundary(4);
        fetcher.fail_viewer = true;
        fetcher.failing_shard = Some(0);
        let mut load = hf_auto_load(Arc::new(fetcher), 4);
        let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
        load.row_cap_bounded_source_cell = Some(cell.clone());
        let error = runtime
            .block_on(hf_viewer_fallback_rows(&load, windowed))
            .expect_err("a failure in a shard holding requested rows must fail the load");
        assert!(
            error.to_string().contains("fixture shard unavailable"),
            "windowed {windowed}: {error}"
        );
        assert_eq!(
            cell.truncation_outcome(),
            None,
            "windowed {windowed}: a failed load records no cap outcome"
        );
    }
}

/// Task cancellation and panic belong to the run, not to the diagnostic probe:
/// neither may be downgraded into a successful capped prefix.
#[test]
fn hf_viewer_fallback_probe_task_failure_is_not_tolerated() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hf_viewer_fallback_probe_task_failure_is_not_tolerated"
        ),
        &[("AIPERF_DATASET_HF_ROUTE", None)],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for windowed in [true, false] {
        for reason in ["task was cancelled", "task panicked"] {
            let mut fetcher = HfAutoRowsFetcher::new(hf_prompts(6)).with_shard_boundary(4);
            fetcher.fail_viewer = true;
            fetcher.task_failure = Some((1, reason));
            let mut load = hf_auto_load(Arc::new(fetcher), 4);
            let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
            load.row_cap_bounded_source_cell = Some(cell.clone());
            let error = runtime
                .block_on(hf_viewer_fallback_rows(&load, windowed))
                .expect_err("a task-level probe failure must propagate");
            assert!(
                error.to_string().contains(reason),
                "windowed {windowed}: the original task failure must survive: {error}"
            );
            assert_eq!(
                cell.truncation_outcome(),
                None,
                "windowed {windowed}: a failed load records no cap outcome"
            );
        }
    }
}

/// A failed probe reaches the composition as an unknown cause: the shortfall
/// diagnostic must neither recommend raising the cap nor claim the composer
/// saw the whole source.
#[test]
fn hf_auto_viewer_fallback_failed_probe_shortfall_names_neither_cause() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hf_auto_viewer_fallback_failed_probe_shortfall_names_neither_cause"
        ),
        &[("AIPERF_DATASET_HF_ROUTE", None)],
    ) {
        return;
    }
    let mut fetcher = HfAutoRowsFetcher::new(hf_truncated_fallback_rows()).with_shard_boundary(4);
    fetcher.fail_viewer = true;
    fetcher.failing_shard = Some(1);
    let (load, config) = hf_auto_streaming_shortfall_load(Arc::new(fetcher), 4);
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(registry_with_public_formats().build_dataset(
            Some("hf"),
            &load,
            &config,
            &ScalarWordTokenizer,
        ))
    });
    let dataset = result.expect("the fallback must still compose its requested rows");
    assert_eq!(dataset.conversations().len(), 3, "one row is dropped");
    assert!(
        logs.contains("whether the source holds further rows is unknown"),
        "the failed probe must reach the shortfall diagnostic as unknown: {logs:?}"
    );
    assert!(
        !logs.contains("Raise --num-conversations"),
        "an unproven truncation must not name the cap as the remedy: {logs:?}"
    );
    assert!(
        !logs.contains("the composer was handed the whole source"),
        "an unproven exhaustion must not be claimed: {logs:?}"
    );
}

/// The narrowest seam that lets the real builder be driven with the real `hf`
/// loader: `build_public_dataset` constructs its own `LoadConfig`, and with it
/// its own `HttpDatasetFetcher`, so neither the builder nor the registry
/// exposes a fetcher to substitute. This wrapper is registered under `hf`,
/// delegates every capability decision to the real [`HfAutoDatasetLoader`],
/// and replaces only the network I/O the real loader would otherwise perform —
/// the same substitution [`HfAutoRowsFetcher`] already makes in the sibling
/// tests. It records the runtime cell the builder put on the `LoadConfig`.
struct RecordingHfLoader {
    inner: HfAutoDatasetLoader,
    fetcher: Arc<HfAutoRowsFetcher>,
    witnessed: Arc<Mutex<Option<LoadConfig>>>,
    supports_windowed: bool,
}

impl RecordingHfLoader {
    fn new(fetcher: Arc<HfAutoRowsFetcher>, witnessed: Arc<Mutex<Option<LoadConfig>>>) -> Self {
        Self {
            inner: HfAutoDatasetLoader::default(),
            fetcher,
            witnessed,
            supports_windowed: true,
        }
    }

    fn non_windowed(
        fetcher: Arc<HfAutoRowsFetcher>,
        witnessed: Arc<Mutex<Option<LoadConfig>>>,
    ) -> Self {
        Self {
            supports_windowed: false,
            ..Self::new(fetcher, witnessed)
        }
    }

    /// The builder's own config with only the network fetcher replaced, so the
    /// cell it carries is the builder's, not a test-owned one.
    fn with_fixture_fetcher(&self, config: &LoadConfig) -> LoadConfig {
        let mut patched = config.clone();
        patched.fetcher = self.fetcher.clone();
        patched
    }

    fn record(&self, config: &LoadConfig) {
        *self.witnessed.lock().expect("load witness") = Some(config.clone());
    }
}

#[async_trait]
impl DatasetLoader for RecordingHfLoader {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn can_load(&self, probe: &crate::dataset::loader::DatasetProbe) -> bool {
        self.inner.can_load(probe)
    }

    fn declares_hf_media(&self) -> bool {
        self.inner.declares_hf_media()
    }

    fn supports_windowed_load(&self, config: &LoadConfig) -> bool {
        self.supports_windowed && self.inner.supports_windowed_load(config)
    }

    fn reset_window(&self) {
        self.inner.reset_window();
    }

    fn session_planned(&self) -> bool {
        self.inner.session_planned()
    }

    fn row_cap_bounds_source_read(&self) -> bool {
        self.inner.row_cap_bounds_source_read()
    }

    fn row_cap_applies_before_compose(&self) -> bool {
        self.inner.row_cap_applies_before_compose()
    }

    fn preferred_sampling_strategy(&self) -> &str {
        self.inner.preferred_sampling_strategy()
    }

    fn reads_parquet(&self) -> bool {
        self.inner.reads_parquet()
    }

    fn reads_parquet_directories(&self) -> bool {
        self.inner.reads_parquet_directories()
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        self.record(config);
        self.inner.load(&self.with_fixture_fetcher(config)).await
    }

    async fn load_window(&self, config: &LoadConfig, window_size: usize) -> Result<Vec<RawRow>> {
        self.record(config);
        self.inner
            .load_window(&self.with_fixture_fetcher(config), window_size)
            .await
    }
}

/// Records the runtime cell the builder put on the `ComposeConfig` while
/// delegating composition to the real [`HfAutoComposer`], so the diagnostic
/// under test is the production one.
struct RecordingHfComposer {
    witnessed: Arc<Mutex<Option<RowCapBoundedSourceCell>>>,
}

impl Composer for RecordingHfComposer {
    fn start_windowed<'a>(
        &self,
        config: &'a ComposeConfig,
    ) -> Result<Box<dyn WindowComposer + 'a>> {
        *self.witnessed.lock().expect("compose witness") =
            config.row_cap_bounded_source_cell.clone();
        HfAutoComposer.start_windowed(config)
    }

    fn compose(
        &self,
        rows: Vec<RawRow>,
        config: &ComposeConfig,
        tokenizer: &dyn TextTokenizer,
        segments: &mut LayeredSegmentBuilder,
        programs: &mut aiperf_core::segment_store::program::ProgramBuilder,
        session_ids: &mut SessionIdGenerator,
    ) -> Result<Vec<Conversation>> {
        *self.witnessed.lock().expect("compose witness") =
            config.row_cap_bounded_source_cell.clone();
        HfAutoComposer.compose(rows, config, tokenizer, segments, programs, session_ids)
    }
}

/// End to end through the real builder: `build_public_dataset` → real `hf`
/// loader → Viewer failure → artifact fallback.
///
/// The sibling fallback tests wire the `LoadConfig`/`ComposeConfig` pair by
/// hand, so they stay green if the builder stops sharing the runtime cell or
/// shares two different ones. This drives `build_public_dataset` itself and
/// asserts the load-side and compose-side cells are one allocation, then reads
/// the production diagnostic the sharing produces.
///
/// The split is four rows and the token budget drops one, so the composer
/// produces one fewer conversation than the cap. When the split is larger than
/// the cap the fallback truncated it and the diagnostic must say so; when the
/// source fits the cap exactly nothing was cut away, so raising the cap cannot
/// add a row and the shortfall is source exhaustion.
#[test]
fn public_builder_shares_one_row_cap_cell_with_the_real_hf_fallback() {
    // `build_public_dataset` reads the Hugging Face route from the process
    // environment, so run in a child process like the sibling probe tests.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::public_builder_shares_one_row_cap_cell_with_the_real_hf_fallback"
        ),
        &[("AIPERF_DATASET_HF_ROUTE", None)],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy":"round_robin", "items":[{"name":"mock-model"}]
    }))
    .unwrap();

    for (cap, expected, forbidden) in [
        (
            3usize,
            "Raise --num-conversations",
            "the composer was handed the whole source",
        ),
        (
            4usize,
            "the composer was handed the whole source",
            "Raise --num-conversations",
        ),
    ] {
        let mut fetcher = HfAutoRowsFetcher::new(hf_shortfall_rows());
        fetcher.fail_viewer = true;
        let fetcher = Arc::new(fetcher);
        let load_witness = Arc::new(Mutex::new(None));
        let compose_witness = Arc::new(Mutex::new(None));
        let mut registry = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        registry
            .register(crate::dataset::loaders::DatasetFormatRegistration::new(
                Arc::new(RecordingHfLoader::new(
                    Arc::clone(&fetcher),
                    Arc::clone(&load_witness),
                )),
                Arc::new(RecordingHfComposer {
                    witnessed: Arc::clone(&compose_witness),
                }),
            ))
            .expect("the recording hf format registers");

        // No catalog entry and no authored `max_conversations`: `entries` is
        // the only row bound, so it is the cap both sides are built from.
        let spec: PublicDatasetSpec = serde_json::from_value(json!({
            "name": "hf-viewer-fallback-fixture",
            "format": "hf",
            "entries": cap,
            "options": {"min_sequence_tokens": 2},
            "source": {
                "type": "hugging_face",
                "dataset": "owner/auto-fixture",
                "subset": "default",
                "split": "train"
            }
        }))
        .unwrap();

        let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            runtime.block_on(build_public_dataset(
                &registry,
                &spec,
                &models,
                RngRoot::new(Some(31)),
                &ScalarWordTokenizer,
                false,
                false,
                aiperf_core::endpoints::TokenContextPolicy::None,
                false,
                None,
                None,
                None,
                &crate::dataset::loader::AcquisitionPolicy::default(),
            ))
        });
        let dataset = result.expect("the artifact fallback must still compose");
        assert_eq!(
            dataset.conversations().len(),
            cap - 1,
            "cap {cap}: the fallback batch is bounded at {cap} rows and the token budget drops one"
        );
        assert!(
            !fetcher.offsets().is_empty(),
            "cap {cap}: the real loader must attempt the Viewer walk before falling back"
        );
        assert!(
            logs.contains("falling back to the repository artifacts"),
            "cap {cap}: the build must reach the artifact fallback, not the Viewer path: {logs:?}"
        );

        let load = load_witness
            .lock()
            .expect("load witness")
            .clone()
            .expect("the loader must be handed the builder's LoadConfig");
        assert_eq!(
            load.max_rows,
            Some(cap),
            "cap {cap}: the builder must bound the load at the authored entries count"
        );
        let load_cell = load
            .row_cap_bounded_source_cell
            .clone()
            .expect("the builder must wire the runtime cell onto the LoadConfig");
        let compose_cell = compose_witness
            .lock()
            .expect("compose witness")
            .clone()
            .expect("the builder must wire the runtime cell onto the ComposeConfig");
        assert!(
            load_cell.shares_allocation_with(&compose_cell),
            "cap {cap}: the loader's truncation record must reach the composition that reads it; \
             two cells would leave the fallback reporting source exhaustion"
        );

        assert!(
            logs.contains(expected),
            "cap {cap}: expected the {expected:?} diagnostic, got: {logs:?}"
        );
        assert!(
            !logs.contains(forbidden),
            "cap {cap}: the diagnostic must not also claim {forbidden:?}: {logs:?}"
        );
    }
}

#[test]
fn public_builder_non_windowed_exact_fit_reports_source_exhaustion() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::public_builder_non_windowed_exact_fit_reports_source_exhaustion"
        ),
        &[("AIPERF_DATASET_HF_ROUTE", None)],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy":"round_robin", "items":[{"name":"mock-model"}]
    }))
    .unwrap();
    let mut fetcher = HfAutoRowsFetcher::new(hf_shortfall_rows());
    fetcher.fail_viewer = true;
    let fetcher = Arc::new(fetcher);
    let load_witness = Arc::new(Mutex::new(None));
    let compose_witness = Arc::new(Mutex::new(None));
    let mut registry = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
    registry
        .register(crate::dataset::loaders::DatasetFormatRegistration::new(
            Arc::new(RecordingHfLoader::non_windowed(
                Arc::clone(&fetcher),
                Arc::clone(&load_witness),
            )),
            Arc::new(RecordingHfComposer {
                witnessed: Arc::clone(&compose_witness),
            }),
        ))
        .expect("the non-windowed hf format registers");
    let spec: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "hf-viewer-fallback-exact-fit",
        "format": "hf",
        "entries": 4,
        "options": {"min_sequence_tokens": 2},
        "source": {
            "type": "hugging_face",
            "dataset": "owner/auto-fixture",
            "subset": "default",
            "split": "train"
        }
    }))
    .unwrap();

    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        runtime.block_on(build_public_dataset(
            &registry,
            &spec,
            &models,
            RngRoot::new(Some(31)),
            &ScalarWordTokenizer,
            false,
            false,
            aiperf_core::endpoints::TokenContextPolicy::None,
            false,
            None,
            None,
            None,
            &crate::dataset::loader::AcquisitionPolicy::default(),
        ))
    });
    let dataset = result.expect("the exact-fit artifact fallback must compose");
    assert_eq!(dataset.conversations().len(), 3, "one row is dropped");
    assert!(
        logs.contains("the composer was handed the whole source"),
        "the exact-fit fallback proves source exhaustion: {logs:?}"
    );
    assert!(
        !logs.contains("Raise --num-conversations"),
        "raising the cap cannot add rows that do not exist: {logs:?}"
    );
    assert!(
        logs.contains("exhausted it"),
        "the fallback warning must agree with source exhaustion: {logs:?}"
    );
    assert!(
        !logs.contains("stopped before the end of the split"),
        "an exact fit must not warn that max_rows stopped the read early: {logs:?}"
    );

    let load = load_witness
        .lock()
        .expect("load witness")
        .clone()
        .expect("the non-windowed loader must receive the builder's config");
    let load_cell = load
        .row_cap_bounded_source_cell
        .expect("the builder must wire the fallback outcome cell for a whole load");
    let compose_cell = compose_witness
        .lock()
        .expect("compose witness")
        .clone()
        .expect("the composer must receive the same outcome cell");
    assert!(load_cell.shares_allocation_with(&compose_cell));
    assert_eq!(
        load_cell.truncation_outcome(),
        Some(crate::dataset::loader::RowCapOutcome::Exhausted),
        "the completed probe must record exact-fit exhaustion, not truncation"
    );
}

#[test]
fn pick_hf_coordinates_picks_default_config_and_train_split() {
    let info = json!({"default": {"splits": {"train": {}, "test": {}}}});
    let (c, s) = pick_hf_coordinates(info.as_object().unwrap(), "", "").unwrap();
    assert_eq!((c.as_str(), s.as_str()), ("default", "train"));
}

#[test]
fn pick_hf_coordinates_falls_back_to_test_when_no_train() {
    let info = json!({"main": {"splits": {"validation": {}, "test": {}}}});
    let (c, s) = pick_hf_coordinates(info.as_object().unwrap(), "", "").unwrap();
    assert_eq!((c.as_str(), s.as_str()), ("main", "test"));
}

#[test]
fn pick_hf_coordinates_honors_explicit_subset_and_split() {
    let info = json!({"a": {"splits": {"train": {}}}, "b": {"splits": {"x": {}}}});
    let (c, s) = pick_hf_coordinates(info.as_object().unwrap(), "b", "x").unwrap();
    assert_eq!((c.as_str(), s.as_str()), ("b", "x"));
}

#[test]
fn pick_hf_coordinates_unknown_explicit_subset_errors() {
    let info = json!({"a": {"splits": {"train": {}}}});
    assert!(pick_hf_coordinates(info.as_object().unwrap(), "missing", "").is_err());
}

#[tokio::test]
async fn hf_auto_composer_text_format_single_turn() {
    let prompts = [
        "Explain how photosynthesis converts sunlight into chemical energy in plants.",
        "Describe the structure of DNA and how genetic information is encoded within it.",
    ];
    let dataset = build(
        Arc::new(HfAutoDatasetLoader::default()),
        Arc::new(HfAutoComposer),
        json!([
            {"prompt": prompts[0],
             "completion": "Plants use chlorophyll to capture light."},
            {"prompt": prompts[1],
             "completion": "DNA is a double helix of base pairs."}
        ]),
        hf_auto_options(json!({})),
    )
    .await
    .unwrap();
    let convos = dataset.conversations();
    assert_eq!(convos.len(), 2);
    assert!(convos.iter().all(|c| c.turns.len() == 1));
    assert!(convos.iter().all(|c| c.turns[0].max_tokens.unwrap() > 0));

    // The prompt's token count must reach both `input_tokens` and the interned
    // text's `token_count`. The prompt and completion lengths differ on this
    // fixture, so a prepass row that swapped the two counts would set both
    // from the completion and fail here; the shape-only assertions above
    // cannot see that.
    let tokenizer = TiktokenTokenizer::builtin();
    for (prompt, conversation) in prompts.iter().zip(convos) {
        let expected = u32::try_from(tokenizer.encode(prompt).unwrap().len()).unwrap();
        let turn = &conversation.turns[0];
        assert_eq!(turn.input_tokens, Some(u64::from(expected)), "{prompt}");
        let handle = turn.content[0].handles[0];
        let node = dataset.segments().node(handle).unwrap();
        assert_eq!(
            node.metadata,
            ContentMetadata::Text {
                role: "user",
                token_count: expected,
            },
            "{prompt}"
        );
    }
}

#[tokio::test]
async fn hf_auto_composer_output_len_override() {
    let dataset = build(
            Arc::new(HfAutoDatasetLoader::default()),
            Arc::new(HfAutoComposer),
            json!([{
                "question": "What are the key differences between supervised and unsupervised learning here?",
                "answer": "Supervised uses labels."
            }]),
            hf_auto_options(json!({"output_len": 77})),
        )
        .await
        .unwrap();
    assert_eq!(dataset.conversations()[0].turns[0].max_tokens, Some(77));
}

#[tokio::test]
async fn hf_auto_composer_chat_format_uses_user_and_assistant() {
    let dataset = build(
            Arc::new(HfAutoDatasetLoader::default()),
            Arc::new(HfAutoComposer),
            json!([{
                "conversation": [
                    {"role": "user", "content": "What is the meaning of life, the universe, and everything today?"},
                    {"role": "assistant", "content": "42, per Douglas Adams and his famous novel."}
                ]
            }]),
            hf_auto_options(json!({})),
        )
        .await
        .unwrap();
    let convos = dataset.conversations();
    assert_eq!(convos.len(), 1);
    assert_eq!(convos[0].turns.len(), 1);
    assert!(convos[0].turns[0].max_tokens.unwrap() > 0);
}

/// The shared oracle-probe corpus — the composed text and image
/// extraction must match the pinned loader's `convert_to_conversations`.
/// (blank prompts skipped; bytes-dict images extracted; missing prompt column
/// errors name the available columns.)
#[tokio::test]
async fn hf_instruction_oracle_witness_corpus_composition() {
    let corpus = json!([
        {"question": "what is x?", "image": {"bytes": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "path": "a.png"}},
        {"question": "", "image": {"bytes": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "path": "b.png"}},
        {"question": "  ", "image": {"bytes": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "path": "c.png"}},
        {"question": "second real", "image": {"bytes": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "path": "d.png"}}
    ]);
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("question".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        corpus,
        options,
    )
    .await
    .unwrap();
    let convos = dataset.conversations();
    assert_eq!(convos.len(), 2, "blank prompts are skipped");
    // Exact composed text per surviving row, in order.
    let texts: Vec<String> = convos
        .iter()
        .map(|convo| {
            let turn = &convo.turns[0];
            let text_group = turn
                .content
                .iter()
                .find(|group| group.kind == MediaKind::Text)
                .expect("a text group");
            let node = dataset.segments().node(text_group.handles[0]).unwrap();
            std::str::from_utf8(dataset.segments().bytes(node.bytes.unwrap()).unwrap())
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(texts, ["what is x?", "second real"]);
    // Each surviving row's image group is present as the JPEG re-encode of the
    // PNG cell: HF image cells always normalize to quality-85 RGB JPEG.
    for convo in convos {
        let turn = &convo.turns[0];
        let image_group = turn
            .content
            .iter()
            .find(|group| group.kind == MediaKind::Image)
            .expect("the bytes-dict image must extract");
        let node = dataset.segments().node(image_group.handles[0]).unwrap();
        let image = dataset.segments().bytes(node.bytes.unwrap()).unwrap();
        let payload = image
            .strip_prefix(b"data:image/jpeg;base64,")
            .expect("the extracted image is the framed JPEG data URL");
        let payload = STANDARD.decode(payload).unwrap();
        aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
    }
    // Missing prompt column (no template) errors naming available columns.
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("nonexistent".into()));
    let err = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"question": "q"}]),
        options,
    )
    .await
    .expect_err("missing prompt column must reject");
    assert!(err.to_string().contains("nonexistent"), "{err}");
}

/// One `hf_instruction_response` corpus covering every row shape the typed
/// local-JSONL decode has to reproduce: an unread completion column, a
/// duplicated prompt member, a non-string prompt, a null prompt, an absent
/// prompt column, a blank line, and a non-scalar completion member.
const HF_INSTRUCTION_TYPED_CORPUS: &str = concat!(
    "{\"instruction\":\"alpha beta gamma delta\",\"response\":\"unread completion\"}\n",
    "{\"instruction\":\"first value\",\"instruction\":\"second value here\",\"response\":\"x\"}\n",
    "{\"instruction\":42,\"response\":\"x\"}\n",
    "{\"instruction\":null,\"response\":\"x\"}\n",
    "{\"response\":\"x\"}\n",
    "\n",
    "{\"instruction\":\"epsilon zeta eta theta\",\"response\":{\"nested\":[1,2,3]}}\n",
);

/// Build `hf_instruction_response` from any source with the given options.
async fn build_hf_instruction_source(
    source: DatasetSource,
    options: Map<String, Value>,
) -> Result<crate::dataset::Dataset> {
    build_hf_instruction_source_with(source, options, &TiktokenTokenizer::builtin()).await
}

/// Build the generic instruction route with a supplied tokenizer, so a test can
/// observe where the prepass ran and which batch totals it stated.
async fn build_hf_instruction_source_with(
    source: DatasetSource,
    options: Map<String, Value>,
    tokenizer: &dyn TextTokenizer,
) -> Result<crate::dataset::Dataset> {
    let mut registry = LoaderRegistry::new();
    registry.register(DatasetFormatRegistration::new(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
    ))?;
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options.clone();
    let mut load = LoadConfig::new(source);
    load.options = options;
    registry
        .build_dataset(Some("hf_instruction_response"), &load, &compose, tokenizer)
        .await
}

fn hf_instruction_prompt_options() -> Map<String, Value> {
    let mut options = Map::new();
    options.insert("prompt_column".into(), json!("instruction"));
    options
}

/// The local-JSONL route decodes only the prompt column, so it must accept,
/// skip, and convert exactly what the generic whole-row `Value` route does.
#[tokio::test]
async fn hf_instruction_typed_jsonl_keeps_only_the_prompt_column() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.jsonl");
    std::fs::write(&path, HF_INSTRUCTION_TYPED_CORPUS).unwrap();

    let mut load = LoadConfig::new(DatasetSource::Path(path));
    load.options = hf_instruction_prompt_options();
    let rows = HfInstructionDatasetLoader.load(&load).await.unwrap();

    let prompts: Vec<Option<&str>> = rows
        .iter()
        .map(|row| match &row.typed {
            Some(TypedRowPayload::HfInstruction(typed)) => typed.prompt.as_deref(),
            other => panic!("expected a typed instruction row, got {other:?}"),
        })
        .collect();
    assert_eq!(
        prompts,
        [
            // The unread completion column does not affect the prompt.
            Some("alpha beta gamma delta"),
            // A duplicated member keeps the last occurrence.
            Some("second value here"),
            // A non-string prompt converts to its JSON text.
            Some("42"),
            // A null prompt is a skipped row.
            None,
            // An absent prompt column is a skipped row.
            None,
            // A non-scalar completion member is validated and dropped.
            Some("epsilon zeta eta theta"),
        ]
    );
    // The typed channel carries the row; no `Value` tree and no retained wire.
    assert!(
        rows.iter()
            .all(|row| row.value.is_null() && row.wire.is_none())
    );
}

/// The typed route and the generic route must compose the same dataset from
/// the same bytes, including which rows survive and their token lengths.
#[tokio::test]
async fn hf_instruction_typed_jsonl_composes_like_the_generic_route() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.jsonl");
    std::fs::write(&path, HF_INSTRUCTION_TYPED_CORPUS).unwrap();

    let typed =
        build_hf_instruction_source(DatasetSource::Path(path), hf_instruction_prompt_options())
            .await
            .expect("the typed route must load");
    let generic = build_hf_instruction_source(
        DatasetSource::Bytes(Bytes::from(HF_INSTRUCTION_TYPED_CORPUS.as_bytes().to_vec())),
        hf_instruction_prompt_options(),
    )
    .await
    .expect("the generic route must load");

    let shape = |dataset: &crate::dataset::Dataset| {
        dataset
            .conversations()
            .iter()
            .map(|conversation| {
                conversation
                    .turns
                    .iter()
                    .map(|turn| (turn.input_tokens, turn.max_tokens))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(&typed), shape(&generic));
    assert_eq!(
        typed.conversations().len(),
        4,
        "the four non-empty prompts survive"
    );
}

/// A generic (`/rows`-shaped) instruction corpus wide enough to engage the
/// bounded prepass, with a distinct prompt per row so a reordered count cannot
/// pass by coincidence.
///
/// The prompt body is long enough that the corpus clears
/// `huggingface::PREPASS_MIN_TOTAL_PROMPT_BYTES` (about 64 KB over 200 rows), so
/// these tests exercise the prepass rather than the small-corpus serial path.
fn generic_instruction_corpus(rows: usize) -> String {
    let mut corpus = String::new();
    for index in 0..rows {
        corpus.push_str(&format!(
            "{{\"instruction\":\"row {index} prompt body {}\",\"response\":\"unread {index}\"}}\n",
            "x".repeat(300 + index % 7)
        ));
    }
    corpus
}

/// Compose the generic corpus and assert every turn's `input_tokens` is the
/// tokenizer's own count for that row's prompt, in row order.
///
/// This is the invariant the prepass can break: it runs the encode off the
/// calling thread and hands the count back by index, so a misaligned or stale
/// count shows up here as a wrong `input_tokens` on a known prompt.
async fn assert_generic_instruction_counts() {
    const ROWS: usize = 200;
    let dataset = build_hf_instruction_source(
        DatasetSource::Bytes(Bytes::from(generic_instruction_corpus(ROWS).into_bytes())),
        hf_instruction_prompt_options(),
    )
    .await
    .expect("the generic route must load");

    let tokenizer = TiktokenTokenizer::builtin();
    let conversations = dataset.conversations();
    assert_eq!(conversations.len(), ROWS, "every row survives");
    for (index, conversation) in conversations.iter().enumerate() {
        let prompt = format!("row {index} prompt body {}", "x".repeat(300 + index % 7));
        let expected = tokenizer.encode(&prompt).unwrap().len() as u64;
        assert_eq!(conversation.turns.len(), 1);
        assert_eq!(
            conversation.turns[0].input_tokens,
            Some(expected),
            "row {index} carries the count of its own prompt"
        );
    }
}

/// With the prepass enabled (the default), the bounded-pool encode must produce
/// the same per-row counts as the tokenizer itself.
#[tokio::test]
async fn hf_instruction_generic_prepass_counts_match_the_tokenizer() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hf_instruction_generic_prepass_counts_match_the_tokenizer"
        ),
        &[("AIPERF_HF_INSTRUCTION_PREPASS", None)],
    ) {
        return;
    }
    assert_generic_instruction_counts().await;
}

/// With the prepass switched off, the serial route must produce the same
/// counts — the toggle changes where the encode runs, not its result.
#[tokio::test]
async fn hf_instruction_serial_route_counts_match_the_tokenizer() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hf_instruction_serial_route_counts_match_the_tokenizer"
        ),
        &[("AIPERF_HF_INSTRUCTION_PREPASS", Some("0"))],
    ) {
        return;
    }
    assert_generic_instruction_counts().await;
}

/// Records the thread each `encode` ran on and every batch total stated to the
/// prepass seam, so a test can tell the bounded pool from the calling thread.
struct PrepassRoutingTokenizer {
    caller: std::thread::ThreadId,
    encodes: Mutex<Vec<std::thread::ThreadId>>,
    prepares: Mutex<Vec<usize>>,
}

impl PrepassRoutingTokenizer {
    fn new() -> Self {
        Self {
            caller: std::thread::current().id(),
            encodes: Mutex::new(Vec::new()),
            prepares: Mutex::new(Vec::new()),
        }
    }

    fn caller(&self) -> std::thread::ThreadId {
        self.caller
    }

    fn encodes(&self) -> Vec<std::thread::ThreadId> {
        self.encodes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn prepares(&self) -> Vec<usize> {
        self.prepares
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

impl TextTokenizer for PrepassRoutingTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.encodes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(std::thread::current().id());
        Ok(word_tokens(text))
    }

    fn prepare_batch_for(&self, total_bytes: usize, _parallelism: usize) -> bool {
        self.prepares
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(total_bytes);
        false
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Err(TokenizerError::Decode(
            "decode is not used by this test".into(),
        ))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "prepass-routing"
    }
}

/// A generic instruction corpus of `rows` rows whose prompts are exactly
/// `prompt_bytes` bytes each, so the prepass's stated total is exact.
fn sized_generic_instruction_corpus(rows: usize, prompt_bytes: usize) -> String {
    let mut corpus = String::new();
    for _ in 0..rows {
        corpus.push_str(&format!(
            "{{\"instruction\":\"{}\",\"response\":\"unread\"}}\n",
            "p".repeat(prompt_bytes)
        ));
    }
    corpus
}

/// The prepass gate keys on the corpus's **total** prompt bytes, and a corpus
/// below the floor never starts the bounded pool.
///
/// The floor is the measured crossover. `spec_al_mbpp` (500 rows / 39,324
/// prompt bytes) regressed −0.556 ms under the ungated prepass, while
/// `spec_al_humaneval` (164 rows / 73,980 B) won +1.292 ms and
/// `spec_al_math500` (500 rows / 97,946 B) won +3.071 ms. Neither row count
/// nor bytes per row separates them: `spec_al_mbpp` and `spec_al_math500` have
/// the same 500 rows, and `alpaca` has fewer bytes per row than `spec_al_mbpp`
/// and is 200× faster.
///
/// Both corpora here are 128 rows, so the byte floor is the only thing that can
/// send them serial.
#[tokio::test]
async fn the_instruction_prepass_gate_routes_on_total_prompt_bytes() {
    // A `prompt_template` keeps this corpus on the generic `/rows` route, which
    // is the arm this byte floor gates. Without one the loader takes the typed
    // prompt-column-only decode, whose prepass is gated on row count
    // (`PARALLEL_PREPASS_MIN_ROWS`) rather than on total prompt bytes, so the
    // corpus would never reach the gate under test.
    let mut options = hf_instruction_prompt_options();
    options.insert("prompt_template".into(), json!("{instruction}"));
    // 128 rows x 400 B = 51,200 B, below the 56 KiB floor: serial, no pool.
    let below = PrepassRoutingTokenizer::new();
    let dataset = build_hf_instruction_source_with(
        DatasetSource::Bytes(Bytes::from(
            sized_generic_instruction_corpus(128, 400).into_bytes(),
        )),
        options.clone(),
        &below,
    )
    .await
    .expect("the gated corpus must load");
    assert_eq!(dataset.conversations().len(), 128, "every row survives");
    assert!(
        below.prepares().is_empty(),
        "a corpus below the byte floor must not state a batch to the prepass seam"
    );
    assert_eq!(below.encodes().len(), 128, "one encode per row");
    assert!(
        below
            .encodes()
            .iter()
            .all(|thread| *thread == below.caller()),
        "a corpus below the byte floor must encode on the calling thread: {:?}",
        below.encodes()
    );

    // 128 rows x 500 B = 64,000 B, above the floor: the bounded pool encodes.
    let above = PrepassRoutingTokenizer::new();
    let dataset = build_hf_instruction_source_with(
        DatasetSource::Bytes(Bytes::from(
            sized_generic_instruction_corpus(128, 500).into_bytes(),
        )),
        options,
        &above,
    )
    .await
    .expect("the prepass corpus must load");
    assert_eq!(dataset.conversations().len(), 128, "every row survives");
    assert_eq!(
        above.prepares(),
        vec![128 * 500],
        "a corpus above the floor states its exact total to the seam"
    );
    assert!(
        above
            .encodes()
            .iter()
            .any(|thread| *thread != above.caller()),
        "a corpus above the byte floor must encode on the bounded pool: {:?}",
        above.encodes()
    );
}

/// A short corpus above the byte floor takes the pool: total prompt
/// bytes, not a row-count proxy, determine whether startup is repaid.
/// `blazedit_10k` (90 rows/about 1.0 MB) and `blazedit_5k`
/// (96 rows/about 0.58 MB) exercise this shape.
#[tokio::test]
async fn a_short_instruction_corpus_above_the_byte_floor_takes_the_pool() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_short_instruction_corpus_above_the_byte_floor_takes_the_pool"
        ),
        &[("AIPERF_HF_INSTRUCTION_PREPASS", None)],
    ) {
        return;
    }
    const ROWS: usize = 90;
    const PROMPT_BYTES: usize = 8_000;
    let tokenizer = PrepassRoutingTokenizer::new();
    let dataset = build_hf_instruction_source_with(
        DatasetSource::Bytes(Bytes::from(
            sized_generic_instruction_corpus(ROWS, PROMPT_BYTES).into_bytes(),
        )),
        hf_instruction_prompt_options(),
        &tokenizer,
    )
    .await
    .expect("the short corpus must load");

    assert_eq!(dataset.conversations().len(), ROWS, "every row survives");
    assert_eq!(
        tokenizer.prepares(),
        vec![ROWS * PROMPT_BYTES],
        "the corpus states its exact total to the seam"
    );
    assert!(
        tokenizer
            .encodes()
            .iter()
            .any(|thread| *thread != tokenizer.caller()),
        "{ROWS} rows x {PROMPT_BYTES} B must encode on the bounded pool: {:?}",
        tokenizer.encodes()
    );
}

/// A templated corpus must resolve its template on the prepass: the text it
/// encodes is the formatted prompt, and the count it hands back is that text's
/// count.
///
/// `blazedit_10k` and `blazedit_5k` are the only catalog keys that set
/// `prompt_template`, and before this arm the prepass could not see their
/// prompts at all — it read the prompt column, which a template does not use.
#[tokio::test]
async fn an_instruction_prompt_template_is_resolved_on_the_prepass() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::an_instruction_prompt_template_is_resolved_on_the_prepass"
        ),
        &[("AIPERF_HF_INSTRUCTION_PREPASS", None)],
    ) {
        return;
    }
    const ROWS: usize = 90;
    const CODE_BYTES: usize = 8_000;
    const TEMPLATE: &str = "Original: ```python {code} ```\nChange: {change_request}\n";
    let formatted = |index: usize| {
        format!(
            "Original: ```python {} ```\nChange: change {index}\n",
            "c".repeat(CODE_BYTES)
        )
    };
    let mut corpus = String::new();
    for index in 0..ROWS {
        corpus.push_str(&format!(
            "{{\"code\":\"{}\",\"change_request\":\"change {index}\"}}\n",
            "c".repeat(CODE_BYTES)
        ));
    }
    let mut options = Map::new();
    options.insert("prompt_column".into(), json!("change_request"));
    options.insert("prompt_template".into(), json!(TEMPLATE));
    let tokenizer = PrepassRoutingTokenizer::new();
    let dataset = build_hf_instruction_source_with(
        DatasetSource::Bytes(Bytes::from(corpus.into_bytes())),
        options,
        &tokenizer,
    )
    .await
    .expect("the templated corpus must load");

    assert_eq!(dataset.conversations().len(), ROWS, "every row survives");
    let expected_total: usize = (0..ROWS).map(|index| formatted(index).len()).sum();
    assert_eq!(
        tokenizer.prepares(),
        vec![expected_total],
        "the gate must measure the formatted prompt, not the template source"
    );
    assert!(
        tokenizer
            .encodes()
            .iter()
            .any(|thread| *thread != tokenizer.caller()),
        "a templated corpus above the byte floor must encode on the pool"
    );
    for (index, conversation) in dataset.conversations().iter().enumerate() {
        assert_eq!(conversation.turns.len(), 1);
        assert_eq!(
            conversation.turns[0].input_tokens,
            Some(word_tokens(&formatted(index)).len() as u64),
            "row {index} carries the count of its formatted prompt"
        );
    }
}

/// Render the catalog's Blazedit template through the real instruction
/// loader/composer and compare the interned turn text with the oracle-derived
/// golden bytes. The catalog test independently pins both native entries to the
/// same fixture, so this covers the emitted prompt rather than only YAML text.
#[tokio::test]
async fn blazedit_oracle_golden_matches_the_emitted_prompt_bytes() {
    #[derive(serde::Deserialize)]
    struct BlazeditGolden {
        oracle_revision: String,
        row: Value,
        prompt_template: String,
        expected_prompt: String,
    }
    let golden: BlazeditGolden = serde_json::from_str(include_str!(
        "../../../../../contracts/public-datasets/v1/blazedit-prompt-golden.json"
    ))
    .expect("parse Blazedit oracle golden");
    assert_eq!(
        golden.oracle_revision,
        "e978c608e045325465f2abd9a4f6e22f2d4a8335"
    );
    let mut options = Map::new();
    options.insert("prompt_column".into(), json!("change_request"));
    options.insert("prompt_template".into(), json!(golden.prompt_template));
    let dataset = build_hf_instruction_source(DatasetSource::Inline(json!([golden.row])), options)
        .await
        .expect("render the Blazedit oracle row");
    assert_eq!(dataset.conversations().len(), 1);
    let turn = &dataset.conversations()[0].turns[0];
    assert_eq!(
        text_bytes(&dataset, turn),
        golden.expected_prompt.as_bytes(),
        "the emitted prompt must preserve every newline and fence"
    );
}

#[tokio::test]
async fn hf_instruction_typed_jsonl_parallel_prepass_matches_the_serial_route() {
    // At or above the prepass threshold the typed route encodes every prompt on
    // the bounded pool and interns the precomputed counts serially. The composed
    // dataset must be identical to the generic route, which encodes serially:
    // same surviving rows, same order, same token counts.
    let directory = tempfile::tempdir().unwrap();
    let mut corpus = String::new();
    for index in 0..200 {
        let prompt = match index % 7 {
            0 => String::new(),
            1 => "   ".to_owned(),
            _ => format!("prompt {index} alpha beta gamma delta epsilon zeta eta theta"),
        };
        corpus.push_str(&format!(
            "{{\"instruction\":{},\"response\":\"completion {index}\"}}\n",
            serde_json::to_string(&prompt).unwrap()
        ));
    }
    let path = directory.path().join("many.jsonl");
    std::fs::write(&path, &corpus).unwrap();

    let typed =
        build_hf_instruction_source(DatasetSource::Path(path), hf_instruction_prompt_options())
            .await
            .expect("the typed route must load");
    let generic = build_hf_instruction_source(
        DatasetSource::Bytes(Bytes::from(corpus.into_bytes())),
        hf_instruction_prompt_options(),
    )
    .await
    .expect("the generic route must load");

    let shape = |dataset: &crate::dataset::Dataset| {
        dataset
            .conversations()
            .iter()
            .map(|conversation| {
                conversation
                    .turns
                    .iter()
                    .map(|turn| (turn.input_tokens, turn.max_tokens))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(shape(&typed), shape(&generic));
    // 200 rows minus the 29 empty and 29 whitespace prompts.
    assert_eq!(typed.conversations().len(), 200 - 29 - 29);
}

#[tokio::test]
async fn typed_instruction_states_its_own_pool_width_below_the_shared_floor() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::typed_instruction_states_its_own_pool_width_below_the_shared_floor"
        ),
        &[("RAYON_NUM_THREADS", Some("1"))],
    ) {
        return;
    }
    const ROWS: usize = 64;
    const _: () = assert!(
        ROWS >= super::huggingface::PARALLEL_PREPASS_MIN_ROWS
            && ROWS < super::support::PARALLEL_PREPASS_MIN_ROWS
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("typed-width.jsonl");
    std::fs::write(&path, sized_generic_instruction_corpus(ROWS, 100)).unwrap();
    let tokenizer = PrepareRecordingTokenizer::new();
    let dataset = build_hf_instruction_source_with(
        DatasetSource::Path(path),
        hf_instruction_prompt_options(),
        &tokenizer,
    )
    .await
    .unwrap();
    let expected = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, 16);
    assert_eq!(tokenizer.widths(), vec![expected]);
    assert_eq!(tokenizer.encode_count(), ROWS);
    assert_eq!(dataset.conversations().len(), ROWS);
}

#[tokio::test]
async fn hf_instruction_non_object_row_keeps_its_diagnostic_at_prepass_scale() {
    // At prepass scale the encode fans out before the serial pass. A corpus
    // carrying a non-object row must still report that row's own error at its
    // own position, so the prepass is skipped for it rather than surfacing a
    // later row's failure first.
    let directory = tempfile::tempdir().unwrap();
    let mut corpus = String::new();
    for index in 0..200 {
        if index == 150 {
            corpus.push_str("42\n");
        } else {
            corpus.push_str(&format!(
                "{{\"instruction\":\"prompt {index} alpha beta gamma\",\"response\":\"x\"}}\n"
            ));
        }
    }
    let path = directory.path().join("bad-row.jsonl");
    std::fs::write(&path, corpus).unwrap();
    let error = build_hf_instruction_source(
        DatasetSource::Path(path.clone()),
        hf_instruction_prompt_options(),
    )
    .await
    .expect_err("a non-object row must reject");
    assert_eq!(
        error.to_string(),
        format!(
            "invalid dataset: {}:151: dataset row must be an object",
            path.display()
        )
    );
}

#[tokio::test]
async fn hf_instruction_typed_jsonl_rejects_a_non_object_row_after_the_first() {
    // Both borrowed and typed paths reject non-object rows at any position.
    // Checking only the first row cannot establish that later authored rows
    // are validated rather than silently skipped.
    let directory = tempfile::tempdir().unwrap();
    for (index, row) in ["42", "null", "\"text\"", "[1,2]", "true"]
        .into_iter()
        .enumerate()
    {
        let path = directory.path().join(format!("later-{index}.jsonl"));
        std::fs::write(&path, format!("{{\"instruction\":\"a\"}}\n{row}\n")).unwrap();
        let error = build_hf_instruction_source(
            DatasetSource::Path(path.clone()),
            hf_instruction_prompt_options(),
        )
        .await
        .expect_err("a non-object row after the first must reject");
        assert_eq!(
            error.to_string(),
            format!(
                "invalid dataset: {}:2: dataset row must be an object",
                path.display()
            ),
            "row content {row:?} must report the borrowed path's object error at its own line"
        );
    }
}

/// A missing prompt column and a non-object row must produce the generic
/// route's exact error text from the typed route too.
#[tokio::test]
async fn hf_instruction_typed_jsonl_reports_the_generic_route_errors() {
    let directory = tempfile::tempdir().unwrap();

    let missing = directory.path().join("missing.jsonl");
    std::fs::write(&missing, "{\"response\":\"x\"}\n").unwrap();
    let error = build_hf_instruction_source(
        DatasetSource::Path(missing),
        hf_instruction_prompt_options(),
    )
    .await
    .expect_err("a missing prompt column must reject");
    assert!(
        error
            .to_string()
            .contains("prompt column \"instruction\" is missing; available columns: response"),
        "{error}"
    );

    let scalar = directory.path().join("scalar.jsonl");
    std::fs::write(&scalar, "[1,2,3]\n").unwrap();
    let error =
        build_hf_instruction_source(DatasetSource::Path(scalar), hf_instruction_prompt_options())
            .await
            .expect_err("a non-object row must reject");
    assert!(
        error.to_string().contains("dataset row must be an object"),
        "{error}"
    );
}

#[tokio::test]
async fn hf_instruction_typed_jsonl_validates_unread_members_like_the_generic_route() {
    // The typed decoder drops every member but the prompt, so those members must
    // still be validated exactly as the whole-row `Value` decode validated them.
    // `ValidatedIgnored` drives `deserialize_any`, which keeps serde_json's
    // number-range and recursion limits; `serde::de::IgnoredAny` would skip the
    // number lexically and accept a row the borrowed path rejects. This test
    // fails if the typed visitor is ever switched to `IgnoredAny`.
    let directory = tempfile::tempdir().unwrap();
    for (index, row) in [
        // A number beyond `f64`'s range in the unread completion column.
        "{\"instruction\":\"a\",\"response\":1e400}",
        // The same in a nested container the typed decoder never reads.
        "{\"instruction\":\"a\",\"response\":{\"nested\":[1e400]}}",
    ]
    .into_iter()
    .enumerate()
    {
        let path = directory.path().join(format!("unread-{index}.jsonl"));
        std::fs::write(&path, format!("{row}\n")).unwrap();
        let typed =
            build_hf_instruction_source(DatasetSource::Path(path), hf_instruction_prompt_options())
                .await
                .expect_err("the typed route must reject a row the Value route rejects");
        assert!(
            typed.to_string().contains("number out of range"),
            "typed route error must be the decoder's range error: {typed}"
        );

        let generic = build_hf_instruction_source(
            DatasetSource::Bytes(Bytes::from(format!("{row}\n").into_bytes())),
            hf_instruction_prompt_options(),
        )
        .await
        .expect_err("the generic route rejects the same row");
        assert!(
            generic.to_string().contains("number out of range"),
            "generic route error must be the decoder's range error: {generic}"
        );
    }
}

#[tokio::test]
async fn hf_instruction_typed_jsonl_decodes_escapes_and_invalid_utf8_like_the_generic_route() {
    // The typed route decodes through the `&str` entry point once framing has
    // validated the line. Escapes must decode identically, and a line that is
    // not valid UTF-8 must fall back to the byte entry point so the decoder
    // itself produces the error rather than the framing pass.
    let directory = tempfile::tempdir().unwrap();

    let escaped = "{\"instruction\":\"line\\nbreak \\u00e9 \\\"quoted\\\"\",\"response\":\"x\"}\n";
    let path = directory.path().join("escaped.jsonl");
    std::fs::write(&path, escaped).unwrap();
    let typed =
        build_hf_instruction_source(DatasetSource::Path(path), hf_instruction_prompt_options())
            .await
            .expect("escaped prompts decode");
    let generic = build_hf_instruction_source(
        DatasetSource::Bytes(Bytes::from(escaped.as_bytes().to_vec())),
        hf_instruction_prompt_options(),
    )
    .await
    .expect("escaped prompts decode on the generic route too");
    let prompts = |dataset: &crate::dataset::Dataset| {
        dataset
            .conversations()
            .iter()
            .flat_map(|conversation| conversation.turns.iter())
            .map(|turn| turn.input_tokens)
            .collect::<Vec<_>>()
    };
    assert_eq!(prompts(&typed), prompts(&generic));
    assert_eq!(typed.conversations().len(), 1);

    let invalid = b"{\"instruction\":\"ok\",\"response\":\"\xff\xfe\"}\n";
    let path = directory.path().join("invalid-utf8.jsonl");
    std::fs::write(&path, invalid).unwrap();
    let typed_error =
        build_hf_instruction_source(DatasetSource::Path(path), hf_instruction_prompt_options())
            .await
            .expect_err("invalid UTF-8 must reject on the typed route");
    let generic_error = build_hf_instruction_source(
        DatasetSource::Bytes(Bytes::from(invalid.to_vec())),
        hf_instruction_prompt_options(),
    )
    .await
    .expect_err("invalid UTF-8 must reject on the generic route");
    // Both routes report the decoder's own error; only the row origin differs.
    let decoder_message = |error: &DatasetError| {
        error
            .to_string()
            .rsplit_once("invalid JSON: ")
            .map(|(_, message)| message.to_owned())
            .unwrap_or_else(|| error.to_string())
    };
    assert_eq!(
        decoder_message(&typed_error),
        decoder_message(&generic_error)
    );
}

#[tokio::test]
async fn hf_instruction_template_and_media_are_composed() {
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("question".into()));
    options.insert(
        "prompt_template".into(),
        Value::String("Code: {code}; Q: {question}".into()),
    );
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"code":"x=1","question":"why?","image":{"src":"https://example.com/i.png"}}]),
        options,
    )
    .await
    .unwrap();
    let turn = &dataset.conversations()[0].turns[0];
    assert!(
        turn.content
            .iter()
            .any(|group| group.kind == MediaKind::Text)
    );
    assert!(
        turn.content
            .iter()
            .any(|group| group.kind == MediaKind::Image)
    );
}

#[tokio::test]
async fn hf_instruction_media_prepass_keeps_source_order() {
    // Past `PARALLEL_PREPASS_MIN_ROWS`, so the media branch's bounded-pool
    // prepass runs and the ordered intern pass has to re-establish source
    // order for every row's text, token count and media reference.
    let rows: Vec<Value> = (0..300)
        .map(|index| {
            json!({
                "question": format!("question number {index} about the picture"),
                "image": {"src": format!("https://example.com/{index}.png")},
            })
        })
        .collect();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("question".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        Value::Array(rows),
        options,
    )
    .await
    .unwrap();
    let conversations = dataset.conversations();
    assert_eq!(conversations.len(), 300);
    let tokenizer = TiktokenTokenizer::builtin();
    for (index, conversation) in conversations.iter().enumerate() {
        let turn = &conversation.turns[0];
        let prompt = format!("question number {index} about the picture");
        let text_handle = turn.content[0].handles[0];
        let text_node = dataset.segments().node(text_handle).unwrap();
        assert_eq!(
            dataset.segments().bytes(text_node.bytes.unwrap()).unwrap(),
            prompt.as_bytes()
        );
        assert_eq!(
            turn.input_tokens,
            Some(tokenizer.encode(&prompt).unwrap().len() as u64)
        );
        assert_eq!(
            content_bytes(&dataset, turn, MediaKind::Image),
            format!("https://example.com/{index}.png").as_bytes()
        );
    }
}

/// Past the parallel threshold, where the media prepass sizes itself from the
/// rows' image headers: an undecodable non-ASCII bytes cell on a composed row
/// fails the build with the same validation error a serial build reports, and
/// blank-prompt rows are skipped exactly as they were, whatever their image
/// cell holds, rather than estimated or panicking.
#[tokio::test]
async fn hf_instruction_media_prepass_tolerates_non_ascii_and_skipped_rows() {
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::new(2, 2))
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    // A JPEG whose frame header lies past the 64 KiB estimation prefix.
    let mut jpeg = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::new(8, 8))
        .write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
        .unwrap();
    let mut long_header = jpeg[..2].to_vec();
    for _ in 0..2 {
        long_header.extend_from_slice(&[0xFF, 0xEF, 0xFF, 0xFF]);
        long_header.extend(std::iter::repeat_n(0_u8, 0xFFFF - 2));
    }
    long_header.extend_from_slice(&jpeg[2..]);
    let rows = |special: Value| -> Vec<Value> {
        (0..300)
            .map(|index| match index {
                7 => special.clone(),
                9 => json!({"question": "  ", "image": {"bytes": STANDARD.encode(&long_header)}}),
                11 => json!({"question": "", "image": {"bytes": "€€"}}),
                _ => json!({
                    "question": format!("question {index}"),
                    "image": {"bytes": STANDARD.encode(&png)},
                }),
            })
            .collect()
    };
    let options = || {
        let mut options = Map::new();
        options.insert("prompt_column".into(), Value::String("question".into()));
        options.insert("image_column".into(), Value::String("image".into()));
        options
    };
    let build_rows = |rows: Vec<Value>| {
        build(
            Arc::new(HfInstructionDatasetLoader),
            Arc::new(HfInstructionComposer),
            Value::Array(rows),
            options(),
        )
    };

    // Two skipped rows, one composed row with a long-header image.
    let dataset = build_rows(rows(json!({
        "question": "question 7",
        "image": {"bytes": STANDARD.encode(&long_header)},
    })))
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 298);

    // A composed non-ASCII cell: the error a serial build reports.
    let parallel = build_rows(rows(
        json!({"question": "question 7", "image": {"bytes": "€€"}}),
    ))
    .await
    .expect_err("an undecodable image fails the build");
    let serial = build_rows(vec![
        json!({"question": "question 7", "image": {"bytes": "€€"}}),
    ])
    .await
    .expect_err("an undecodable image fails the build");
    assert!(
        matches!(parallel, DatasetError::Validation(_)),
        "{parallel}"
    );
    assert_eq!(parallel.to_string(), serial.to_string());
}

#[tokio::test]
async fn hf_instruction_output_length_uses_only_the_configured_fallback() {
    for limit in [None, Some(512)] {
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
        compose
            .format_options
            .insert("prompt_column".into(), json!("question"));
        compose.output_length_distribution =
            limit.map(|value| SamplingDistribution::fixed(f64::from(value)).unwrap());
        let dataset = build_with_config(
            Arc::new(HfInstructionDatasetLoader),
            Arc::new(HfInstructionComposer),
            json!([{"question": "edit this code"}, {"question": "explain the change"}]),
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        assert_eq!(dataset.conversations().len(), 2);
        for conversation in dataset.conversations() {
            assert_eq!(conversation.turns[0].max_tokens, limit);
        }
    }
}

/// Differential proof for the prepass: a token count measured ahead of the
/// serial intern must account for exactly what the encode-on-compose path
/// accounts for, byte for byte. The same check covers the `None` fallback a
/// caller uses when no count was precomputed — the turn composer then encodes
/// the text itself, and must reach the same count.
#[test]
fn compose_text_turn_precomputed_count_matches_encode_on_compose() {
    let tokenizer = TiktokenTokenizer::builtin();
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));
    let mut finalizer = config.finalizer().unwrap();
    let mut segments = LayeredSegmentBuilder::new();
    let text = "the quick brown fox jumps over the lazy dog";
    let expected = u32::try_from(tokenizer.encode(text).unwrap().len()).unwrap();

    let encoded = compose_text_turn(text, &tokenizer, &mut segments, &mut finalizer, None, None)
        .expect("encode-on-compose");
    let precomputed = compose_text_turn(
        text,
        &tokenizer,
        &mut segments,
        &mut finalizer,
        None,
        Some(expected),
    )
    .expect("precomputed count");
    assert_eq!(precomputed.input_tokens, encoded.input_tokens);
    assert_eq!(encoded.input_tokens, Some(u64::from(expected)));

    for (turn, label) in [
        (&encoded, "encode-on-compose"),
        (&precomputed, "precomputed"),
    ] {
        let handle = turn.content[0].handles[0];
        let node = segments.node(handle).unwrap();
        assert_eq!(node.role(), Some("user"), "{label}");
        assert_eq!(
            node.token_count(),
            Some(expected as usize),
            "{label}: the interned count"
        );
        assert_eq!(
            segments.bytes(node.bytes.unwrap()).unwrap(),
            text.as_bytes(),
            "{label}: the interned bytes"
        );
    }
}

/// The instruction composer's parallel prepass must not change the input-token
/// accounting: every surviving row's `input_tokens` and interned text count
/// equal what the tokenizer reports for that row's composed prompt.
#[tokio::test]
async fn hf_instruction_input_tokens_match_direct_encoding() {
    let tokenizer = TiktokenTokenizer::builtin();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([
            {"prompt": "first prompt with several words"},
            {"prompt": "   "},
            {"prompt": "second prompt"},
            {"prompt": 7}
        ]),
        options,
    )
    .await
    .unwrap();
    let conversations = dataset.conversations();
    assert_eq!(conversations.len(), 3, "the blank prompt is skipped");
    for (conversation, prompt) in
        conversations
            .iter()
            .zip(["first prompt with several words", "second prompt", "7"])
    {
        let turn = &conversation.turns[0];
        let expected = tokenizer.encode(prompt).unwrap().len() as u64;
        assert_eq!(turn.input_tokens, Some(expected), "{prompt:?}");
        let text_group = turn
            .content
            .iter()
            .find(|group| group.kind == MediaKind::Text)
            .expect("a text group");
        let node = dataset.segments().node(text_group.handles[0]).unwrap();
        assert_eq!(node.token_count(), Some(expected as usize), "{prompt:?}");
        assert_eq!(
            dataset.segments().bytes(node.bytes.unwrap()).unwrap(),
            prompt.as_bytes(),
            "{prompt:?}"
        );
    }
}

/// The media path takes its text token count from the same prepass, so a row
/// with an image column must still report the prompt's exact token count.
#[tokio::test]
async fn hf_instruction_media_rows_use_the_precomputed_text_count() {
    let tokenizer = TiktokenTokenizer::builtin();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let prompt = "describe the attached picture in detail";
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"prompt": prompt, "image": {"src": "https://example.com/i.png"}}]),
        options,
    )
    .await
    .unwrap();
    let turn = &dataset.conversations()[0].turns[0];
    let expected = tokenizer.encode(prompt).unwrap().len();
    assert_eq!(turn.input_tokens, Some(expected as u64));
    let text_group = turn
        .content
        .iter()
        .find(|group| group.kind == MediaKind::Text)
        .expect("a text group");
    assert_eq!(text_group.handles.len(), 1, "only the prompt is text");
    let node = dataset.segments().node(text_group.handles[0]).unwrap();
    assert_eq!(node.token_count(), Some(expected));
    assert_eq!(
        dataset.segments().bytes(node.bytes.unwrap()).unwrap(),
        prompt.as_bytes()
    );
}

/// `hf_conversation`'s `single_turn` branch carries the first user
/// message's precomputed count too; its accounting must match a direct encode.
#[tokio::test]
async fn hf_conversation_single_turn_input_tokens_match_direct_encoding() {
    let tokenizer = TiktokenTokenizer::builtin();
    let mut options = Map::new();
    options.insert(
        "conversation_column".into(),
        Value::String("messages".into()),
    );
    let dataset = build(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([{"messages":[
            {"role":"user","content":"first question about several things"},
            {"role":"assistant","content":"ignored answer"},
            {"role":"user","content":"second question"}
        ]}]),
        options,
    )
    .await
    .unwrap();
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(
        turns.len(),
        1,
        "single_turn keeps only the first user message"
    );
    let expected = tokenizer
        .encode("first question about several things")
        .unwrap()
        .len() as u64;
    assert_eq!(turns[0].input_tokens, Some(expected));
}

/// Bounds the encode *count* only: the prepass measures each prompt once and
/// the serial pass reuses that count, so no prompt is encoded twice. Without
/// the carried count the serial intern would add one encode per row.
///
/// Limitation: this pins *how many* encodes happen, not *where* they run. A
/// serial composer that encodes each prompt exactly once on the compose thread
/// satisfies it, so it does not establish that the encode moved onto the
/// prepass pool. Placement is pinned separately by
/// [`hf_prepass_encodes_run_on_the_prepass_pool`].
#[tokio::test]
async fn hf_instruction_and_single_turn_conversation_encode_each_prompt_once() {
    let tokenizer = CountingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("prompt_column".into(), json!("prompt"));
    compose
        .format_options
        .insert("image_column".into(), json!("image"));
    let dataset = build_with_config(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([
            {"prompt": "alpha beta", "image": {"src": "https://example.com/a.png"}},
            {"prompt": "gamma delta seven", "image": {"src": "https://example.com/b.png"}}
        ]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 2);
    assert_eq!(
        tokenizer.count(),
        2,
        "each instruction prompt is encoded exactly once"
    );

    let tokenizer = CountingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    let dataset = build_with_config(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([
            {"messages":[{"role":"user","content":"alpha beta"},{"role":"assistant","content":"x"}]},
            {"messages":[{"role":"user","content":"gamma delta seven"},{"role":"assistant","content":"y"}]}
        ]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 2);
    assert_eq!(
        tokenizer.count(),
        2,
        "each single-turn prompt is encoded exactly once"
    );
}

/// The prepass pool names its workers `aiperf-hf-prepass-<index>`
/// (`huggingface.rs::prepass_pool`), so a recorded thread name is a placement
/// probe that needs no timing, no sleep, and no assumed host concurrency.
const PREPASS_THREAD_NAME_PREFIX: &str = "aiperf-hf-prepass-";

fn is_prepass_thread(name: Option<&str>) -> bool {
    name.is_some_and(|name| name.starts_with(PREPASS_THREAD_NAME_PREFIX))
}

/// Every recorded encode must have run on a prepass worker thread.
fn assert_encodes_ran_on_the_prepass_pool(
    tokenizer: &ThreadRecordingTokenizer,
    expected: usize,
    label: &str,
) {
    let names = tokenizer.thread_names();
    assert_eq!(
        names.len(),
        expected,
        "{label}: one encode per prompt expected: {names:?}"
    );
    let misplaced: Vec<&Option<String>> = names
        .iter()
        .filter(|name| !is_prepass_thread(name.as_deref()))
        .collect();
    assert!(
        misplaced.is_empty(),
        "{label}: every prompt encode must run on the bounded prepass pool \
         (threads named `{PREPASS_THREAD_NAME_PREFIX}*`), but these ran \
         elsewhere: {misplaced:?} (all threads: {names:?})"
    );
}

/// Pins the optimization's *placement*: the instruction and single-turn
/// conversation prepasses must perform their prompt encodes on the bounded
/// prepass pool, not on the serial compose pass.
///
/// [`hf_instruction_and_single_turn_conversation_encode_each_prompt_once`] only
/// bounds the encode count, which a serial implementation also satisfies. This
/// test records the OS thread of every `encode` call and requires the pool's
/// `aiperf-hf-prepass-*` workers, so it fails if the encode moves back onto the
/// serial pass.
///
/// Deterministic by construction: the pool names its threads regardless of host
/// core count, and the assertion observes only thread identity — never elapsed
/// time or scheduler behavior. The pool passes its width explicitly to
/// `ThreadPoolBuilder`, so `RAYON_NUM_THREADS` does not govern it; the isolated
/// child pins that variable to 1 to show the placement does not depend on the
/// global pool's width either.
///
/// Each fixture is sized to clear the instruction prepass's gate: a corpus
/// below the byte floor, or one carrying a media column, deliberately stays on
/// the calling thread, so a smaller or media-bearing fixture would fail here
/// for the wrong reason.
#[tokio::test]
async fn hf_prepass_encodes_run_on_the_prepass_pool() {
    // The prepass pool is a process-global `OnceLock`; a fresh process keeps
    // other tests' pool initialization and thread-name state from leaking into
    // this assertion.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(hf_prepass_encodes_run_on_the_prepass_pool)
        ),
        &[("RAYON_NUM_THREADS", Some("1"))],
    ) {
        return;
    }

    // Guard the guard: if this test body itself ran on a prepass worker, the
    // thread-name predicate would hold without pinning anything about where the
    // composer sent its encodes.
    assert!(
        !is_prepass_thread(std::thread::current().name()),
        "the test body must not run on a prepass worker, or the placement \
         predicate is vacuous"
    );

    // The instruction prepass gates on the corpus's *total prompt bytes*, not on
    // its row count, and it never runs for a corpus with a media column: that
    // turn is built by `compose_media_turn` on the serial pass, which owns the
    // only encode. A fixture that configured `image_column`, or that carried
    // only a few dozen bytes per prompt, would stay serial by design and fail
    // this assertion for the wrong reason.
    const PROMPT_BYTES: usize = 2 * 1024;
    let tokenizer = ThreadRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("prompt_column".into(), json!("prompt"));
    let instruction_rows: Vec<Value> = (0..PARALLEL_PREPASS_MIN_ROWS)
        .map(|index| {
            json!({
                "prompt": format!("prompt number {index} {}", "p".repeat(PROMPT_BYTES)),
            })
        })
        .collect();
    let dataset = build_with_config(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        Value::Array(instruction_rows),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), PARALLEL_PREPASS_MIN_ROWS);
    assert_encodes_ran_on_the_prepass_pool(&tokenizer, PARALLEL_PREPASS_MIN_ROWS, "hf_instruction");

    let tokenizer = ThreadRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    let conversation_rows: Vec<Value> = (0..PARALLEL_PREPASS_MIN_ROWS)
        .map(|index| {
            json!({
                "messages": [
                    {"role": "user", "content": format!("question number {index} about several things")},
                    {"role": "assistant", "content": "x"},
                ],
            })
        })
        .collect();
    let dataset = build_with_config(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        Value::Array(conversation_rows),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), PARALLEL_PREPASS_MIN_ROWS);
    assert_encodes_ran_on_the_prepass_pool(
        &tokenizer,
        PARALLEL_PREPASS_MIN_ROWS,
        "hf_conversation single_turn",
    );
}

/// Pins the multi-turn prepass to its own floor: two prompt/completion pairs per
/// row repay the pool's start-up cost at `MULTI_TURN_PREPASS_MIN_ROWS` rows,
/// which is below the shared `PARALLEL_PREPASS_MIN_ROWS`.
///
/// The multi-turn branch needs its own floor: a `MULTI_TURN_PREPASS_MIN_ROWS`-row
/// load that stayed on the calling thread would give up the pool's gain.
#[tokio::test]
async fn multi_turn_prepass_takes_the_pool_below_the_shared_floor() {
    const {
        assert!(
            MULTI_TURN_PREPASS_MIN_ROWS < PARALLEL_PREPASS_MIN_ROWS,
            "this test only means something while the multi-turn floor is the smaller one"
        );
    }
    // The prepass pool is a process-global `OnceLock`; a fresh process keeps
    // other tests' pool initialization and thread-name state from leaking in.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(multi_turn_prepass_takes_the_pool_below_the_shared_floor)
        ),
        &[("RAYON_NUM_THREADS", Some("1"))],
    ) {
        return;
    }
    assert!(
        !is_prepass_thread(std::thread::current().name()),
        "the test body must not run on a prepass worker, or the placement \
         predicate is vacuous"
    );

    let tokenizer = ThreadRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    compose
        .format_options
        .insert("multi_turn".into(), json!(true));
    let rows: Vec<Value> = (0..MULTI_TURN_PREPASS_MIN_ROWS)
        .map(|index| {
            json!({
                "messages": [
                    {"role": "user", "content": format!("first question {index}")},
                    {"role": "assistant", "content": format!("first answer {index}")},
                    {"role": "user", "content": format!("second question {index}")},
                    {"role": "assistant", "content": format!("second answer {index}")},
                ],
            })
        })
        .collect();
    let dataset = build_with_config(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        Value::Array(rows),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), MULTI_TURN_PREPASS_MIN_ROWS);
    assert_encodes_ran_on_the_prepass_pool(
        &tokenizer,
        4 * MULTI_TURN_PREPASS_MIN_ROWS,
        "hf_conversation multi_turn",
    );
}

#[tokio::test]
async fn hf_and_mt_bench_report_missing_required_columns() {
    let mut hf_options = Map::new();
    hf_options.insert("prompt_column".into(), Value::String("prompt".into()));
    let hf_error = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"wrong":"value"}]),
        hf_options,
    )
    .await
    .unwrap_err();
    assert!(hf_error.to_string().contains("prompt column"));

    let mt_error = build(
        Arc::new(MtBenchDatasetLoader),
        Arc::new(MtBenchComposer),
        json!([{"wrong":[]}]),
        Map::new(),
    )
    .await
    .unwrap_err();
    assert!(mt_error.to_string().contains("MT-Bench prompt column"));
}

#[tokio::test]
async fn hf_decoded_image_audio_and_video_values_are_inlined_at_compose_time() {
    let image = image::DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
        2,
        1,
        image::Rgb([10, 20, 30]),
    ));
    let mut png = Cursor::new(Vec::new());
    image.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let png = png.into_inner();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    options.insert("audio_column".into(), Value::String("audio".into()));
    options.insert("video_column".into(), Value::String("video".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{
            "prompt":"describe the media",
            "image":{"bytes":STANDARD.encode(&png),"path":"pixel.png"},
            "audio":{"array":[0.0,0.5,-0.5],"sampling_rate":8000},
            "video":{"bytes":STANDARD.encode([1_u8,2,3,4]),"path":"clip.webm"}
        }]),
        options,
    )
    .await
    .unwrap();
    let turn = &dataset.conversations()[0].turns[0];
    assert_eq!(turn.content.len(), 4);
    let image = content_bytes(&dataset, turn, MediaKind::Image);
    // HF image cells normalize to JPEG even when the source is PNG.
    let payload = image.strip_prefix(b"data:image/jpeg;base64,").unwrap();
    let payload = STANDARD.decode(payload).unwrap();
    assert_ne!(payload, png);
    aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
    let audio = content_bytes(&dataset, turn, MediaKind::Audio);
    let wav = STANDARD
        .decode(
            std::str::from_utf8(audio)
                .unwrap()
                .split_once(',')
                .unwrap()
                .1,
        )
        .unwrap();
    assert!(wav.starts_with(b"RIFF"));
    let video = content_bytes(&dataset, turn, MediaKind::Video);
    assert!(video.starts_with(b"data:video/webm;base64,"));
}

#[tokio::test]
async fn hf_png_and_jpeg_bytes_normalize_to_rgb_jpeg() {
    let rgba = image::DynamicImage::ImageRgba8(image::ImageBuffer::from_pixel(
        2,
        1,
        image::Rgba([10, 20, 30, 64]),
    ));
    let mut png = Cursor::new(Vec::new());
    rgba.write_to(&mut png, image::ImageFormat::Png).unwrap();
    let png = png.into_inner();

    let mut jpeg = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(2, 1, image::Rgb([7, 8, 9])))
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .unwrap();
    let jpeg = jpeg.into_inner();

    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([
            {"prompt":"describe the alpha pixel","image":{"bytes":STANDARD.encode(&png),"path":"alpha.png"}},
            {"prompt":"describe the jpeg pixel","image":{"bytes":STANDARD.encode(&jpeg),"path":"pixel.jpeg"}}
        ]),
        options,
    )
    .await
    .unwrap();
    let conversations = dataset.conversations();
    assert_eq!(conversations.len(), 2);
    for (index, source) in [&png, &jpeg].into_iter().enumerate() {
        let content = content_bytes(&dataset, &conversations[index].turns[0], MediaKind::Image);
        let payload = content.strip_prefix(b"data:image/jpeg;base64,").unwrap();
        let payload = STANDARD.decode(payload).unwrap();
        assert_ne!(&payload, source);
        aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
        assert_eq!(
            image::load_from_memory(&payload).unwrap().color(),
            image::ColorType::Rgb8
        );
    }
}

#[tokio::test]
async fn hf_mpo_bytes_compose_into_a_primary_frame_only_chat_body() {
    use crate::dataset::request::ConversationSession;

    let mpo = aiperf_test_support::media::two_frame_mpo();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = Arc::new(
        build(
            Arc::new(HfInstructionDatasetLoader),
            Arc::new(HfInstructionComposer),
            json!([{
                "prompt":"describe the primary frame",
                "image":{"bytes":STANDARD.encode(&mpo),"path":"photo.mpo"}
            }]),
            options,
        )
        .await
        .unwrap(),
    );
    let session_id = dataset.conversations()[0].session_id.clone();
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap(),
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap();
    let mut session = ConversationSession::new(dataset, session_id).unwrap();
    session.advance_to(0).unwrap();
    let wire = session
        .materialize_authored_input_prepared(endpoint.as_ref(), "model")
        .unwrap()
        .to_wire()
        .unwrap();
    let payload: Value = serde_json::from_slice(&wire).unwrap();
    let data_url = payload["messages"][0]["content"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|part| part["image_url"]["url"].as_str())
        .expect("chat body must include the composed image");
    let encoded = data_url
        .strip_prefix("data:image/jpeg;base64,")
        .expect("MPO must be emitted as a JPEG data URL");
    let decoded = STANDARD.decode(encoded).unwrap();
    aiperf_test_support::media::assert_single_frame_primary_jpeg(&decoded);
}

#[tokio::test]
async fn hf_gif_bytes_reencode_to_jpeg_in_endpoint_request_bodies() {
    use crate::dataset::request::ConversationSession;

    // Chat nests image_url.url, Responses uses input_image, and Messages splits
    // the data URL into media_type + base64 data. All must contain the JPEG
    // re-encode of the non-PNG/JPEG source, not its original GIF bytes.
    let gif = STANDARD
        .decode(aiperf_test_support::media::PIL_SOURCE_GIF_BASE64)
        .unwrap();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = Arc::new(
        build(
            Arc::new(HfInstructionDatasetLoader),
            Arc::new(HfInstructionComposer),
            json!([{"prompt":"describe the pixel","image":{"bytes":STANDARD.encode(&gif),"path":"pixel.gif"}}]),
            options,
        )
        .await
        .unwrap(),
    );
    let data_url = std::str::from_utf8(content_bytes(
        &dataset,
        &dataset.conversations()[0].turns[0],
        MediaKind::Image,
    ))
    .unwrap()
    .to_string();
    let jpeg = data_url
        .strip_prefix("data:image/jpeg;base64,")
        .expect("HF image cells always become JPEG");
    let jpeg = STANDARD.decode(jpeg).unwrap();
    assert_ne!(jpeg, gif);
    aiperf_test_support::media::assert_pil_jpeg_settings(&jpeg);
    let data_url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&jpeg));

    let session_id = dataset.conversations()[0].session_id.clone();
    for (endpoint_id, expected_part) in [
        (
            "chat",
            json!({"type":"image_url","image_url":{"url":&data_url}}),
        ),
        (
            "responses",
            json!({"type":"input_image","image_url":&data_url}),
        ),
        (
            "messages",
            json!({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":STANDARD.encode(&jpeg)}}),
        ),
    ] {
        let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &aiperf_core::registry::registry_id::RegistryId::new(endpoint_id).unwrap(),
                aiperf_core::endpoints::RawEndpointConfig::default(),
            )
            .unwrap();
        let mut session = ConversationSession::new(dataset.clone(), session_id.clone()).unwrap();
        session.advance_to(0).unwrap();
        let wire = session
            .materialize_authored_input_prepared(endpoint.as_ref(), "model")
            .unwrap()
            .to_wire()
            .unwrap();
        let payload: Value = serde_json::from_slice(&wire).unwrap();
        let container = if endpoint_id == "responses" {
            &payload["input"]
        } else {
            &payload["messages"]
        };
        let parts = container[0]["content"].as_array().unwrap();
        assert!(
            parts.contains(&expected_part),
            "{endpoint_id}: request body must contain the GIF-to-JPEG payload: {payload}"
        );
    }
}

#[tokio::test]
async fn hf_bmp_and_webp_bytes_reencode_to_jpeg() {
    for (extension, encoded) in [
        ("bmp", aiperf_test_support::media::PIL_SOURCE_BMP_BASE64),
        // Pillow 13 lossless and lossy WebP fixtures.
        (
            "webp",
            aiperf_test_support::media::PIL_SOURCE_LOSSLESS_WEBP_BASE64,
        ),
        (
            "webp",
            "UklGRigAAABXRUJQVlA4IBwAAABQAQCdASoEAAQAAUAmJaQABDOAAP783oWlmAAA",
        ),
    ] {
        let source = STANDARD.decode(encoded).unwrap();
        let mut options = Map::new();
        options.insert("prompt_column".into(), Value::String("prompt".into()));
        options.insert("image_column".into(), Value::String("image".into()));
        let dataset = build(
            Arc::new(HfInstructionDatasetLoader),
            Arc::new(HfInstructionComposer),
            json!([{"prompt":"describe this","image":{"bytes":STANDARD.encode(&source),"path":format!("pixel.{extension}")}}]),
            options,
        )
        .await
        .unwrap();
        let image = content_bytes(
            &dataset,
            &dataset.conversations()[0].turns[0],
            MediaKind::Image,
        );
        let payload = image
            .strip_prefix(b"data:image/jpeg;base64,")
            .unwrap_or_else(|| panic!("{extension} must become a JPEG data URL"));
        let payload = STANDARD.decode(payload).unwrap();
        assert_ne!(payload, source);
        aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
    }
}

#[tokio::test]
async fn hf_16bit_grayscale_png_clips_to_rgb_like_pillow() {
    // Pillow 13 mode-I;16 source with every sample set to 40000. Its RGB
    // conversion clips to white; generic u16-to-u8 rescaling would darken it.
    let source = STANDARD
        .decode("iVBORw0KGgoAAAANSUhEUgAAAAQAAAAEEAAAAADcCh3hAAAAFklEQVR4nGOc48DAwMDAwMDEwICLAQAeiADkcNCv0QAAAABJRU5ErkJggg==")
        .unwrap();
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"prompt":"describe this","image":{"bytes":STANDARD.encode(&source),"path":"gray16.png"}}]),
        options,
    )
    .await
    .unwrap();
    let image = content_bytes(
        &dataset,
        &dataset.conversations()[0].turns[0],
        MediaKind::Image,
    );
    let payload = image
        .strip_prefix(b"data:image/jpeg;base64,")
        .expect("16-bit grayscale HF input must become JPEG");
    let payload = STANDARD.decode(payload).unwrap();
    aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
    let decoded = image::load_from_memory_with_format(&payload, image::ImageFormat::Jpeg)
        .unwrap()
        .to_rgb8();
    assert!(
        decoded
            .pixels()
            .all(|pixel| pixel.0.into_iter().all(|channel| channel >= 240)),
        "Pillow clips 40000 to 255 rather than rescaling it to 156"
    );
}

#[tokio::test]
async fn hf_image_bytes_reject_undecodable_formats() {
    let mut options = Map::new();
    options.insert("prompt_column".into(), Value::String("prompt".into()));
    options.insert("image_column".into(), Value::String("image".into()));

    // Not an image at all: format sniffing fails closed.
    let error = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"prompt":"describe this","image":{"bytes":STANDARD.encode(b"not an image"),"path":"pixel.png"}}]),
        options.clone(),
    )
    .await
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid Hugging Face image bytes"),
        "{error}"
    );

    // A recognized container with invalid contents is also rejected.
    let error = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"prompt":"describe this","image":{"bytes":STANDARD.encode(b"GIF89a not really a gif"),"path":"pixel.gif"}}]),
        options.clone(),
    )
    .await
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid Hugging Face image bytes"),
        "{error}"
    );

    // A truncated PNG passes the magic-byte sniff but fails the full decode.
    let error = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"prompt":"describe this","image":{"bytes":STANDARD.encode(b"\x89PNG\r\n\x1a\n truncated"),"path":"pixel.png"}}]),
        options,
    )
    .await
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid Hugging Face image bytes"),
        "{error}"
    );
}

/// Falsy HF bytes cells compose text-only, including decode=False's real
/// bytes+path shape. Neither a missing path nor an existing unrelated file
/// may be interpreted as that cell's media. Truthy corrupt bytes still fail
/// closed in hf_image_bytes_reject_undecodable_formats.
#[tokio::test]
async fn hf_falsy_bytes_never_resolve_sibling_references() {
    let root = tempfile::tempdir().unwrap();
    let existing = root.path().join("unrelated-local-media.bin");
    std::fs::write(&existing, b"not this dataset's media").unwrap();
    let references = [
        json!({}),
        json!({"path": root.path().join("absent-media.bin").to_str().unwrap()}),
        json!({"path": existing.to_str().unwrap()}),
        json!({"src": "https://example.invalid/media"}),
    ];
    let mut options = Map::new();
    for column in ["prompt", "image", "audio", "video"] {
        options.insert(format!("{column}_column"), json!(column));
    }
    for bytes in [
        json!(""),
        json!([]),
        json!({}),
        json!(false),
        json!(0),
        Value::Null,
    ] {
        for reference in &references {
            let mut media = reference.clone();
            media["bytes"] = bytes.clone();
            let dataset = build(
                Arc::new(HfInstructionDatasetLoader),
                Arc::new(HfInstructionComposer),
                json!([{"prompt": "describe this", "image": media, "audio": media, "video": media}]),
                options.clone(),
            )
            .await
            .unwrap_or_else(|error| panic!("{bytes} beside {reference}: {error}"));
            assert_eq!(dataset.conversations().len(), 1);
            let turn = &dataset.conversations()[0].turns[0];
            assert!(
                turn.content
                    .iter()
                    .all(|group| group.kind == MediaKind::Text),
                "falsy bytes must not attach local or remote media: {bytes} beside {reference}"
            );
            assert_eq!(text_bytes(&dataset, turn), b"describe this");
        }
    }
}

/// src/url/path dictionaries with no bytes key retain the recorded native
/// reference extension. This is not an oracle-parity assertion.
#[tokio::test]
async fn hf_reference_only_dictionaries_retain_the_native_extension() {
    let mut options = Map::new();
    options.insert("prompt_column".into(), json!("prompt"));
    options.insert("image_column".into(), json!("image"));
    let reference = "https://example.invalid/i.png";
    for field in ["src", "url", "path"] {
        let mut media = Map::new();
        media.insert(field.to_owned(), json!(reference));
        let dataset = build(
            Arc::new(HfInstructionDatasetLoader),
            Arc::new(HfInstructionComposer),
            json!([{"prompt": "describe this", "image": media}]),
            options.clone(),
        )
        .await
        .unwrap();
        let turn = &dataset.conversations()[0].turns[0];
        assert_eq!(
            content_bytes(&dataset, turn, MediaKind::Image),
            reference.as_bytes()
        );
    }
}

/// An array of media cells keeps the truthy and reference-only elements in
/// order and drops each falsy-bytes element, even one beside an existing file.
#[tokio::test]
async fn hf_media_array_drops_only_the_falsy_bytes_elements() {
    let root = tempfile::tempdir().unwrap();
    let existing = root.path().join("unrelated-local-media.bin");
    std::fs::write(&existing, b"not this dataset's media").unwrap();
    let mut options = Map::new();
    options.insert("prompt_column".into(), json!("prompt"));
    options.insert("image_column".into(), json!("image"));
    let dataset = build(
        Arc::new(HfInstructionDatasetLoader),
        Arc::new(HfInstructionComposer),
        json!([{"prompt": "describe these", "image": [
            {"bytes": "", "path": existing.to_str().unwrap()},
            {"src": "https://example.invalid/first.png"},
            {"bytes": null, "url": "https://example.invalid/dropped.png"},
            "https://example.invalid/second.png"
        ]}]),
        options,
    )
    .await
    .unwrap();
    let turn = &dataset.conversations()[0].turns[0];
    let images: Vec<&[u8]> = turn
        .content
        .iter()
        .filter(|group| group.kind == MediaKind::Image)
        .flat_map(|group| group.handles.iter())
        .map(|handle| {
            let node = dataset.segments().node(*handle).unwrap();
            dataset.segments().bytes(node.bytes.unwrap()).unwrap()
        })
        .collect();
    assert_eq!(
        images,
        [
            b"https://example.invalid/first.png".as_slice(),
            b"https://example.invalid/second.png".as_slice()
        ]
    );
}

/// `hf_conversation` reads the first-turn image through the same helper, so a
/// falsy-bytes image cell leaves the turn text-only instead of failing the row.
#[tokio::test]
async fn hf_conversation_first_image_with_falsy_bytes_is_text_only() {
    let root = tempfile::tempdir().unwrap();
    let existing = root.path().join("unrelated-local-media.bin");
    std::fs::write(&existing, b"not this dataset's media").unwrap();
    let mut options = Map::new();
    options.insert("conversation_column".into(), json!("messages"));
    options.insert("image_column".into(), json!("image"));
    for bytes in [json!(""), Value::Null, json!({})] {
        let dataset = build(
            Arc::new(HfConversationDatasetLoader),
            Arc::new(HfConversationComposer),
            json!([{
                "messages": [{"role": "user", "content": "what is shown"}],
                "image": {"bytes": bytes, "path": existing.to_str().unwrap()}
            }]),
            options.clone(),
        )
        .await
        .unwrap_or_else(|error| panic!("{bytes}: {error}"));
        assert_eq!(dataset.conversations().len(), 1);
        let turn = &dataset.conversations()[0].turns[0];
        assert!(
            turn.content
                .iter()
                .all(|group| group.kind == MediaKind::Text),
            "{bytes}"
        );
        assert_eq!(text_bytes(&dataset, turn), b"what is shown");
    }
}

/// `MmvuComposer` requires video content, so a row whose only video cell has
/// falsy bytes is skipped (not composed text-only), whatever its siblings are.
#[tokio::test]
async fn mmvu_skips_rows_whose_video_bytes_are_falsy() {
    let root = tempfile::tempdir().unwrap();
    let existing = root.path().join("unrelated-local-media.bin");
    std::fs::write(&existing, b"not this dataset's media").unwrap();
    let dataset = build(
        Arc::new(MmvuDatasetLoader),
        Arc::new(MmvuComposer),
        json!([
            {"question":"empty string","choices":{"A":"x"},
             "video":{"bytes":"","path":existing.to_str().unwrap()}},
            {"question":"null bytes","choices":{"A":"x"},
             "video":{"bytes":null,"url":"https://example.com/dropped.mp4"}},
            {"question":"empty array","choices":{"A":"x"},"video":{"bytes":[]}},
            {"question":"kept","choices":{"A":"x"},
             "video":{"url":"https://example.com/kept.mp4"}}
        ]),
        Map::new(),
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
    let turn = &dataset.conversations()[0].turns[0];
    assert_eq!(
        content_bytes(&dataset, turn, MediaKind::Video),
        b"https://example.com/kept.mp4"
    );
}

#[tokio::test]
async fn hf_conversation_multiturn_validates_pairs_and_keeps_completion_lengths() {
    let mut options = Map::new();
    options.insert(
        "conversation_column".into(),
        Value::String("messages".into()),
    );
    options.insert("multi_turn".into(), Value::Bool(true));
    options.insert("min_sequence_tokens".into(), Value::from(1));
    let tokenizer = TiktokenTokenizer::builtin();
    let first_completion = "first authored answer";
    let second_completion = "second authored answer with detail";
    let dataset = build(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([{"messages":[
            {"role":"user","content":"first question"},
            {"role":"assistant","content":first_completion},
            {"role":"user","content":"second question"},
            {"role":"assistant","content":second_completion}
        ]}]),
        options,
    )
    .await
    .unwrap();
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns.len(), 2);
    assert_eq!(
        turns[0].max_tokens,
        Some(tokenizer.count(first_completion).unwrap() as u32)
    );
    assert_eq!(
        turns[1].max_tokens,
        Some(tokenizer.count(second_completion).unwrap() as u32)
    );
}

#[tokio::test]
async fn hf_conversation_single_turn_prepass_keeps_row_order_and_token_counts() {
    // The single-turn arm measures each row's first user message on the
    // bounded prepass pool and hands the count to the serial intern pass. That
    // must not reorder rows, drop a row the serial path kept, or change any
    // token count: every downstream length and budget is derived from them.
    let mut options = Map::new();
    options.insert(
        "conversation_column".into(),
        Value::String("messages".into()),
    );
    let tokenizer = TiktokenTokenizer::builtin();
    let prompts = ["alpha beta", "gamma delta epsilon", "zeta"];
    let dataset = build(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([
            {"messages":[
                {"role":"user","content":prompts[0]},
                {"role":"assistant","content":"first answer"}
            ]},
            // A row without the conversation column is skipped by both the
            // prepass and the serial pass; it must not shift the survivors.
            {"other":"column"},
            {"messages":[
                {"role":"user","content":prompts[1]},
                {"role":"assistant","content":"second answer"}
            ]},
            {"messages":[
                {"role":"user","content":prompts[2]},
                {"role":"assistant","content":"third answer"}
            ]}
        ]),
        options,
    )
    .await
    .unwrap();

    let conversations = dataset.conversations();
    assert_eq!(conversations.len(), prompts.len(), "row order and count");
    for (conversation, prompt) in conversations.iter().zip(prompts) {
        assert_eq!(conversation.turns.len(), 1);
        let turn = &conversation.turns[0];
        let expected = tokenizer.count(prompt).unwrap() as u64;
        assert_eq!(turn.input_tokens, Some(expected), "prompt {prompt:?}");
        let handle = turn.content[0].handles[0];
        let node = dataset.segments().node(handle).unwrap();
        assert_eq!(
            dataset.segments().bytes(node.bytes.unwrap()).unwrap(),
            prompt.as_bytes(),
            "interned text follows row order"
        );
    }
}

#[test]
fn hf_pair_collectors_share_role_selection_without_an_intermediate_owned_buffer() {
    for messages in [
        json!([
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"}
        ]),
        json!([
            {"from": "human", "content": "question"},
            {"from": "gpt", "content": "answer"}
        ]),
    ] {
        let normalized = super::support::normalize_hf_messages(messages.as_array().unwrap());
        let owned = super::support::hf_message_pairs(&normalized, "content");
        let borrowed = super::support::hf_message_pairs_borrowed(&normalized, "content");
        assert_eq!(owned, vec![("question".to_owned(), "answer".to_owned())]);
        assert_eq!(
            owned,
            borrowed
                .into_iter()
                .map(|(prompt, completion)| (prompt.into_owned(), completion.into_owned()))
                .collect::<Vec<_>>()
        );
    }
}

/// The auto-detected `hf` prepass must state its corpus total to the tokenizer
/// before the first encode.
///
/// A single `aiperf profile` build is always cold — `warm_encode_path` runs only
/// after it — so without this call every prompt of the only build encodes on a
/// backend's unprepared path. Reverting the call records no width at all, so
/// this assertion fails on the revert rather than passing vacuously.
#[tokio::test]
async fn hf_auto_prepass_states_the_corpus_total_before_encoding() {
    let long = prompt_above_serial_prepare_bound();
    let completion = "short answer";
    let expected_total = long.len() + completion.len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = hf_auto_options(json!({
        "max_prompt_tokens": 1_000_000,
        "max_total_tokens": 2_000_000,
    }));
    let dataset = build_with_config(
        Arc::new(HfAutoDatasetLoader::default()),
        Arc::new(HfAutoComposer),
        json!([{"prompt": long.clone(), "completion": completion}]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    let events = tokenizer.events();
    assert_eq!(
        events.first(),
        Some(&PrepareEvent::Prepare(expected_total)),
        "the corpus total must be stated before the first encode"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, PrepareEvent::Prepare(_)))
            .count(),
        1,
        "the corpus total is stated exactly once"
    );
    assert_eq!(
        tokenizer.widths(),
        vec![1],
        "a single-row load states its serial width to the seam"
    );

    // Byte identity: the prompt's count and interned bytes are the ones a direct
    // encode of the same text produces.
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].input_tokens, Some(word_tokens(&long).len() as u64));
    let node = dataset
        .segments()
        .node(turns[0].content[0].handles[0])
        .unwrap();
    assert_eq!(
        dataset.segments().bytes(node.bytes.unwrap()).unwrap(),
        long.as_bytes()
    );
}

#[tokio::test]
async fn hf_auto_joined_sizing_counts_utf8_and_separators_without_changing_prompts() {
    let long = prompt_above_serial_prepare_bound();
    let expected_prompts = [
        format!("{long}\n\nquestion é"),
        "\n\ntail".into(),
        "solo".into(),
    ];
    let expected_total = expected_prompts.iter().map(String::len).sum::<usize>() + "answer".len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    // The short prompts below are one token each, so admit them explicitly: the
    // default floor is four and would drop two of the three expected survivors.
    compose.format_options = hf_auto_options(json!({
        "min_sequence_tokens": 1,
        "max_prompt_tokens": 1_000_000,
        "max_total_tokens": 2_000_000,
    }));
    let dataset = build_with_config(
        Arc::new(HfAutoDatasetLoader::default()),
        Arc::new(HfAutoComposer),
        json!([
            {"context": long, "input": "question é", "answer": "answer"},
            {"context": "", "input": "tail", "answer": ""},
            {"input": "solo"},
            {"unrelated": 1}
        ]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(tokenizer.prepares(), vec![expected_total]);
    assert_eq!(dataset.conversations().len(), expected_prompts.len());
    for (conversation, prompt) in dataset.conversations().iter().zip(expected_prompts) {
        let node = dataset
            .segments()
            .node(conversation.turns[0].content[0].handles[0])
            .unwrap();
        assert_eq!(
            dataset.segments().bytes(node.bytes.unwrap()).unwrap(),
            prompt.as_bytes()
        );
    }
}

/// The single-turn conversation prepass must state its corpus total before the
/// first encode, exactly as the auto-detected arm does.
#[tokio::test]
async fn hf_conversation_single_turn_prepass_states_the_corpus_total_before_encoding() {
    let long = prompt_above_serial_prepare_bound();
    // The conversation extraction normalizes each message text (marker strip and
    // trim), so the stated total is the trimmed prompt's size.
    let expected_total = long.trim().len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    compose
        .format_options
        .insert("max_prompt_tokens".into(), json!(1_000_000));
    compose
        .format_options
        .insert("max_total_tokens".into(), json!(2_000_000));
    let dataset = build_with_config(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([{"messages":[
            {"role":"user","content": long.clone()},
            {"role":"assistant","content":"answer"}
        ]}]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    let events = tokenizer.events();
    assert_eq!(
        events.first(),
        Some(&PrepareEvent::Prepare(expected_total)),
        "the corpus total must be stated before the first encode"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, PrepareEvent::Prepare(_)))
            .count(),
        1,
        "the corpus total is stated exactly once"
    );
    assert_eq!(
        tokenizer.widths(),
        vec![1],
        "a single-row load states its serial width to the seam"
    );
    assert_eq!(
        tokenizer.encode_count(),
        1,
        "the single-turn prepass encodes the first user message once"
    );

    // Byte identity: the row's count is the direct encode's count.
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].input_tokens, Some(word_tokens(&long).len() as u64));
}

#[tokio::test]
async fn disabling_single_turn_fanout_keeps_serial_corpus_publication() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::disabling_single_turn_fanout_keeps_serial_corpus_publication"
        ),
        &[("AIPERF_HFCONV_SINGLE_TURN_PREPASS", Some("0"))],
    ) {
        return;
    }
    let prompt = prompt_above_serial_prepare_bound();
    let total = prompt.trim().len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = json!({
        "conversation_column": "messages",
        "max_prompt_tokens": 1_000_000,
        "max_total_tokens": 2_000_000
    })
    .as_object()
    .unwrap()
    .clone();
    let dataset = build_with_config(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([{"messages": [{"role": "user", "content": prompt}]}]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();
    assert_eq!(
        tokenizer.events().first(),
        Some(&PrepareEvent::Prepare(total))
    );
    assert_eq!(tokenizer.widths(), vec![1]);
    assert_eq!(tokenizer.encode_count(), 1);
    assert_eq!(dataset.conversations().len(), 1);
}

/// The multi-turn conversation prepass encodes every adjacent prompt/completion
/// pair, so its stated total must cover all of them, not just the prompts.
#[tokio::test]
async fn hf_conversation_multi_turn_prepass_states_the_corpus_total_before_encoding() {
    let long = prompt_above_serial_prepare_bound();
    let first_completion = "first answer";
    let second_prompt = "second question";
    let second_completion = "second answer";
    let expected_total =
        long.trim().len() + first_completion.len() + second_prompt.len() + second_completion.len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    compose
        .format_options
        .insert("multi_turn".into(), json!(true));
    compose
        .format_options
        .insert("min_sequence_tokens".into(), json!(1));
    compose
        .format_options
        .insert("max_prompt_tokens".into(), json!(1_000_000));
    compose
        .format_options
        .insert("max_total_tokens".into(), json!(2_000_000));
    let dataset = build_with_config(
        Arc::new(HfConversationDatasetLoader),
        Arc::new(HfConversationComposer),
        json!([{"messages":[
            {"role":"user","content": long.clone()},
            {"role":"assistant","content": first_completion},
            {"role":"user","content": second_prompt},
            {"role":"assistant","content": second_completion}
        ]}]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    let events = tokenizer.events();
    assert_eq!(
        events.first(),
        Some(&PrepareEvent::Prepare(expected_total)),
        "the corpus total must cover both pairs and precede the first encode"
    );
    assert_eq!(
        tokenizer.widths(),
        vec![1],
        "a single-row load states its serial width to the seam"
    );
    assert_eq!(
        tokenizer.encode_count(),
        4,
        "two pairs encode two texts each"
    );

    // Byte identity: each turn carries the direct encode's count for its own
    // prompt and completion.
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].input_tokens, Some(word_tokens(&long).len() as u64));
    assert_eq!(
        turns[0].max_tokens,
        Some(word_tokens(first_completion).len() as u32)
    );
    assert_eq!(
        turns[1].input_tokens,
        Some(word_tokens(second_prompt).len() as u64)
    );
    assert_eq!(
        turns[1].max_tokens,
        Some(word_tokens(second_completion).len() as u32)
    );
}

#[tokio::test]
async fn mt_bench_keeps_every_prompt_as_an_ordered_turn() {
    let dataset = build(
        Arc::new(MtBenchDatasetLoader),
        Arc::new(MtBenchComposer),
        json!([
            {"prompt":["first user turn", "second user turn"]},
            {"prompt":[]}
        ]),
        Map::new(),
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns.len(), 2);
    let first = turns[0].content[0].handles[0];
    let second = turns[1].content[0].handles[0];
    for (handle, expected) in [
        (first, b"first user turn".as_slice()),
        (second, b"second user turn".as_slice()),
    ] {
        let node = dataset.segments().node(handle).unwrap();
        assert_eq!(node.role(), Some("user"));
        assert_eq!(
            dataset.segments().bytes(node.bytes.unwrap()).unwrap(),
            expected
        );
    }
}

/// The parallel prepass must dedup exactly like the serial one.
///
/// Rows at or above `PARALLEL_PREPASS_MIN_ROWS` compute each turn's dedup
/// fingerprint on the worker pool and intern with it, so a fingerprint that did
/// not match the node's own metadata and bytes would silently stop deduplicating
/// repeated prompts. One hundred and thirty identical rows must therefore all
/// point at one text node per turn.
#[tokio::test]
async fn mt_bench_parallel_prepass_dedups_repeated_prompts_to_one_node() {
    let rows: Vec<Value> = (0..130)
        .map(|_| json!({"prompt": ["the same prompt", "the same follow-up"]}))
        .collect();
    let dataset = build(
        Arc::new(MtBenchDatasetLoader),
        Arc::new(MtBenchComposer),
        Value::Array(rows),
        Map::new(),
    )
    .await
    .unwrap();
    assert_eq!(
        dataset.conversations().len(),
        130,
        "every row must compose one conversation"
    );
    let first = dataset.conversations()[0].turns[0].content[0].handles[0];
    let second = dataset.conversations()[0].turns[1].content[0].handles[0];
    assert_ne!(first, second, "distinct turns are distinct nodes");
    for conversation in dataset.conversations() {
        assert_eq!(conversation.turns.len(), 2);
        assert_eq!(
            conversation.turns[0].content[0].handles[0], first,
            "a repeated prompt must dedup to the first row's node"
        );
        assert_eq!(
            conversation.turns[1].content[0].handles[0], second,
            "a repeated follow-up must dedup to the first row's node"
        );
    }
}

/// A prompt long enough that a serial prepass (fewer than
/// `PARALLEL_PREPASS_MIN_ROWS` rows) clears the seam's serial prepare bound.
///
/// The seam's serial bound is `SEAM_AMORTIZE_BYTES` = 512 KiB; this is 700,000
/// bytes before trimming.
fn prompt_above_serial_prepare_bound() -> String {
    "word ".repeat(140_000)
}

#[tokio::test]
async fn prompt_list_prepass_states_the_encoded_batch_total_before_encoding() {
    // MT-Bench composes every prompt turn. The whitespace-only turn and the
    // empty array contribute nothing to the total and produce no encode, so
    // the stated total is the batch's own size rather than an upper bound.
    let long = prompt_above_serial_prepare_bound();
    let expected_total = long.trim().len() + "second user turn".len() + "third".len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    build_with_config(
        Arc::new(MtBenchDatasetLoader),
        Arc::new(MtBenchComposer),
        json!([
            {"prompt":[long, "   "]},
            {"prompt":[]},
            {"prompt":["second user turn"]},
            {"prompt":["third"]}
        ]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    let events = tokenizer.events();
    assert_eq!(
        events.first(),
        Some(&PrepareEvent::Prepare(expected_total)),
        "the batch total must be stated before the first encode"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, PrepareEvent::Prepare(_)))
            .count(),
        1,
        "the batch total is stated exactly once"
    );
    assert_eq!(
        tokenizer.encode_count(),
        3,
        "the whitespace-only and empty turns are not encoded"
    );
    assert_eq!(
        tokenizer.widths(),
        vec![1],
        "a short load states its serial width to the seam"
    );
}

#[tokio::test]
async fn prompt_list_prepass_follows_the_first_turn_selection_for_spec_bench() {
    // Spec-Bench defaults to the first turn only, so the stated total is the
    // first turn's bytes and only that turn is encoded.
    let long = prompt_above_serial_prepare_bound();
    let expected_total = long.trim().len();
    let tokenizer = PrepareRecordingTokenizer::new();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    build_with_config(
        Arc::new(SpecBenchDatasetLoader),
        Arc::new(SpecBenchComposer),
        json!([{"turns":[long, "second", "third"]}]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    assert_eq!(tokenizer.prepares(), vec![expected_total]);
    assert_eq!(tokenizer.encode_count(), 1);
    assert_eq!(
        tokenizer.widths(),
        vec![1],
        "a single-row load states its serial width to the seam"
    );
}

#[tokio::test]
async fn prompt_list_prepass_states_the_typed_spec_bench_batch_total() {
    // A local JSONL corpus takes the typed channel, which keeps no `Value`
    // tree. The seam must still receive the batch's real size; reading the
    // column out of `row.value` states zero and silently withholds a cold
    // corpus from the backend's prepared encode path. The in-memory JSON
    // source used by the sibling test above takes the generic path, so only a
    // file source exercises this.
    let long = prompt_above_serial_prepare_bound();
    let expected_total = long.trim().len();
    let line = serde_json::to_string(&json!({"turns": [long.trim(), "second"]})).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("spec_bench.jsonl");
    std::fs::write(&path, format!("{line}\n")).unwrap();

    let rows = SpecBenchDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await
        .unwrap();
    assert!(
        rows.iter().all(|row| row.typed.is_some()),
        "the corpus must take the typed channel for this test to mean anything"
    );

    let tokenizer = PrepareRecordingTokenizer::new();
    build_from_path_with_tokenizer(
        Arc::new(SpecBenchDatasetLoader),
        Arc::new(SpecBenchComposer),
        path,
        Map::new(),
        &tokenizer,
    )
    .await
    .unwrap();

    assert_eq!(
        tokenizer.prepares(),
        vec![expected_total],
        "a typed corpus must state its real batch size to the seam"
    );
    assert_eq!(
        tokenizer.encode_count(),
        1,
        "spec_bench defaults to the first turn only"
    );
}

#[tokio::test]
async fn prompt_list_prepass_leaves_a_corpus_below_the_scaled_bound_unprepared() {
    // Below the seam's width-scaled bound the walk cannot repay itself, so the
    // prepass must not publish it.
    let tokenizer = PrepareRecordingTokenizer::new();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    build_with_config(
        Arc::new(MtBenchDatasetLoader),
        Arc::new(MtBenchComposer),
        json!([{"prompt":["first user turn", "second user turn"]}]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    assert!(
        tokenizer.prepares().is_empty(),
        "a corpus below the width-scaled bound must not publish the walk"
    );
    assert_eq!(
        tokenizer.widths(),
        vec![1],
        "a short load states its serial width to the seam"
    );
    assert_eq!(tokenizer.encode_count(), 2);
}

#[tokio::test]
async fn spec_bench_defaults_to_first_turn_and_supports_full_conversations() {
    let source = json!([{"turns":["first", "second", "third"]}]);
    let single = build(
        Arc::new(SpecBenchDatasetLoader),
        Arc::new(SpecBenchComposer),
        source.clone(),
        Map::new(),
    )
    .await
    .unwrap();
    assert_eq!(single.conversations()[0].turns.len(), 1);

    let mut options = Map::new();
    options.insert("multi_turn".into(), Value::Bool(true));
    let multi = build(
        Arc::new(SpecBenchDatasetLoader),
        Arc::new(SpecBenchComposer),
        source,
        options,
    )
    .await
    .unwrap();
    assert_eq!(multi.conversations()[0].turns.len(), 3);
}

#[tokio::test]
async fn mmvu_formats_choices_and_requires_video_content() {
    let dataset = build(
        Arc::new(MmvuDatasetLoader),
        Arc::new(MmvuComposer),
        json!([
            {
                "question":"Which option?",
                "choices":{"A":"alpha", "B":"beta"},
                "video":{"url":"https://example.com/video.mp4"}
            },
            {"question":"no media", "choices":{"A":"skip"}}
        ]),
        Map::new(),
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
    let turn = &dataset.conversations()[0].turns[0];
    assert_eq!(turn.content.len(), 2);
    let store = dataset.segments();
    let text = store.node(turn.content[0].handles[0]).unwrap();
    assert!(matches!(
        text.metadata,
        aiperf_core::segment_store::segment::ContentMetadata::Text { role: "user", .. }
    ));
    assert_eq!(
        store.bytes(text.bytes.unwrap()).unwrap(),
        b"Which option? A.alpha B.beta"
    );
    let video = store.node(turn.content[1].handles[0]).unwrap();
    assert!(matches!(
        video.metadata,
        aiperf_core::segment_store::segment::ContentMetadata::Media {
            kind: MediaKind::Video
        }
    ));
    assert_eq!(
        store.bytes(video.bytes.unwrap()).unwrap(),
        b"https://example.com/video.mp4"
    );
}

#[tokio::test]
async fn mmvu_states_the_pool_width_to_the_prepare_seam() {
    // `MmvuComposer` counts its prompts through `count_texts_in_order`, which
    // reaches the process-wide pool through `TextTokenizer::count_batch`. The
    // seam's preparation is paid once on the calling thread while the
    // unprepared path it replaces is divided across that pool, so the bound
    // scales with the width and stating the serial bound is the wrong
    // question: a cold corpus in `[bound, bound * P)` would pay a full serial
    // preparation to save a fraction of the work the pool divides.
    //
    // Reverting the call site to `prepare_batch` records no width at all —
    // `prepare_batch` routes through `prepare_encode_path`, not
    // `prepare_batch_for` — so this assertion fails on the revert rather than
    // passing vacuously.
    let tokenizer = PrepareRecordingTokenizer::new();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    build_with_config(
        Arc::new(MmvuDatasetLoader),
        Arc::new(MmvuComposer),
        json!([{
            "question":"Which option?",
            "choices":{"A":"alpha"},
            "video":{"url":"https://example.com/video.mp4"}
        }]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    assert_eq!(
        tokenizer.widths(),
        vec![tokenizer.count_batch_parallelism()],
        "the MMVU batch must state the width of the pool `count_batch` fans out \
         over, not the serial bound"
    );
}

#[tokio::test]
async fn speed_bench_preserves_session_roles_and_category_filtering() {
    let id = "0123456789abcdef0123456789abcdef";
    let mut options = Map::new();
    options.insert("category".into(), Value::String("coding".into()));
    let dataset = build(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        json!([
            {
                "question_id":id,
                "category":"coding",
                "messages":[
                    {"role":"user", "content":"write code"},
                    {"role":"assistant", "content":"authored response"}
                ]
            },
            {
                "question_id":"fedcba9876543210fedcba9876543210",
                "category":"math",
                "messages":[{"role":"user", "content":"skip me"}]
            }
        ]),
        options,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
    assert_eq!(dataset.conversations()[0].session_id.as_str(), id);
    let turns = &dataset.conversations()[0].turns;
    assert_eq!(turns.len(), 2);
    assert_eq!(turns[0].role.as_ref().unwrap().as_str(), "user");
    assert_eq!(turns[1].role.as_ref().unwrap().as_str(), "assistant");
}

const SPEED_BENCH_PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";

#[tokio::test]
async fn speed_bench_states_the_prepass_width_to_the_prepare_seam() {
    // The SPEED-Bench prepass fans out over its own bounded pool, so the
    // encode-path preparation must be stated with that pool's width before the
    // first encode. A single `aiperf profile` build is always cold -
    // `warm_encode_path` runs only after it - so without this call every row
    // encodes on a backend's unprepared path, which is the whole corpus on the
    // first and only build of a run.
    //
    // Reverting the call site records no width at all, so this assertion fails
    // on the revert rather than passing vacuously.
    let tokenizer = PrepareRecordingTokenizer::new();
    let rows = speed_bench_rows(vec![
        speed_bench_value(
            "0123456789abcdef0123456789abcdef",
            "coding",
            &["write code"],
        ),
        speed_bench_value("fedcba9876543210fedcba9876543210", "coding", &["more code"]),
    ]);
    let total_bytes = selected_prompt_bytes(&rows, None, true);
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    let cap = prepass_thread_cap(cpus);
    let expected =
        prepass_pool_threads(total_bytes, cap).unwrap_or_else(rayon::current_num_threads);

    let compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    build_with_config(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        json!([
            {
                "question_id":"0123456789abcdef0123456789abcdef",
                "category":"coding",
                "messages":[{"role":"user", "content":"write code"}]
            },
            {
                "question_id":"fedcba9876543210fedcba9876543210",
                "category":"coding",
                "messages":[{"role":"user", "content":"more code"}]
            }
        ]),
        &compose,
        &tokenizer,
    )
    .await
    .unwrap();

    assert_eq!(
        tokenizer.widths(),
        vec![expected],
        "the SPEED-Bench prepass must state its own pool width to the prepare \
         seam, not the serial bound and not the process-wide pool"
    );
}

fn speed_bench_value(question_id: &str, category: &str, contents: &[&str]) -> Value {
    json!({
        "question_id": question_id,
        "category": category,
        "messages": contents
            .iter()
            .map(|content| json!({"role": "user", "content": content}))
            .collect::<Vec<_>>(),
    })
}

fn speed_bench_rows(rows: Vec<Value>) -> Vec<crate::dataset::loader::RawRow> {
    rows.into_iter()
        .enumerate()
        .map(|(index, value)| crate::dataset::loader::RawRow {
            source_scope: None,
            value,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: crate::dataset::loader::RowOrigin::Inline { index },
        })
        .collect()
}

fn speed_bench_file_rows(path: &str, rows: Vec<Value>) -> Vec<crate::dataset::loader::RawRow> {
    rows.into_iter()
        .enumerate()
        .map(|(index, value)| crate::dataset::loader::RawRow {
            source_scope: None,
            value,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: crate::dataset::loader::RowOrigin::FileLine {
                path: std::sync::Arc::from(std::path::Path::new(path)),
                line: index + 1,
            },
        })
        .collect()
}

fn compose_speed_bench(
    rows: Vec<crate::dataset::loader::RawRow>,
    options: Map<String, Value>,
) -> Result<Vec<crate::dataset::model::Conversation>> {
    compose_speed_bench_with(rows, options, false)
}

/// [`compose_speed_bench`] for a load whose rows the registry truncated at the
/// row cap. That flag is the only thing that tells the shortfall report the cap
/// is the cause, so a test emulating the truncated prefix must set it.
fn compose_speed_bench_row_capped(
    rows: Vec<crate::dataset::loader::RawRow>,
    options: Map<String, Value>,
) -> Result<Vec<crate::dataset::model::Conversation>> {
    compose_speed_bench_with(rows, options, true)
}

fn compose_speed_bench_with(
    rows: Vec<crate::dataset::loader::RawRow>,
    options: Map<String, Value>,
    row_cap_bounded_source: bool,
) -> Result<Vec<crate::dataset::model::Conversation>> {
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.dataset_format = Some("speed_bench".into());
    compose.format_options = options;
    compose.row_cap_bounded_source = row_cap_bounded_source;
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    SpeedBenchComposer.compose(
        rows,
        &compose,
        &TiktokenTokenizer::builtin(),
        &mut segments,
        &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
        &mut session_ids,
    )
}

#[tokio::test]
async fn speed_bench_autodetection_is_shape_only() {
    // Placeholder content - exact and suffix-bearing - must not disqualify the
    // format: it is a preparation problem reported after category selection,
    // not a shape mismatch that would strand the file in autodetection.
    let loader = SpeedBenchDatasetLoader::PUBLIC;
    for content in [
        SPEED_BENCH_PLACEHOLDER,
        "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\nsrc_id: 42",
    ] {
        let probe = crate::dataset::loader::DatasetProbe {
            value: Some(speed_bench_value(
                "0123456789abcdef0123456789abcdef",
                "coding",
                &[content],
            )),
            path: None,
        };
        assert!(loader.can_load(&probe), "placeholder content: {content}");
    }
}

#[test]
fn speed_bench_split_detection_is_filename_sensitive() {
    let registry = registry_with_public_formats();
    let row = speed_bench_value(&"é".repeat(32), "coding", &[SPEED_BENCH_PLACEHOLDER]);
    for split in [
        "qualitative",
        "throughput_1k",
        "throughput_2k",
        "throughput_8k",
        "throughput_16k",
        "throughput_32k",
        "throughput_100k",
    ] {
        let probe = crate::dataset::loader::DatasetProbe {
            value: Some(row.clone()),
            path: Some(format!("/datasets/{split}.jsonl").into()),
        };
        assert_eq!(
            registry.detect(&probe, split).unwrap().name,
            format!("speed_bench_{split}")
        );
    }
    for filename in [
        "renamed.jsonl",
        "Qualitative.jsonl",
        "qualitative.JSONL",
        "throughput_4k.jsonl",
    ] {
        let probe = crate::dataset::loader::DatasetProbe {
            value: Some(row.clone()),
            path: Some(filename.into()),
        };
        assert!(registry.detect(&probe, filename).is_err(), "{filename}");
    }
    let inline = crate::dataset::loader::DatasetProbe {
        value: Some(row),
        path: None,
    };
    assert_eq!(
        registry.detect(&inline, "inline").unwrap().name,
        "speed_bench"
    );
}

#[test]
fn speed_bench_shape_is_shared_without_hiding_malformed_ambiguity() {
    use crate::dataset::loader::is_speed_bench_row;
    use crate::dataset::loaders::{MooncakeTraceDatasetLoader, RawPayloadDatasetLoader};
    let registry = registry_with_public_formats();
    let valid = speed_bench_value(&"é".repeat(32), "coding", &["hello"]);
    assert!(is_speed_bench_row(&valid));
    for row in [
        speed_bench_value("short", "coding", &["hello"]),
        speed_bench_value(&"é".repeat(32), "", &["hello"]),
    ] {
        let probe = crate::dataset::loader::DatasetProbe {
            value: Some(row.clone()),
            path: Some("qualitative.jsonl".into()),
        };
        assert!(!is_speed_bench_row(&row));
        assert!(MooncakeTraceDatasetLoader.can_load(&probe));
        assert!(RawPayloadDatasetLoader.can_load(&probe));
        assert!(matches!(
            registry.detect(&probe, "malformed"),
            Err(DatasetError::AmbiguousLoader(_))
        ));
    }
    for field in ["role", "content"] {
        for whitespace in ["\u{1c}", "\u{1f}", "\u{85}", "\u{2003}"] {
            let mut row = valid.clone();
            row["messages"][0][field] = json!(whitespace);
            assert!(!is_speed_bench_row(&row), "{field}: {whitespace:?}");
        }
    }
}

#[tokio::test]
async fn speed_bench_edge_composition_matches_actual_oracle() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/dataset/v1/edge_goldens.json"
    ))
    .unwrap();
    let registry = registry_with_public_formats();
    for case in fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["group"] == "speed-bench")
    {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(case["filename"].as_str().unwrap());
        std::fs::write(
            &path,
            STANDARD
                .decode(case["bytes_base64"].as_str().unwrap())
                .unwrap(),
        )
        .unwrap();
        let load = LoadConfig::new(DatasetSource::Path(path));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(42)));
        compose.format_options = load.options.clone();
        let result = registry
            .build_dataset_with_format(
                case["explicit"].as_str(),
                &load,
                &compose,
                &TiktokenTokenizer::new(aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase),
            )
            .await;
        assert_eq!(
            result.is_ok(),
            case["accepted"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
        if let Ok((dataset, format)) = result {
            assert_eq!(format, case["composed_format"].as_str().unwrap());
            assert_eq!(
                dataset.conversations().len(),
                case["conversations"].as_u64().unwrap() as usize
            );
            assert_eq!(
                dataset
                    .conversations()
                    .iter()
                    .map(|conversation| conversation.turns.len())
                    .sum::<usize>(),
                case["turns"].as_u64().unwrap() as usize
            );
        }
    }
}

#[test]
fn speed_bench_placeholder_rows_fail_with_counts_and_guidance() {
    let rows = speed_bench_rows(vec![
        speed_bench_value("0123456789abcdef0123456789abcdef", "coding", &["prepared"]),
        speed_bench_value(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "coding",
            &[SPEED_BENCH_PLACEHOLDER],
        ),
        speed_bench_value(
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "coding",
            &[
                "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\nquestion_id: bbbb",
            ],
        ),
    ]);
    let error = compose_speed_bench(rows, Map::new()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("2 of 3 SPEED-Bench rows in this file still contain placeholder text"),
        "{message}"
    );
    assert!(
        message.contains("aiperf profile --public-dataset speed_bench_qualitative ..."),
        "{message}"
    );
    assert!(
        message.contains(
            "cais/hle, is gated: accept its terms at https://huggingface.co/datasets/cais/hle"
        ),
        "{message}"
    );
    assert!(
        message.contains("docs/tutorials/speed-bench.md"),
        "{message}"
    );
}

#[test]
fn speed_bench_placeholder_check_spans_unselected_turns() {
    // multi_turn=false selects only the first message, but the placeholder
    // check spans the whole row, matching upstream has_placeholder_turn.
    let rows = speed_bench_rows(vec![speed_bench_value(
        "0123456789abcdef0123456789abcdef",
        "coding",
        &["prepared first turn", SPEED_BENCH_PLACEHOLDER],
    )]);
    let mut options = Map::new();
    options.insert("multi_turn".into(), Value::Bool(false));
    let error = compose_speed_bench(rows, options).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("1 of 1 SPEED-Bench rows in this file still contain placeholder text"),
        "{error}"
    );
}

#[test]
fn speed_bench_placeholder_counts_respect_category_filter() {
    // A fully prepared category must not be refused because some other
    // category is unprepared.
    let rows = speed_bench_rows(vec![
        speed_bench_value("0123456789abcdef0123456789abcdef", "coding", &["prepared"]),
        speed_bench_value(
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "math",
            &[SPEED_BENCH_PLACEHOLDER],
        ),
    ]);
    let mut options = Map::new();
    options.insert("category".into(), Value::String("coding".into()));
    let conversations = compose_speed_bench(rows, options).unwrap();
    assert_eq!(conversations.len(), 1);
    assert_eq!(
        conversations[0].turns[0].source_kind.as_deref(),
        Some("coding")
    );
}

#[test]
fn speed_bench_placeholder_scope_names_the_category() {
    let rows = speed_bench_rows(vec![speed_bench_value(
        "0123456789abcdef0123456789abcdef",
        "coding",
        &[SPEED_BENCH_PLACEHOLDER],
    )]);
    let mut options = Map::new();
    options.insert("category".into(), Value::String("coding".into()));
    let error = compose_speed_bench(rows, options).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("1 of 1 SPEED-Bench rows in category 'coding'"),
        "{message}"
    );
    assert!(
        message.contains("aiperf profile --public-dataset speed_bench_coding ..."),
        "{message}"
    );
}

#[test]
fn speed_bench_placeholder_suggestion_prefers_split_and_category() {
    // A throughput file filtered to an entropy tier names the tier selector;
    // the split named by the file stem outranks the bare category fallback.
    let rows = speed_bench_file_rows(
        "/datasets/throughput_1k.jsonl",
        vec![speed_bench_value(
            "0123456789abcdef0123456789abcdef",
            "low_entropy",
            &[SPEED_BENCH_PLACEHOLDER],
        )],
    );
    let mut options = Map::new();
    options.insert("category".into(), Value::String("low_entropy".into()));
    let error = compose_speed_bench(rows, options).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("/datasets/throughput_1k.jsonl: 1 of 1 SPEED-Bench rows"),
        "{message}"
    );
    assert!(
        message.contains("--public-dataset speed_bench_throughput_1k_low_entropy ..."),
        "{message}"
    );
}

#[test]
fn speed_bench_empty_category_filter_fails() {
    let rows = speed_bench_file_rows(
        "/datasets/qualitative.jsonl",
        vec![
            speed_bench_value("0123456789abcdef0123456789abcdef", "coding", &["one"]),
            speed_bench_value("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "math", &["two"]),
        ],
    );
    let mut options = Map::new();
    options.insert("category".into(), Value::String("writing".into()));
    let error = compose_speed_bench(rows, options).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains(
            "/datasets/qualitative.jsonl: SPEED-Bench category filter 'writing' matched none of the 2 rows this build examined"
        ),
        "{message}"
    );
    assert!(
        message.contains("qualitative and throughput splits have different category names"),
        "{message}"
    );
}

#[tokio::test]
async fn pinned_hugging_face_source_resolves_commit_and_never_uses_rows_api() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let fetcher = Arc::new(MockRevisionFetcher {
        info: Bytes::from(
            serde_json::to_vec(&json!({
                "sha": commit,
                "siblings": [{"rfilename":"data/train-00000.jsonl"}]
            }))
            .unwrap(),
        ),
        file: Bytes::from_static(b"{\"prompt\":\"first\"}\n{\"prompt\":\"second\"}\n"),
        urls: Mutex::new(Vec::new()),
    });
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/repository".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: Some(1),
        revision: Some("reviewed".into()),
    });
    load.fetcher = fetcher.clone();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(2)));
    compose
        .format_options
        .insert("prompt_column".into(), Value::String("prompt".into()));
    let dataset = registry_with_public_formats()
        .build_dataset(
            Some("hf_instruction_response"),
            &load,
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
    let urls = fetcher.urls.lock().unwrap();
    assert_eq!(urls.len(), 2);
    assert!(urls[0].contains("/revision/reviewed"));
    assert!(urls[1].contains(&format!("/resolve/{commit}/data/train-00000.jsonl")));
    assert!(urls.iter().all(|url| !url.contains("datasets-server")));
}

#[tokio::test]
async fn hugging_face_rows_never_exceed_the_authored_cap() {
    let fetcher = Arc::new(StaticFetcher(Bytes::from(
        serde_json::to_vec(&json!({
            "num_rows_total":2,
            "rows":[
                {"row":{"prompt":"first"}},
                {"row":{"prompt":"second"}}
            ]
        }))
        .unwrap(),
    )));
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/repository".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: Some(1),
        revision: None,
    });
    load.fetcher = fetcher;
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(2)));
    compose
        .format_options
        .insert("prompt_column".into(), Value::String("prompt".into()));
    let dataset = registry_with_public_formats()
        .build_dataset(
            Some("hf_instruction_response"),
            &load,
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
}

/// The catalog path decodes `hf_instruction_response` rows through the
/// typed channel. These catalog keys resolve to `HuggingFace`; unpinned
/// loads use Dataset Viewer `/rows`. The composer does not require a
/// per-row `Value` tree or the unused reference-completion column.
#[tokio::test]
async fn catalog_hugging_face_rows_decode_instruction_rows_typed() {
    let fetcher = Arc::new(StaticFetcher(Bytes::from(
        serde_json::to_vec(&json!({
            "num_rows_total": 2,
            "rows": [
                {"row": {"instruction": "first prompt", "response": "unread completion"}},
                {"row": {"instruction": "second prompt", "response": {"nested": [1, 2]}}},
            ]
        }))
        .unwrap(),
    )));
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/repository".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: None,
        revision: None,
    });
    load.fetcher = fetcher;
    load.options = hf_instruction_prompt_options();

    let rows = HfInstructionDatasetLoader.load(&load).await.unwrap();
    let prompts: Vec<Option<&str>> = rows
        .iter()
        .map(|row| match &row.typed {
            Some(TypedRowPayload::HfInstruction(typed)) => typed.prompt.as_deref(),
            other => panic!("expected a typed instruction row on the catalog path, got {other:?}"),
        })
        .collect();
    assert_eq!(prompts, [Some("first prompt"), Some("second prompt")]);
    // No `Value` tree was built for either served row.
    assert!(rows.iter().all(|row| row.value.is_null()));
}

/// The catalog typed route reads the same prompts as the generic reader.
///
/// Output identity is the correctness bar for a typed decode: the same served
/// rows must yield the same prompt column through the typed channel and
/// through the `Value` reader the catalog path used before.
#[tokio::test]
async fn catalog_hugging_face_typed_rows_match_the_generic_reader() {
    let fetcher = Arc::new(StaticFetcher(Bytes::from(
        serde_json::to_vec(&json!({
            "num_rows_total": 4,
            "rows": [
                {"row": {"instruction": "alpha beta gamma", "response": "unread"}},
                {"row": {"instruction": 42, "response": "unread"}},
                {"row": {"instruction": null, "response": "unread"}},
                {"row": {"response": "no prompt column"}},
            ]
        }))
        .unwrap(),
    )));
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/repository".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: None,
        revision: None,
    });
    load.fetcher = fetcher;
    load.options = hf_instruction_prompt_options();

    let typed_rows = HfInstructionDatasetLoader.load(&load).await.unwrap();
    let generic_rows = crate::dataset::huggingface::load_public_rows(&load)
        .await
        .unwrap();

    let typed: Vec<(Option<String>, bool, bool)> = typed_rows
        .iter()
        .map(|row| match &row.typed {
            Some(TypedRowPayload::HfInstruction(typed)) => (
                typed.prompt.clone(),
                typed.has_prompt_column,
                typed.is_object,
            ),
            other => panic!("expected a typed instruction row, got {other:?}"),
        })
        .collect();
    let generic: Vec<(Option<String>, bool, bool)> = generic_rows
        .iter()
        .map(|row| {
            let object = row.value.as_object();
            let prompt = object
                .and_then(|object| object.get("instruction"))
                .filter(|value| !value.is_null())
                .map(|value| match value {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                });
            (
                prompt,
                object.is_some_and(|object| object.contains_key("instruction")),
                object.is_some(),
            )
        })
        .collect();
    assert_eq!(typed, generic);
}

/// A revision-pinned `HuggingFace` source decodes its JSONL artifact typed.
///
/// This is the fallback a catalog key takes when the Dataset Viewer is
/// unavailable, and the shape a pinned catalog entry would use.
#[tokio::test]
async fn pinned_hugging_face_file_decodes_instruction_rows_typed() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let fetcher = Arc::new(MockRevisionFetcher {
        info: Bytes::from(
            serde_json::to_vec(&json!({
                "sha": commit,
                "siblings": [{"rfilename":"data/train-00000.jsonl"}]
            }))
            .unwrap(),
        ),
        file: Bytes::from_static(
            b"{\"instruction\":\"first prompt\",\"response\":\"unread\"}\n\
              {\"instruction\":\"second prompt\",\"response\":\"unread\"}\n",
        ),
        urls: Mutex::new(Vec::new()),
    });
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/repository".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: None,
        revision: Some("reviewed".into()),
    });
    load.fetcher = fetcher;
    load.options = hf_instruction_prompt_options();

    let rows = HfInstructionDatasetLoader.load(&load).await.unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter()
            .all(|row| matches!(&row.typed, Some(TypedRowPayload::HfInstruction(_))))
    );
    assert!(rows.iter().all(|row| row.value.is_null()));
}

/// A line-delimited `sharegpt` URL is decoded per line, so the typed decoder
/// replaces the per-line `Value` tree and runs.
#[tokio::test]
async fn catalog_url_decodes_line_delimited_sharegpt_rows_typed() {
    let body = "{\"conversations\": [{\"from\": \"human\", \"value\": \"first prompt\"}, \
                {\"from\": \"gpt\", \"value\": \"first answer\"}]}\n\
                {\"conversations\": [{\"from\": \"human\", \"value\": \"second prompt\"}, \
                {\"from\": \"gpt\", \"value\": \"second answer\"}]}\n";
    let mut load = LoadConfig::new(DatasetSource::Url(
        "https://example.invalid/sharegpt.jsonl".into(),
    ));
    load.fetcher = Arc::new(StaticFetcher(Bytes::from(body.to_string())));

    let rows = ShareGptDatasetLoader.load(&load).await.unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter()
            .all(|row| matches!(row.typed, Some(TypedRowPayload::Sharegpt(_)))),
        "a .jsonl body must decode sharegpt rows typed"
    );
    assert!(rows.iter().all(|row| row.value.is_null()));
}

/// The shipped `sharegpt` key is a whole-document `.json` URL. The shared
/// reader's whole-body `Value` decode is the acceptance authority there, so the
/// typed decoder would be additional work (+24.4% `load()` measured) and the
/// route keeps the generic reader.
#[tokio::test]
async fn catalog_whole_document_sharegpt_url_keeps_the_generic_reader() {
    let body = json!([
        {"conversations": [
            {"from": "human", "value": "first prompt"},
            {"from": "gpt", "value": "first answer"},
        ]},
    ]);
    let mut load = LoadConfig::new(DatasetSource::Url(
        "https://example.invalid/sharegpt.json".into(),
    ));
    load.fetcher = Arc::new(StaticFetcher(Bytes::from(
        serde_json::to_vec(&body).unwrap(),
    )));

    let rows = ShareGptDatasetLoader.load(&load).await.unwrap();
    assert_eq!(rows.len(), 1);
    assert!(
        rows.iter().all(|row| row.typed.is_none()),
        "a whole-document body must keep the generic Value row"
    );
    assert!(rows.iter().all(|row| !row.value.is_null()));
}

/// A fetcher that serves a whole-document corpus over `Range`-style prefix
/// requests and records every prefix window and full-body fetch, so a test can
/// prove how many bytes a capped load actually downloaded.
struct PrefixRecordingFetcher {
    corpus: Bytes,
    /// Every `max_bytes` a prefix request asked for.
    prefix_windows: Mutex<Vec<u64>>,
    /// Number of whole-body fetches. A capped whole-document load must make none.
    full_fetches: Mutex<usize>,
}

impl PrefixRecordingFetcher {
    fn new(corpus: Bytes) -> Self {
        Self {
            corpus,
            prefix_windows: Mutex::new(Vec::new()),
            full_fetches: Mutex::new(0),
        }
    }

    /// Bytes actually handed to the loader, counting each prefix request at the
    /// window it asked for (clamped to the corpus length).
    fn bytes_served(&self) -> u64 {
        let corpus_len = self.corpus.len() as u64;
        self.prefix_windows
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|window| (*window).min(corpus_len))
            .sum()
    }
}

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for PrefixRecordingFetcher {
    async fn fetch(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        *self
            .full_fetches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) += 1;
        Ok(self.corpus.clone())
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }

    async fn fetch_prefix(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
        max_bytes: u64,
    ) -> Result<Bytes> {
        self.prefix_windows
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(max_bytes);
        let end = usize::try_from(max_bytes)
            .unwrap_or(usize::MAX)
            .min(self.corpus.len());
        Ok(self.corpus.slice(0..end))
    }
}

/// A capped `sharegpt` load of the shipped whole-document `.json` route must
/// download only the byte prefix the cap needs, not the whole corpus.
///
/// The registry keeps `max_rows` for this loader because it returns the source's
/// rows in order, and the loader hands that cap to the capped reader. The uncapped
/// entry point would make a 16-row run download the entire 673 MB corpus and
/// truncate afterwards.
#[tokio::test]
async fn a_capped_whole_document_sharegpt_url_downloads_a_bounded_prefix() {
    const CAP: usize = 8;
    const ROWS: usize = 512;
    // ~2 KiB per row, so the corpus is many times one prefix window.
    let filler = "x".repeat(1024);
    let body: Vec<Value> = (0..ROWS)
        .map(|index| {
            json!({"conversations": [
                {"from": "human", "value": format!("prompt {index} {filler}")},
                {"from": "gpt", "value": format!("answer {index} {filler}")},
            ]})
        })
        .collect();
    let corpus = Bytes::from(serde_json::to_vec(&body).unwrap());
    assert!(
        corpus.len() > 128 * 1024,
        "the fixture corpus must be larger than one prefix window, got {} bytes",
        corpus.len()
    );

    let fetcher = Arc::new(PrefixRecordingFetcher::new(corpus.clone()));
    let mut load = LoadConfig::new(DatasetSource::Url(
        "https://example.invalid/sharegpt.json".into(),
    ));
    load.max_rows = Some(CAP);
    load.fetcher = fetcher.clone();

    let rows = ShareGptDatasetLoader.load(&load).await.unwrap();
    assert_eq!(rows.len(), CAP, "the cap is the returned row count");

    // The same rows the uncapped read produces for that cap: same order, same
    // authored values.
    let mut uncapped = LoadConfig::new(DatasetSource::Url(
        "https://example.invalid/sharegpt.json".into(),
    ));
    uncapped.fetcher = Arc::new(StaticFetcher(corpus.clone()));
    let whole = ShareGptDatasetLoader.load(&uncapped).await.unwrap();
    assert_eq!(whole.len(), ROWS);
    for (capped_row, whole_row) in rows.iter().zip(whole.iter()) {
        assert_eq!(capped_row.value, whole_row.value);
        assert_eq!(capped_row.wire, whole_row.wire);
        assert_eq!(capped_row.origin, whole_row.origin);
    }

    assert_eq!(
        *fetcher
            .full_fetches
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
        0,
        "a capped whole-document load must never fetch the whole corpus"
    );
    let served = fetcher.bytes_served();
    assert!(
        served < corpus.len() as u64,
        "the download must be bounded by the cap, served {served} of {} bytes",
        corpus.len()
    );
    assert!(
        served * 4 <= corpus.len() as u64,
        "one prefix window covers this cap, served {served} of {} bytes",
        corpus.len()
    );
}

/// A paged Dataset Viewer split whose only matching trajectory is on the third
/// page, and whose `messages`/`tools`/`extra` columns carry the Hugging Face
/// `Json`-feature encoding (arrays of JSON strings).
struct PagedMooncakeFetcher {
    urls: Mutex<Vec<String>>,
}

impl PagedMooncakeFetcher {
    fn new() -> Self {
        Self {
            urls: Mutex::new(Vec::new()),
        }
    }

    fn rows_urls(&self) -> Vec<String> {
        self.urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for PagedMooncakeFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        let offset: usize = url
            .split("offset=")
            .nth(1)
            .and_then(|rest| rest.split('&').next())
            .and_then(|value| value.parse().ok())
            .expect("offset query parameter");
        self.urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(url.to_owned());
        let row = json!({
            "session_id": format!("traj-{offset}"),
            "keep": if offset == 2 { "yes" } else { "no" },
            "messages": [
                "{\"role\":\"user\",\"content\":\"hi\"}",
                "{\"role\":\"assistant\",\"content\":\"x\",\"tool_calls\":[{\"index\":0,\"id\":\"c1\"}]}"
            ],
            "tools": ["{\"type\":\"function\",\"function\":{\"name\":\"bash\"}}"],
            "extra": "{\"temperature\":0.5}"
        });
        Ok(Bytes::from(
            serde_json::to_vec(&json!({
                "num_rows_total": 4,
                "rows": [{"row": row}]
            }))
            .expect("rows page"),
        ))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

/// Dataset-boundary proof for `mooncake_hf`: acquisition pages the Dataset
/// Viewer, the filter selects a trajectory that only appears on the third page,
/// the HF `Json`-feature encoding is decoded, and the assembled conversation
/// carries the recorded prefix. No page past the one that fills the cap is
/// fetched.
#[tokio::test]
async fn mooncake_hf_pages_filters_and_decodes_json_features_end_to_end() {
    let fetcher = Arc::new(PagedMooncakeFetcher::new());
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/trajectories".into(),
        config: "default".into(),
        split: "test".into(),
        max_rows: None,
        revision: None,
    });
    load.fetcher = fetcher.clone();
    load.options = json!({"max_conversations": 1, "keep": "yes"})
        .as_object()
        .expect("options object")
        .clone();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
    let dataset = registry_with_public_formats()
        .build_dataset(
            Some("mooncake_hf"),
            &load,
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let conversations = dataset.conversations();
    assert_eq!(conversations.len(), 1);
    assert_eq!(conversations[0].session_id.as_str(), "traj-2");
    let turn = &conversations[0].turns[0];
    let raw_wire = |handle| match dataset.segments().required_node(handle).unwrap().metadata {
        aiperf_core::segment_store::ContentMetadata::Raw => dataset
            .segments()
            .shared(dataset.segments().view(handle).unwrap())
            .unwrap(),
        other => panic!("expected raw payload, got {other:?}"),
    };
    let raw = String::from_utf8(raw_wire(turn.raw_messages.expect("raw messages")).to_vec())
        .expect("messages are utf8");
    assert!(raw.contains("\"role\":\"user\""), "{raw}");
    assert!(!raw.contains("\"index\""), "{raw}");
    assert!(turn.extra_body.is_some(), "extra must reach the request");
    let urls = fetcher.rows_urls();
    for offset in ["offset=0", "offset=1", "offset=2"] {
        assert!(
            urls.iter().any(|url| url.contains(offset)),
            "{offset} missing from {urls:?}"
        );
    }
    assert!(urls.iter().all(|url| !url.contains("offset=3")), "{urls:?}");
}

/// Dataset-boundary proof that the windowed `mooncake_hf` path keeps the full
/// read's Parquet/JSONL fallback: when the Dataset Viewer `/rows` endpoint
/// errors, acquisition must fall back to the repository's files rather than
/// failing the run. Before the windowed path existed the capped read used
/// `load_hugging_face_rows`, which has this fallback.
#[tokio::test]
async fn mooncake_hf_windowed_acquisition_falls_back_to_repository_files() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let fetcher = Arc::new(MockRevisionFetcher {
        info: Bytes::from(
            serde_json::to_vec(&json!({
                "sha": commit,
                "siblings": [{"rfilename": "train.jsonl"}]
            }))
            .expect("revision info"),
        ),
        file: Bytes::from_static(
            b"{\"session_id\":\"traj-0\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"x\"}]}\n",
        ),
        urls: Mutex::new(Vec::new()),
    });
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/trajectories".into(),
        config: "default".into(),
        split: "train".into(),
        max_rows: None,
        revision: None,
    });
    load.fetcher = fetcher.clone();
    load.options = json!({"max_conversations": 1})
        .as_object()
        .expect("options object")
        .clone();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
    let dataset = registry_with_public_formats()
        .build_dataset(
            Some("mooncake_hf"),
            &load,
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("the /rows failure falls back to the repository files");
    assert_eq!(dataset.conversations().len(), 1);
    assert_eq!(dataset.conversations()[0].session_id.as_str(), "traj-0");
    let urls = fetcher.urls.lock().unwrap();
    assert!(
        urls.iter().any(|url| url.contains("/rows")),
        "the windowed path tries /rows first: {urls:?}"
    );
    assert!(
        urls.iter().any(|url| url.contains("/revision/main")),
        "the fallback resolves the repository at main: {urls:?}"
    );
    assert!(
        urls.iter()
            .any(|url| url.contains(&format!("/resolve/{commit}/train.jsonl"))),
        "the fallback reads the repository file: {urls:?}"
    );
}

/// A paged split whose `num_rows_total` probe fails but whose pages are served
/// normally. The only matching trajectory is on the third page.
struct ProbeFailingPagedMooncakeFetcher {
    urls: Mutex<Vec<String>>,
}

impl ProbeFailingPagedMooncakeFetcher {
    fn new() -> Self {
        Self {
            urls: Mutex::new(Vec::new()),
        }
    }

    fn rows_urls(&self) -> Vec<String> {
        self.urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

#[async_trait]
impl crate::dataset::fetch::DatasetFetcher for ProbeFailingPagedMooncakeFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        let query = |name: &str| -> usize {
            let needle = format!("{name}=");
            url.split(needle.as_str())
                .nth(1)
                .and_then(|rest| rest.split('&').next())
                .and_then(|value| value.parse().ok())
                .expect("query parameter")
        };
        let offset = query("offset");
        let length = query("length");
        self.urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(url.to_owned());
        // The probe asks for one row and reads `num_rows_total`; omit it so the
        // probe fails, leaving the total unknown.
        if length == 1 {
            return Ok(Bytes::from(
                serde_json::to_vec(&json!({"rows": [{"row": {}}]})).expect("probe page"),
            ));
        }
        const TOTAL: usize = 250;
        let end = (offset + length).min(TOTAL);
        let rows: Vec<Value> = (offset..end)
            .map(|index| {
                json!({"row": {
                    "session_id": format!("traj-{index}"),
                    "keep": if index == 205 { "yes" } else { "no" },
                    "messages": [
                        "{\"role\":\"user\",\"content\":\"hi\"}",
                        "{\"role\":\"assistant\",\"content\":\"x\"}"
                    ],
                }})
            })
            .collect();
        Ok(Bytes::from(
            serde_json::to_vec(&json!({"rows": rows})).expect("rows page"),
        ))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

/// Dataset-boundary proof that a failed `num_rows_total` probe does not
/// truncate the windowed read to its first page. The matching trajectory is on
/// the third page, so treating a failed probe as "single page" would either
/// lose it (a false "no trajectories matched filters" refusal) or silently
/// truncate a capped run.
#[tokio::test]
async fn mooncake_hf_windowed_acquisition_pages_past_a_failed_total_probe() {
    let fetcher = Arc::new(ProbeFailingPagedMooncakeFetcher::new());
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "owner/trajectories".into(),
        config: "default".into(),
        split: "test".into(),
        max_rows: None,
        revision: None,
    });
    load.fetcher = fetcher.clone();
    load.options = json!({"max_conversations": 1, "keep": "yes"})
        .as_object()
        .expect("options object")
        .clone();
    let compose = ComposeConfig::new("model", RngRoot::new(Some(7)));
    let dataset = registry_with_public_formats()
        .build_dataset(
            Some("mooncake_hf"),
            &load,
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("a failed probe must not truncate the read");
    assert_eq!(dataset.conversations().len(), 1);
    assert_eq!(dataset.conversations()[0].session_id.as_str(), "traj-205");
    let urls = fetcher.rows_urls();
    for offset in ["offset=0", "offset=100", "offset=200"] {
        assert!(
            urls.iter().any(|url| url.contains(offset)),
            "{offset} missing from {urls:?}"
        );
    }
    assert!(
        urls.iter().all(|url| !url.contains("offset=300")),
        "the read stops once the cap is reached: {urls:?}"
    );
}

fn content_bytes<'a>(
    dataset: &'a crate::dataset::Dataset,
    turn: &Turn,
    kind: MediaKind,
) -> &'a [u8] {
    let handle = turn
        .content
        .iter()
        .find(|group| group.kind == kind)
        .unwrap()
        .handles[0];
    let node = dataset.segments().node(handle).unwrap();
    assert!(
        matches!(node.metadata, aiperf_core::segment_store::segment::ContentMetadata::Media { kind: actual } if actual == kind)
    );
    dataset.segments().bytes(node.bytes.unwrap()).unwrap()
}

/// Exact interned text bytes for a turn's text group.
///
/// Plain prompt text is interned through `intern_text_str`, which stores
/// `ContentMetadata::Text`; the media-only `content_bytes` helper asserts
/// `ContentMetadata::Media` and therefore cannot read it.
fn text_bytes<'a>(dataset: &'a crate::dataset::Dataset, turn: &Turn) -> &'a [u8] {
    let handle = turn
        .content
        .iter()
        .find(|group| group.kind == MediaKind::Text)
        .unwrap()
        .handles[0];
    let node = dataset.segments().node(handle).unwrap();
    assert!(matches!(node.metadata, ContentMetadata::Text { .. }));
    dataset.segments().bytes(node.bytes.unwrap()).unwrap()
}

// ---- MT-Bench oracle goldens ----
//
// The committed `tests/fixtures/mt_bench_oracle_62510dc2b.json` captures
// `MTBenchDatasetLoader.convert_to_conversations` on literal row corpora
// with a fixed run seed. Native loader/composer output must match each
// capture exactly, including Python truthiness and `str()` rendering
// for `non_string_turns_python_str` and `falsy_zero_and_false_turns_dropped`.

const MT_BENCH_GOLDEN: &str =
    include_str!("../../../tests/dataset_public_formats/fixtures/mt_bench_oracle_62510dc2b.json");

#[derive(serde::Deserialize)]
struct MtBenchGolden {
    cases: Vec<MtBenchCase>,
}

#[derive(serde::Deserialize)]
struct MtBenchCase {
    name: String,
    rows: Value,
    outcome: MtBenchOutcome,
}

#[derive(serde::Deserialize)]
struct GoldenConversation {
    session_id: String,
    turns: Vec<Vec<Vec<String>>>,
    turn_roles: Vec<Option<String>>,
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum MtBenchOutcome {
    Conversations {
        conversations: Vec<GoldenConversation>,
    },
    Error {
        r#type: String,
        message: String,
    },
}

/// (session_id, ordered turn texts, turn-role-is-None flags) per conversation.
type NativeConversations = Vec<(String, Vec<String>, Vec<bool>)>;

fn mt_bench_native(dataset: &crate::dataset::Dataset) -> NativeConversations {
    // Text turns intern into the segment store; read them back by handle
    // directly (the shared content_bytes helper asserts Media metadata, which
    // does not apply to plain text content).
    let text_of = |turn: &Turn| {
        let handle = turn
            .content
            .iter()
            .find(|group| group.kind == MediaKind::Text)
            .expect("text content group")
            .handles[0];
        let node = dataset.segments().node(handle).expect("segment node");
        String::from_utf8(
            dataset
                .segments()
                .bytes(node.bytes.expect("text bytes"))
                .expect("segment bytes")
                .to_vec(),
        )
        .expect("turn text is UTF-8")
    };
    dataset
        .conversations()
        .iter()
        .map(|conversation| {
            let texts = conversation.turns.iter().map(&text_of).collect::<Vec<_>>();
            let roleless = conversation
                .turns
                .iter()
                .map(|turn| turn.role.is_none())
                .collect();
            (conversation.session_id.to_string(), texts, roleless)
        })
        .collect()
}

#[tokio::test]
async fn mt_bench_matches_oracle_goldens() {
    let golden: MtBenchGolden = serde_json::from_str(MT_BENCH_GOLDEN).expect("golden parses");
    // Shape guard: the corpus is exactly this case set, by name, so a
    // regenerated fixture that drops or renames a case fails here.
    let names: Vec<&str> = golden.cases.iter().map(|case| case.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "basic_two_turns",
            "multi_row_order",
            "skip_non_list_prompt",
            "skip_empty_and_blank_turns",
            "non_string_turns_python_str",
            "falsy_zero_and_false_turns_dropped",
            "missing_prompt_column",
            "all_rows_skipped",
        ],
        "golden case-name membership"
    );
    for case in &golden.cases {
        let context = || format!("mt_bench case `{}`", case.name);
        let built = build(
            Arc::new(MtBenchDatasetLoader),
            Arc::new(MtBenchComposer),
            case.rows.clone(),
            Map::new(),
        )
        .await;
        match &case.outcome {
            MtBenchOutcome::Conversations { conversations } => {
                let dataset = built.unwrap_or_else(|error| panic!("{}: {error}", context()));
                let native = mt_bench_native(&dataset);
                let expected: NativeConversations = conversations
                    .iter()
                    .map(|conversation| {
                        (
                            conversation.session_id.clone(),
                            conversation
                                .turns
                                .iter()
                                .map(|turn| {
                                    assert_eq!(turn.len(), 1, "{}: one text group", context());
                                    assert_eq!(turn[0].len(), 1, "{}: one content", context());
                                    turn[0][0].clone()
                                })
                                .collect(),
                            conversation
                                .turn_roles
                                .iter()
                                .map(|role| role.is_none())
                                .collect(),
                        )
                    })
                    .collect();
                assert_eq!(native, expected, "{}: conversations mismatch", context());
            }
            MtBenchOutcome::Error { r#type, message } => {
                // The oracle raises DatasetLoaderError naming the column and
                // dataset; the native composer fails validation naming the
                // origin and column (the native refusal names its own origin
                // and column).
                assert_eq!(r#type, "DatasetLoaderError", "{}: oracle type", context());
                assert!(message.contains("prompt"), "{}: oracle message", context());
                let error = built
                    .expect_err(&format!("{}: native must refuse", context()))
                    .to_string();
                assert!(
                    error.contains("MT-Bench prompt column is missing"),
                    "{}: native refusal substrate: {error}",
                    context()
                );
                assert!(
                    error.contains("other"),
                    "{}: native names columns",
                    context()
                );
            }
        }
    }
}

/// Build a dataset from a local file source, which is the only route that
/// reaches a format's own JSONL decode.
async fn build_from_path(
    loader: Arc<dyn DatasetLoader>,
    composer: Arc<dyn Composer>,
    path: std::path::PathBuf,
    options: Map<String, Value>,
) -> Result<crate::dataset::Dataset> {
    build_from_path_with_tokenizer(
        loader,
        composer,
        path,
        options,
        &TiktokenTokenizer::builtin(),
    )
    .await
}

/// [`build_from_path`] with an explicit tokenizer, so a test can observe the
/// seam a real backend receives.
async fn build_from_path_with_tokenizer(
    loader: Arc<dyn DatasetLoader>,
    composer: Arc<dyn Composer>,
    path: std::path::PathBuf,
    options: Map<String, Value>,
    tokenizer: &dyn TextTokenizer,
) -> Result<crate::dataset::Dataset> {
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options.clone();
    let mut load = LoadConfig::new(DatasetSource::Path(path));
    load.options = options;
    let mut registry = LoaderRegistry::new();
    let name = loader.name().to_string();
    registry.register(DatasetFormatRegistration::new(loader, composer))?;
    registry
        .build_dataset(Some(&name), &load, &compose, tokenizer)
        .await
}

/// Every interned turn text of a built dataset, in conversation/turn order.
///
/// These formats intern exactly one text per turn, so a turn's entry is that
/// text's bytes.
fn interned_texts(dataset: &crate::dataset::Dataset) -> Vec<Vec<Vec<u8>>> {
    let mut conversations: Vec<Vec<Vec<u8>>> = Vec::new();
    for conversation in dataset.conversations() {
        let mut turns: Vec<Vec<u8>> = Vec::new();
        for turn in &conversation.turns {
            let mut text: Vec<u8> = Vec::new();
            for group in &turn.content {
                for handle in &group.handles {
                    let node = dataset.segments().node(*handle).unwrap();
                    let bytes = dataset.segments().bytes(node.bytes.unwrap()).unwrap();
                    text.extend_from_slice(bytes);
                }
            }
            turns.push(text);
        }
        conversations.push(turns);
    }
    conversations
}

/// Corpus spanning the typed decode's accept/reject boundary for SPEED-Bench.
///
/// Rows 0-2 are conforming and must take the typed channel. Rows 3-10 are
/// shapes the derived decode rejects — a duplicate member, a shape
/// `is_speed_bench_row` rejects, or a member of the wrong JSON type — and must
/// stay on the `Value` path.
fn speed_bench_typed_probe_corpus() -> String {
    [
        r#"{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"world"}]}"#,
        r#"{"question_id":"1123456789abcdef0123456789abcdef","category":"math","messages":[{"role":"user","content":"line\nbreak \"quoted\" café"}]}"#,
        r#"{"question_id":"2123456789abcdef0123456789abcdef","category":"vision","extra":1,"messages":[{"role":"user","content":"x","extra":true}]}"#,
        r#"{"category":"math","category":"reasoning","question_id":"3123456789abcdef0123456789abcdef","messages":[{"role":"user","content":"y"}]}"#,
        r#"{"question_id":"short","category":"coding","messages":[{"role":"user","content":"z"}]}"#,
        r#"{"question_id":"4123456789abcdef0123456789abcdef","category":"","messages":[{"role":"user","content":"z"}]}"#,
        r#"{"question_id":"5123456789abcdef0123456789abcdef","category":"coding","messages":[]}"#,
        r#"{"question_id":"6123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"   "}]}"#,
        r#"{"question_id":7,"category":"coding","messages":[{"role":"user","content":"z"}]}"#,
        r#"[1,2]"#,
        r#"{"question_id":"8123456789abcdef0123456789abcdef","category":"coding"}"#,
    ]
    .join("\n")
}

#[tokio::test]
async fn speed_bench_jsonl_takes_the_typed_channel_and_falls_back_by_shape() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("speed_bench_throughput_1k.jsonl");
    std::fs::write(&path, speed_bench_typed_probe_corpus()).unwrap();
    let rows = SpeedBenchDatasetLoader::PUBLIC
        .load(&LoadConfig::new(DatasetSource::Path(path)))
        .await
        .unwrap();
    assert_eq!(rows.len(), 11);

    let mut typed = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        match &row.typed {
            Some(crate::dataset::loader::TypedRowPayload::SpeedBench(decoded)) => {
                assert!(
                    row.value.is_null(),
                    "row {index}: typed rows keep no Value tree"
                );
                assert!(
                    row.wire.is_none(),
                    "row {index}: typed rows keep no wire copy"
                );
                typed.push(decoded.as_ref());
            }
            other => {
                assert!(
                    !row.value.is_null(),
                    "row {index}: a rejected shape must keep its Value ({other:?})"
                );
                assert!(row.wire.is_none(), "row {index}: no wire copy is retained");
            }
        }
    }
    assert_eq!(
        typed.len(),
        3,
        "only the conforming rows take the typed channel"
    );

    assert_eq!(
        &typed[0].question_id[..],
        b"0123456789abcdef0123456789abcdef"
    );
    assert_eq!(&typed[0].category[..], b"coding");
    assert_eq!(typed[0].messages.len(), 2);
    assert_eq!(&typed[0].messages[0].role[..], b"user");
    assert_eq!(&typed[0].messages[1].content[..], b"world");
    // Escapes cannot be borrowed from the line. A borrow-only decode would
    // drop this row back to the Value path, so this is the guard on `Cow`.
    assert_eq!(
        std::str::from_utf8(&typed[1].messages[0].content).unwrap(),
        "line\nbreak \"quoted\" café"
    );
    // Unknown members are tolerated exactly as the Value path tolerates them.
    assert_eq!(&typed[2].messages[0].content[..], b"x");
    // A duplicate member is rejected by the derived decode, so that row stays
    // on the Value path — where, as before, the last member wins.
    assert!(
        rows[3].typed.is_none(),
        "a duplicate member falls back rather than guessing which one wins"
    );
}

#[tokio::test]
async fn speed_bench_typed_and_value_paths_compose_identically() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("speed_bench_throughput_1k.jsonl");
    let corpus = speed_bench_typed_probe_corpus();
    // Only the conforming rows compose; the rest are diagnostics on both paths.
    let conforming = corpus.lines().take(4).collect::<Vec<_>>().join("\n");
    std::fs::write(&path, conforming).unwrap();

    let typed = build_from_path(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        path.clone(),
        Map::new(),
    )
    .await
    .unwrap();

    let value_rows = crate::dataset::loader::jsonl_rows(&DatasetSource::Path(path)).unwrap();
    assert!(
        value_rows.iter().all(|row| row.typed.is_none()),
        "the generic reader produces no typed rows"
    );
    let value_conversations = compose_speed_bench(value_rows, Map::new()).unwrap();
    assert_eq!(typed.conversations().len(), value_conversations.len());
    let typed_texts = interned_texts(&typed);
    for (index, conversation) in value_conversations.iter().enumerate() {
        assert_eq!(
            typed.conversations()[index].session_id,
            conversation.session_id
        );
        assert_eq!(
            typed.conversations()[index].turns.len(),
            conversation.turns.len()
        );
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            assert_eq!(
                typed.conversations()[index].turns[turn_index].input_tokens,
                turn.input_tokens
            );
        }
    }
    // The interned prompt text is the authored text on both paths.
    assert_eq!(
        typed_texts[1],
        vec!["line\nbreak \"quoted\" café".as_bytes().to_vec()]
    );
}

#[tokio::test]
async fn speed_bench_typed_placeholder_rows_are_refused() {
    // The typed channel is the one a real local `qualitative.jsonl` takes. If
    // its placeholder scan regressed, the 494 published placeholder rows would
    // be benchmarked as if they held real prompts instead of being refused.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("qualitative.jsonl");
    let corpus = [
        r#"{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"prepared"}]}"#.to_string(),
        format!(
            r#"{{"question_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","category":"coding","messages":[{{"role":"user","content":"{SPEED_BENCH_PLACEHOLDER}"}}]}}"#
        ),
        // Suffix-bearing sentinel: the rule is a prefix, not equality.
        format!(
            r#"{{"question_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","category":"coding","messages":[{{"role":"user","content":"{SPEED_BENCH_PLACEHOLDER}\n\nquestion_id: bbbb"}}]}}"#
        ),
    ]
    .join("\n");
    std::fs::write(&path, corpus).unwrap();

    let rows = SpeedBenchDatasetLoader::PUBLIC
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await
        .unwrap();
    assert!(
        rows.iter().all(|row| row.typed.is_some()),
        "the corpus must take the typed channel for this test to mean anything"
    );

    let error = build_from_path(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        path,
        Map::new(),
    )
    .await
    .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("2 of 3 SPEED-Bench rows in this file still contain placeholder text"),
        "{message}"
    );
    assert!(
        message.contains("--public-dataset speed_bench_qualitative ..."),
        "{message}"
    );
}

#[tokio::test]
async fn speed_bench_typed_category_filter_drops_nonmatching_rows() {
    // Product options reach both owners: the loader scopes typed rows before
    // the composer counts placeholders, just as it does for Value rows.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("qualitative.jsonl");
    let corpus = [
        r#"{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"keep"}]}"#,
        r#"{"question_id":"fedcba9876543210fedcba9876543210","category":"math","messages":[{"role":"user","content":"drop"}]}"#,
    ]
    .join("\n");
    std::fs::write(&path, corpus).unwrap();

    let rows = SpeedBenchDatasetLoader::PUBLIC
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await
        .unwrap();
    assert!(
        rows.iter().all(|row| row.typed.is_some()),
        "the corpus must take the typed channel for this test to mean anything"
    );

    let mut options = Map::new();
    options.insert("category".into(), Value::String("coding".into()));
    let dataset = build_from_path(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        path,
        options,
    )
    .await
    .unwrap();
    assert_eq!(dataset.conversations().len(), 1);
    assert_eq!(
        dataset.conversations()[0].session_id.as_str(),
        "0123456789abcdef0123456789abcdef"
    );
    assert_eq!(interned_texts(&dataset), vec![vec![b"keep".to_vec()]]);
}

/// Build a SPEED-Bench dataset through the real registry over a URL source with
/// a row cap, the shape a hand-authored URL/Parquet public dataset reaches the
/// loader with.
async fn build_speed_bench_url(
    url: &str,
    body: Bytes,
    max_rows: usize,
    options: Map<String, Value>,
) -> Result<crate::dataset::Dataset> {
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options.clone();
    let mut registry = LoaderRegistry::new();
    registry.register(DatasetFormatRegistration::new(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
    ))?;
    let mut load = LoadConfig::new(DatasetSource::Url(url.to_string()));
    load.max_rows = Some(max_rows);
    // The product path hands the same option map to the loader and the composer
    // (`dataset_builders.rs`: `load.options` and `compose.format_options`), so
    // the loader can scope by category before the registry truncates.
    load.options = options;
    load.fetcher = Arc::new(StaticFetcher(body));
    registry
        .build_dataset(
            Some(SpeedBenchDatasetLoader::PUBLIC.name()),
            &load,
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
}

/// A URL corpus whose requested category does not start at row 0.
fn speed_bench_url_category_corpus() -> String {
    [
        r#"{"question_id":"00000000000000000000000000000001","category":"coding","messages":[{"role":"user","content":"c1"}]}"#,
        r#"{"question_id":"00000000000000000000000000000002","category":"coding","messages":[{"role":"user","content":"c2"}]}"#,
        r#"{"question_id":"00000000000000000000000000000003","category":"coding","messages":[{"role":"user","content":"c3"}]}"#,
        r#"{"question_id":"00000000000000000000000000000004","category":"summarization","messages":[{"role":"user","content":"s1"}]}"#,
        r#"{"question_id":"00000000000000000000000000000005","category":"summarization","messages":[{"role":"user","content":"s2"}]}"#,
    ]
    .join("\n")
}

#[tokio::test]
async fn speed_bench_category_preserves_only_previously_observable_shape_errors() {
    let corpus = speed_bench_url_category_corpus();
    let rows: Vec<_> = corpus.lines().collect();
    for malformed in [
        r#"{"_meta":"tail"}"#,
        r#"{"question_id":"short","category":"coding","messages":[]}"#,
        r#"{"question_id":"00000000000000000000000000000009","category":"","messages":[{"role":"user","content":"bad"}]}"#,
    ] {
        let options = json!({"category": "summarization"})
            .as_object()
            .unwrap()
            .clone();
        let tail = format!("{}\n{}\n{malformed}", rows[0], rows[3]);
        let dataset = build_speed_bench_url(
            "https://example.invalid/corpus.jsonl",
            Bytes::from(tail.clone()),
            2,
            options.clone(),
        )
        .await
        .expect("a malformed row beyond the capped prefix must not break a bounded load");
        assert_eq!(interned_texts(&dataset), vec![vec![b"s1".to_vec()]]);
        for (body, cap) in [
            (format!("{malformed}\n{}\n{}", rows[0], rows[3]), 2),
            (tail, usize::MAX),
        ] {
            let error = build_speed_bench_url(
                "https://example.invalid/corpus.jsonl",
                Bytes::from(body),
                cap,
                options.clone(),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(error.contains("invalid SPEED-Bench row"), "{error}");
        }
    }
}

#[tokio::test]
async fn speed_bench_local_typed_category_selection_respects_prefix_shape_errors() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("qualitative.jsonl");
    let corpus = speed_bench_url_category_corpus();
    let rows: Vec<_> = corpus.lines().collect();
    let options = json!({"category": "summarization"})
        .as_object()
        .unwrap()
        .clone();
    for (body, max_rows, invalid) in [
        (
            format!("{}\n{}\n{{\"_meta\":true}}", rows[0], rows[3]),
            Some(2),
            false,
        ),
        (
            format!("{{\"_meta\":true}}\n{}\n{}", rows[0], rows[3]),
            Some(2),
            true,
        ),
        (
            format!("{}\n{}\n{{\"_meta\":true}}", rows[0], rows[3]),
            None,
            true,
        ),
        (corpus.clone(), Some(2), false),
    ] {
        std::fs::write(&path, body).unwrap();
        let mut load = LoadConfig::new(DatasetSource::Path(path.clone()));
        load.max_rows = max_rows;
        load.options = options.clone();
        let loaded = SpeedBenchDatasetLoader::PUBLIC.load(&load).await.unwrap();
        assert!(loaded.iter().any(|row| row.typed.is_some()));
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
        compose.format_options = options.clone();
        let result = registry_with_public_formats()
            .build_dataset(
                Some("speed_bench"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await;
        if invalid {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("invalid SPEED-Bench row"), "{error}");
        } else {
            let dataset = result.unwrap();
            assert_eq!(
                dataset.conversations().len(),
                loaded.len().min(max_rows.unwrap_or(usize::MAX))
            );
            assert_eq!(interned_texts(&dataset)[0], vec![b"s1".to_vec()]);
        }
    }
}

#[tokio::test]
async fn speed_bench_hf_category_keeps_the_original_source_prefix_boundary() {
    let corpus = speed_bench_url_category_corpus();
    let rows: Vec<Value> = corpus
        .lines()
        .map(|row| serde_json::from_str(row).unwrap())
        .collect();
    for output_cap in [None, Some(2), Some(4)] {
        for (source_cap, invalid) in [(Some(2), false), (None, true)] {
            let mut load = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "owner/authored-speed-corpus".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: source_cap,
                revision: None,
            });
            load.max_rows = output_cap;
            load.options = json!({"category": "summarization"})
                .as_object()
                .unwrap()
                .clone();
            load.fetcher = Arc::new(StaticFetcher(Bytes::from(
                serde_json::to_vec(&json!({
                    "num_rows_total": 3,
                    "rows": [
                        {"row": rows[0]},
                        {"row": rows[3]},
                        {"row": {"_meta": true}}
                    ]
                }))
                .unwrap(),
            )));
            let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
            compose.format_options = load.options.clone();
            let result = registry_with_public_formats()
                .build_dataset(
                    Some("speed_bench"),
                    &load,
                    &compose,
                    &TiktokenTokenizer::builtin(),
                )
                .await;
            if invalid && output_cap != Some(2) {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("invalid SPEED-Bench row"), "{error}");
            } else {
                assert_eq!(interned_texts(&result.unwrap()), vec![vec![b"s1".to_vec()]]);
            }
        }
    }
}

#[test]
fn speed_bench_category_request_discloses_the_unbounded_read() {
    // This test needs an absolute guarantee that the warning callsite is not
    // cached `never` by a sibling test thread reaching it with no subscriber
    // installed, so it runs in its own child process rather than relying on
    // `capture_logs`' interest-cache repair alone.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(speed_bench_category_request_discloses_the_unbounded_read)
        ),
        &[],
    ) {
        return;
    }
    // A category request clears the loader's caps so a matching row past the
    // entry cap can still be found, which also removes the bound on the source
    // read. The registry keeps truncating the composed rows, so a run on this
    // route looks correct while nothing bounded the read it took; the
    // diagnostic at the clear is the only place it can surface.
    let mut options = Map::new();
    options.insert("category".into(), Value::String("summarization".into()));
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(build_speed_bench_url(
            "https://example.invalid/corpus.jsonl",
            Bytes::from(speed_bench_url_category_corpus()),
            2,
            options,
        ))
    });
    let dataset = result.expect("a bounded category load still composes");
    assert_eq!(
        interned_texts(&dataset),
        vec![vec![b"s1".to_vec()], vec![b"s2".to_vec()]]
    );
    assert!(
        logs.contains("the 2-row read bound is cleared"),
        "the unbounded read is undisclosed: {logs:?}"
    );
}

#[tokio::test]
async fn speed_bench_parquet_category_selection_precedes_the_entry_cap() {
    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("qualitative.parquet");
    let schema = Arc::new(
        parse_message_type(
            "message schema { REQUIRED BYTE_ARRAY question_id (UTF8); \
             REQUIRED BYTE_ARRAY category (UTF8); \
             REQUIRED GROUP messages (LIST) { REPEATED GROUP list { \
             REQUIRED GROUP element { REQUIRED BYTE_ARRAY role (UTF8); \
             REQUIRED BYTE_ARRAY content (UTF8); } } } }",
        )
        .unwrap(),
    );
    let ids = [
        "00000000000000000000000000000001",
        "00000000000000000000000000000002",
        "00000000000000000000000000000003",
    ];
    for (categories, max_rows, invalid) in [
        (["coding", "summarization", "summarization"], Some(1), false),
        (["coding", "summarization", ""], Some(2), false),
        (["", "coding", "summarization"], Some(2), true),
        (["coding", "summarization", ""], None, true),
    ] {
        let file = std::fs::File::create(&path).unwrap();
        let mut writer =
            SerializedFileWriter::new(file, schema.clone(), Default::default()).unwrap();
        let mut group = writer.next_row_group().unwrap();
        for (index, values) in [
            ids,
            categories,
            ["user", "user", "user"],
            ["first", "second", "third"],
        ]
        .into_iter()
        .enumerate()
        {
            let mut column = group.next_column().unwrap().unwrap();
            let values: Vec<_> = values
                .iter()
                .map(|value| ByteArray::from(value.as_bytes().to_vec()))
                .collect();
            column
                .typed::<ByteArrayType>()
                .write_batch(
                    &values,
                    (index >= 2).then_some(&[1, 1, 1][..]),
                    (index >= 2).then_some(&[0, 0, 0][..]),
                )
                .unwrap();
            column.close().unwrap();
        }
        group.close().unwrap();
        writer.close().unwrap();
        let mut load = LoadConfig::new(DatasetSource::Path(path.clone()));
        load.max_rows = max_rows;
        load.options = json!({"category": "summarization"})
            .as_object()
            .unwrap()
            .clone();
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
        compose.format_options = load.options.clone();
        let result = registry_with_public_formats()
            .build_dataset(
                Some("speed_bench"),
                &load,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await;
        if invalid {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("invalid SPEED-Bench row"), "{error}");
        } else {
            let dataset = result.unwrap();
            assert_eq!(dataset.conversations().len(), 1);
            assert_eq!(interned_texts(&dataset), vec![vec![b"second".to_vec()]]);
        }
    }
}

/// A bounded URL category request returns the requested category's rows.
/// Category filtering precedes `max_rows`, so preceding `coding` rows
/// cannot consume a `summarization` request's row budget.
#[tokio::test]
async fn speed_bench_url_category_request_is_scoped_before_the_row_cap() {
    let mut options = Map::new();
    options.insert("category".into(), Value::String("summarization".into()));
    let dataset = build_speed_bench_url(
        "https://example.invalid/speed_bench_qualitative.jsonl",
        Bytes::from(speed_bench_url_category_corpus()),
        3,
        options,
    )
    .await
    .expect("a valid bounded category request must load");

    assert_eq!(dataset.conversations().len(), 2);
    assert_eq!(
        interned_texts(&dataset),
        vec![vec![b"s1".to_vec()], vec![b"s2".to_vec()]]
    );
}

/// An aggregate URL request still honors the configured row cap: scoping must
/// not turn the cap into "load everything".
#[tokio::test]
async fn speed_bench_url_aggregate_request_keeps_the_row_cap() {
    let mut load = LoadConfig::new(DatasetSource::Url(
        "https://example.invalid/speed_bench_qualitative.jsonl".into(),
    ));
    load.max_rows = Some(2);
    load.fetcher = Arc::new(StaticFetcher(
        Bytes::from(speed_bench_url_category_corpus()),
    ));
    assert!(SpeedBenchDatasetLoader::PUBLIC.row_cap_bounds_source_read());
    assert_eq!(
        SpeedBenchDatasetLoader::PUBLIC
            .load(&load)
            .await
            .unwrap()
            .len(),
        2
    );
    let dataset = build_speed_bench_url(
        "https://example.invalid/speed_bench_qualitative.jsonl",
        Bytes::from(speed_bench_url_category_corpus()),
        2,
        Map::new(),
    )
    .await
    .unwrap();

    assert_eq!(dataset.conversations().len(), 2);
    assert_eq!(
        interned_texts(&dataset),
        vec![vec![b"c1".to_vec()], vec![b"c2".to_vec()]]
    );
}

/// A category the corpus does not carry is left unscoped, so the composer's
/// diagnostic still reports the rows it was given instead of zero.
#[tokio::test]
async fn speed_bench_url_missing_category_reports_the_loaded_row_count() {
    let mut options = Map::new();
    options.insert("category".into(), Value::String("reasoning".into()));
    let error = build_speed_bench_url(
        "https://example.invalid/speed_bench_qualitative.jsonl",
        Bytes::from(speed_bench_url_category_corpus()),
        3,
        options,
    )
    .await
    .unwrap_err()
    .to_string();

    // Scoping to an empty set would say "none of the 0 rows"; leaving the
    // corpus unscoped keeps the pre-existing count.
    assert!(
        error.contains("category filter 'reasoning' matched none of the 3 rows"),
        "{error}"
    );
}

#[tokio::test]
async fn speed_bench_typed_multi_turn_false_selects_only_the_first_message() {
    // `multi_turn=false` slices a typed row to one turn; `true` keeps both.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("qualitative.jsonl");
    let corpus = r#"{"question_id":"0123456789abcdef0123456789abcdef","category":"coding","messages":[{"role":"user","content":"first"},{"role":"assistant","content":"second"}]}"#;
    std::fs::write(&path, corpus).unwrap();

    let rows = SpeedBenchDatasetLoader::PUBLIC
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await
        .unwrap();
    assert!(
        rows.iter().all(|row| row.typed.is_some()),
        "the corpus must take the typed channel for this test to mean anything"
    );

    let mut single = Map::new();
    single.insert("multi_turn".into(), Value::Bool(false));
    let single_turn = build_from_path(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        path.clone(),
        single,
    )
    .await
    .unwrap();
    assert_eq!(single_turn.conversations().len(), 1);
    assert_eq!(single_turn.conversations()[0].turns.len(), 1);
    assert_eq!(interned_texts(&single_turn), vec![vec![b"first".to_vec()]]);

    let mut multi = Map::new();
    multi.insert("multi_turn".into(), Value::Bool(true));
    let multi_turn = build_from_path(
        Arc::new(SpeedBenchDatasetLoader::PUBLIC),
        Arc::new(SpeedBenchComposer),
        path,
        multi,
    )
    .await
    .unwrap();
    assert_eq!(multi_turn.conversations()[0].turns.len(), 2);
    assert_eq!(
        interned_texts(&multi_turn),
        vec![vec![b"first".to_vec(), b"second".to_vec()]]
    );
}

#[tokio::test]
async fn speed_bench_typed_loader_reports_the_generic_error_text() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("speed_bench_throughput_1k.jsonl");
    std::fs::write(&path, "{\"question_id\":\n").unwrap();
    let typed = SpeedBenchDatasetLoader::PUBLIC
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await
        .unwrap_err()
        .to_string();
    let generic = crate::dataset::loader::jsonl_rows(&DatasetSource::Path(path))
        .unwrap_err()
        .to_string();
    assert_eq!(typed, generic);
}

/// Corpus spanning the typed decode's accept/reject boundary for spec_bench.
fn spec_bench_typed_probe_corpus() -> String {
    [
        r#"{"turns":["alpha","beta"]}"#,
        r#"{"turns":["esc\nline","café"]}"#,
        r#"{}"#,
        r#"{"turns":"not-an-array"}"#,
        r#"{"turns":[1,2]}"#,
        r#"[1,2]"#,
    ]
    .join("\n")
}

#[tokio::test]
async fn spec_bench_jsonl_takes_the_typed_channel_and_falls_back_by_shape() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("spec_bench.jsonl");
    std::fs::write(&path, spec_bench_typed_probe_corpus()).unwrap();
    let rows = SpecBenchDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path)))
        .await
        .unwrap();
    assert_eq!(rows.len(), 6);
    let mut typed = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        match &row.typed {
            Some(crate::dataset::loader::TypedRowPayload::SpecBench(decoded)) => {
                assert!(
                    row.value.is_null(),
                    "row {index}: typed rows keep no Value tree"
                );
                assert!(
                    row.wire.is_none(),
                    "row {index}: typed rows keep no wire copy"
                );
                typed.push(decoded.as_ref());
            }
            other => {
                assert!(
                    !row.value.is_null(),
                    "row {index}: a rejected shape must keep its Value ({other:?})"
                );
            }
        }
    }
    assert_eq!(
        typed.len(),
        3,
        "only the representable rows take the typed channel"
    );
    assert_eq!(&typed[0].turns[0][..], b"alpha");
    assert_eq!(&typed[0].turns[1][..], b"beta");
    // Escaped turns still take the typed channel.
    assert_eq!(
        std::str::from_utf8(&typed[1].turns[0]).unwrap(),
        "esc\nline"
    );
    // A row without a `turns` array yields no turns, as on the Value path.
    assert!(typed[2].turns.is_empty());
}

/// The catalog path decodes `spec_bench` rows typed.
///
/// The catalog resolves `spec_bench` to a `Url`, so the typed decode — gated
/// on `DatasetSource::Path` — never ran for `--public-dataset spec_bench`.
#[tokio::test]
async fn catalog_url_takes_the_typed_spec_bench_channel() {
    let fetcher = Arc::new(StaticFetcher(Bytes::from(spec_bench_typed_probe_corpus())));
    let mut load = LoadConfig::new(DatasetSource::Url(
        "https://example.invalid/question.jsonl".into(),
    ));
    load.fetcher = fetcher;

    let rows = SpecBenchDatasetLoader.load(&load).await.unwrap();
    assert_eq!(rows.len(), 6);
    let typed = rows
        .iter()
        .filter(|row| matches!(row.typed, Some(TypedRowPayload::SpecBench(_))))
        .count();
    assert_eq!(
        typed, 3,
        "the representable rows must take the typed channel on the catalog path"
    );
    assert!(
        rows.iter()
            .filter(|row| matches!(row.typed, Some(TypedRowPayload::SpecBench(_))))
            .all(|row| row.value.is_null()),
        "a typed row keeps no Value tree"
    );
}

#[tokio::test]
async fn spec_bench_typed_and_value_paths_compose_identically() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("spec_bench.jsonl");
    let corpus = spec_bench_typed_probe_corpus();
    let representable = corpus.lines().take(3).collect::<Vec<_>>().join("\n");
    std::fs::write(&path, representable).unwrap();

    let mut options = Map::new();
    options.insert("multi_turn".into(), Value::Bool(true));
    let typed = build_from_path(
        Arc::new(SpecBenchDatasetLoader),
        Arc::new(SpecBenchComposer),
        path.clone(),
        options.clone(),
    )
    .await
    .unwrap();

    let value_rows = crate::dataset::loader::jsonl_rows(&DatasetSource::Path(path)).unwrap();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options;
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let value_conversations = SpecBenchComposer
        .compose(
            value_rows,
            &compose,
            &TiktokenTokenizer::builtin(),
            &mut segments,
            &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
            &mut session_ids,
        )
        .unwrap();

    assert_eq!(typed.conversations().len(), value_conversations.len());
    let typed_texts = interned_texts(&typed);
    for (index, conversation) in value_conversations.iter().enumerate() {
        assert_eq!(
            typed.conversations()[index].turns.len(),
            conversation.turns.len()
        );
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            assert_eq!(
                typed.conversations()[index].turns[turn_index].input_tokens,
                turn.input_tokens
            );
        }
    }
    assert_eq!(typed_texts[0], vec![b"alpha".to_vec(), b"beta".to_vec()]);
    assert_eq!(
        typed_texts[1],
        vec![b"esc\nline".to_vec(), "café".as_bytes().to_vec()]
    );
}

/// Corpus spanning the typed decode's accept/reject boundary for mt_bench.
fn mt_bench_typed_probe_corpus() -> String {
    [
        r#"{"prompt":["alpha","beta"]}"#,
        r#"{"prompt":["café","naïve"]}"#,
        r#"{"prompt":["esc\nline"]}"#,
        r#"{"prompt":[]}"#,
        r#"{}"#,
        r#"{"prompt":"not-an-array"}"#,
        r#"{"prompt":[1,2]}"#,
        r#"[1,2]"#,
    ]
    .join("\n")
}

#[tokio::test]
async fn mt_bench_jsonl_takes_the_typed_channel_and_falls_back_by_shape() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("mt_bench.jsonl");
    std::fs::write(&path, mt_bench_typed_probe_corpus()).unwrap();
    let rows = MtBenchDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path)))
        .await
        .unwrap();
    assert_eq!(rows.len(), 8);
    let mut typed = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        match &row.typed {
            Some(crate::dataset::loader::TypedRowPayload::MtBench(decoded)) => {
                assert!(
                    row.value.is_null(),
                    "row {index}: typed rows keep no Value tree"
                );
                assert!(
                    row.wire.is_none(),
                    "row {index}: typed rows keep no wire copy"
                );
                typed.push(decoded.as_ref());
            }
            other => {
                assert!(
                    !row.value.is_null(),
                    "row {index}: a rejected shape must keep its Value ({other:?})"
                );
            }
        }
    }
    assert_eq!(
        typed.len(),
        2,
        "only the borrowable non-empty rows take the typed channel"
    );
    assert_eq!(&typed[0].prompts[0][..], b"alpha");
    assert_eq!(&typed[0].prompts[1][..], b"beta");
    // Non-ASCII text without escapes is still borrowed.
    assert_eq!(std::str::from_utf8(&typed[1].prompts[0]).unwrap(), "café");
    assert_eq!(std::str::from_utf8(&typed[1].prompts[1]).unwrap(), "naïve");
}

#[tokio::test]
async fn mt_bench_typed_prompts_are_zero_copy_slices_of_the_corpus() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("mt_bench.jsonl");
    std::fs::write(&path, r#"{"prompt":["alpha","beta"]}"#).unwrap();
    let rows = MtBenchDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path)))
        .await
        .unwrap();
    let Some(crate::dataset::loader::TypedRowPayload::MtBench(decoded)) = &rows[0].typed else {
        panic!("the row must take the typed channel");
    };
    // The two turns are adjacent inside the one corpus buffer: `alpha`, the
    // `","` separator, then `beta`. A copy per turn would break this distance.
    let first = decoded.prompts[0].as_ptr() as usize;
    let second = decoded.prompts[1].as_ptr() as usize;
    assert_eq!(second - first, b"alpha\",\"".len());
}

#[tokio::test]
async fn mt_bench_typed_and_value_paths_compose_identically() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("mt_bench.jsonl");
    let corpus = mt_bench_typed_probe_corpus();
    // Two typed rows and one that falls back on its escape, so both paths are
    // represented in one compose.
    let representable = corpus.lines().take(3).collect::<Vec<_>>().join("\n");
    std::fs::write(&path, representable).unwrap();

    let options = Map::new();
    let typed = build_from_path(
        Arc::new(MtBenchDatasetLoader),
        Arc::new(MtBenchComposer),
        path.clone(),
        options.clone(),
    )
    .await
    .unwrap();

    let value_rows = crate::dataset::loader::jsonl_rows(&DatasetSource::Path(path)).unwrap();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options;
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let value_conversations = MtBenchComposer
        .compose(
            value_rows,
            &compose,
            &TiktokenTokenizer::builtin(),
            &mut segments,
            &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
            &mut session_ids,
        )
        .unwrap();

    assert_eq!(typed.conversations().len(), value_conversations.len());
    let typed_texts = interned_texts(&typed);
    for (index, conversation) in value_conversations.iter().enumerate() {
        assert_eq!(
            typed.conversations()[index].turns.len(),
            conversation.turns.len()
        );
        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            assert_eq!(
                typed.conversations()[index].turns[turn_index].input_tokens,
                turn.input_tokens
            );
        }
    }
    assert_eq!(typed_texts[0], vec![b"alpha".to_vec(), b"beta".to_vec()]);
    assert_eq!(
        typed_texts[1],
        vec!["café".as_bytes().to_vec(), "naïve".as_bytes().to_vec()]
    );
    assert_eq!(typed_texts[2], vec![b"esc\nline".to_vec()]);
}

#[tokio::test]
async fn mt_bench_typed_loader_reports_the_generic_error_text() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("mt_bench.jsonl");
    std::fs::write(&path, "{\"prompt\":\n").unwrap();
    let typed = MtBenchDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await
        .unwrap_err()
        .to_string();
    let generic = crate::dataset::loader::jsonl_rows(&DatasetSource::Path(path))
        .unwrap_err()
        .to_string();
    assert_eq!(typed, generic);
}

/// A composed corpus that came out short of its requested conversation cap is
/// reported when a row was actually dropped, and the report distinguishes a
/// row cap that cut rows away from a source that ran out.
///
/// The runtime bounds a public-dataset load at `max_conversations` **rows**
/// before composition (`dataset_builders::public_dataset_max_rows`), while the
/// oracle bounds the **conversations** a loader emits and keeps reading rows
/// until it has that many (`base_hf_dataset.py::_max_conversations`). A
/// composer that skips a row therefore returns fewer conversations than the
/// author asked for, and the skipped rows are already gone from the truncated
/// row set. The shortfall must be visible, not silent — and the two causes need
/// different remedies: raising the cap reads more rows only when the cap
/// truncated the source, while a composer handed the whole source has nothing
/// left to draw on.
#[test]
fn short_conversation_cap_reports_only_a_real_drop_short_of_the_cap() {
    use crate::dataset::loaders::compose::{
        ShortConversationCap, ShortfallCause, short_conversation_cap,
    };

    // The runtime truncated the source at the cap, so `examined` is the
    // cap-bounded prefix and a shortfall is the cap's to fix.
    let mut truncated = ComposeConfig::new("model", RngRoot::new(Some(1)));
    truncated.row_cap_bounded_source = true;
    truncated
        .format_options
        .insert("max_conversations".into(), json!(3));

    assert_eq!(
        short_conversation_cap(&truncated, 3, 2, 1),
        Some(ShortConversationCap {
            produced: 2,
            requested: 3,
            skipped: 1,
            cause: ShortfallCause::RowCapTruncated,
        }),
        "a row cap of 3 that dropped a row and produced 2 is a shortfall"
    );
    assert_eq!(
        short_conversation_cap(&truncated, 3, 3, 1),
        None,
        "the cap was met even though a row was dropped"
    );
    assert_eq!(
        short_conversation_cap(&truncated, 3, 2, 0),
        None,
        "no row was dropped, so the row cap is not the cause"
    );
    assert_eq!(
        short_conversation_cap(&truncated, 2, 1, 1),
        None,
        "the source ran out two rows below the cap: the bound never bit, so the \
         missing conversation was never the row cap's to supply"
    );

    // A composer that owns the bound is handed the whole source, so `examined`
    // is the source size and says nothing about a cap. The shortfall is
    // reported as exhaustion, which is what decides the remedy: no cap raise
    // can add rows that do not exist.
    let mut whole_source = ComposeConfig::new("model", RngRoot::new(Some(1)));
    whole_source
        .format_options
        .insert("max_conversations".into(), json!(3));
    assert_eq!(
        short_conversation_cap(&whole_source, 2, 1, 1),
        Some(ShortConversationCap {
            produced: 1,
            requested: 3,
            skipped: 1,
            cause: ShortfallCause::SourceExhausted,
        }),
        "a whole-source load that came up short exhausted the source, even when \
         the source was smaller than the requested count"
    );
    assert_eq!(
        short_conversation_cap(&whole_source, 5, 1, 0),
        None,
        "no row was dropped, so there is no dropped-row shortfall to report"
    );

    let mut uncapped = ComposeConfig::new("model", RngRoot::new(Some(1)));
    assert_eq!(
        short_conversation_cap(&uncapped, 5, 2, 1),
        None,
        "a load with no conversation bound and no row bound cannot be short of either"
    );
    uncapped
        .format_options
        .insert("max_conversations".into(), json!("3"));
    assert_eq!(
        short_conversation_cap(&uncapped, 5, 2, 1),
        None,
        "a non-integer cap cannot be compared against"
    );

    // A generic `--hf-dataset` load carries no `max_conversations`; its bound is
    // the row cap the runtime applied, which is what must gate the report.
    let mut row_bounded = ComposeConfig::new("model", RngRoot::new(Some(1)));
    row_bounded.public_row_bound = Some(4);
    row_bounded.row_cap_bounded_source = true;
    assert_eq!(
        short_conversation_cap(&row_bounded, 4, 3, 1),
        Some(ShortConversationCap {
            produced: 3,
            requested: 4,
            skipped: 1,
            cause: ShortfallCause::RowCapTruncated,
        }),
        "a row-bounded load that dropped a row is short of its effective bound"
    );
    assert_eq!(
        short_conversation_cap(&row_bounded, 2, 1, 1),
        None,
        "a row-bounded load whose source ran out below the bound stays quiet"
    );
    row_bounded
        .format_options
        .insert("max_conversations".into(), json!(2));
    assert_eq!(
        short_conversation_cap(&row_bounded, 4, 1, 3),
        Some(ShortConversationCap {
            produced: 1,
            requested: 2,
            skipped: 3,
            cause: ShortfallCause::RowCapTruncated,
        }),
        "an authored max_conversations outranks the effective row bound"
    );
}

/// A fallback whose probe past the cap failed proves neither cause, so the
/// shortfall is reported as unknown whatever the static build-path flag says.
#[test]
fn short_conversation_cap_reports_a_failed_probe_as_neither_cause() {
    use crate::dataset::loaders::compose::{
        ShortConversationCap, ShortfallCause, short_conversation_cap,
    };

    for static_flag in [false, true] {
        let cell = crate::dataset::loader::RowCapBoundedSourceCell::default();
        cell.record_unknown();
        let mut config = ComposeConfig::new("model", RngRoot::new(Some(1)));
        config.public_row_bound = Some(4);
        config.row_cap_bounded_source = static_flag;
        config.row_cap_bounded_source_cell = Some(cell);
        assert_eq!(
            short_conversation_cap(&config, 4, 3, 1),
            Some(ShortConversationCap {
                produced: 3,
                requested: 4,
                skipped: 1,
                cause: ShortfallCause::RowCapUnknown,
            }),
            "static flag {static_flag}: a failed probe proves neither truncation nor \
             exhaustion"
        );
        assert_eq!(
            short_conversation_cap(&config, 4, 4, 1),
            None,
            "static flag {static_flag}: the bound was met"
        );
    }
}

/// MT-Bench drops a row whose prompt list is empty. A row cap of 3 over
/// `[valid, empty, valid, valid]` therefore composes 2 conversations, and the
/// shortfall against `max_conversations = 3` is reported instead of left
/// silent.
#[test]
fn mt_bench_reports_a_corpus_shorter_than_the_requested_cap() {
    let (dataset, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime")
            .block_on(async {
                let registry = registry_with_public_formats();
                let mut compose = ComposeConfig::new("model", RngRoot::new(Some(1)));
                compose
                    .format_options
                    .insert("max_conversations".into(), json!(3));
                // The registry truncates this load's rows at `max_rows` below,
                // so the composer is handed a cap-bounded prefix and the
                // shortfall is the cap's to fix. `build_public_dataset` sets
                // the same flag in production.
                compose.row_cap_bounded_source = true;
                let mut load = LoadConfig::new(DatasetSource::Inline(json!([
                    {"prompt": ["first"]},
                    {"prompt": []},
                    {"prompt": ["third"]},
                    {"prompt": ["fourth"]}
                ])));
                load.max_rows = Some(3);
                registry
                    .build_dataset(
                        Some("mt_bench"),
                        &load,
                        &compose,
                        &TiktokenTokenizer::builtin(),
                    )
                    .await
                    .expect("mt_bench build")
            })
    });

    assert_eq!(
        dataset.conversations().len(),
        2,
        "the row cap is applied before composition, so the empty-prompt row's \
         slot is not refilled from the row past the cap"
    );
    assert!(
        logs.contains("fewer conversations than the requested max_conversations"),
        "the shortfall must be reported, got: {logs}"
    );
    assert!(
        logs.contains("requested=3") && logs.contains("skipped=1"),
        "the report must name the requested cap and the dropped row count, got: {logs}"
    );
}

/// SPEED-Bench's category filter drops rows in the composer, after the row cap
/// has already been applied to the source. `[matching, other, matching,
/// matching]` capped at three source rows therefore composes two conversations:
/// the excluded row consumed a slot that the matching row past the cap can no
/// longer fill. Choosing a category does not imply choosing fewer matching
/// conversations, so the shortfall is reported.
///
/// The shortfall itself is pre-existing — this diagnostic only makes it
/// visible; it does not refill the skipped slot.
#[test]
fn speed_bench_reports_a_category_filter_shortfall_against_the_row_cap() {
    let rows = speed_bench_rows(vec![
        speed_bench_value("0123456789abcdef0123456789abcdef", "coding", &["first"]),
        speed_bench_value("fedcba9876543210fedcba9876543210", "math", &["other"]),
        speed_bench_value("11111111111111111111111111111111", "coding", &["third"]),
        speed_bench_value("22222222222222222222222222222222", "coding", &["fourth"]),
    ]);
    // The registry truncates the loaded rows before the composer sees them.
    let capped = rows.into_iter().take(3).collect::<Vec<_>>();
    let mut options = Map::new();
    options.insert("category".into(), Value::String("coding".into()));
    options.insert("max_conversations".into(), Value::from(3));

    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        compose_speed_bench_row_capped(capped, options).expect("speed_bench compose")
    });

    assert_eq!(
        conversations.len(),
        2,
        "the excluded row's slot is not refilled from the row past the cap"
    );
    assert!(
        logs.contains("fewer conversations than the requested max_conversations"),
        "the shortfall must be reported, got: {logs}"
    );
    assert!(
        logs.contains("speed_bench"),
        "the report must name the format, got: {logs}"
    );
    assert!(
        logs.contains("requested=3") && logs.contains("skipped=1"),
        "the report must name the requested cap and the dropped row count, got: {logs}"
    );
    assert!(
        logs.contains("Raise --num-conversations"),
        "the row cap truncated the source, so the report must name the remedy that \
         works, got: {logs}"
    );
}

/// A category filter that drops no row must not warn, even when the corpus is
/// shorter than the cap because the source ran out.
#[test]
fn speed_bench_stays_quiet_when_the_filter_drops_nothing() {
    let rows = speed_bench_rows(vec![
        speed_bench_value("0123456789abcdef0123456789abcdef", "coding", &["first"]),
        speed_bench_value("fedcba9876543210fedcba9876543210", "coding", &["second"]),
    ]);
    let mut options = Map::new();
    options.insert("category".into(), Value::String("coding".into()));
    options.insert("max_conversations".into(), Value::from(3));

    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        compose_speed_bench(rows, options).expect("speed_bench compose")
    });

    assert_eq!(conversations.len(), 2);
    assert!(
        !logs.contains("fewer conversations than the requested max_conversations"),
        "a short source with zero dropped rows is not a shortfall, got: {logs}"
    );
}

// ---- Oracle-level accounting for rows a composer drops ----
//
// The cap shortfall above is one diagnostic. The oracle also reports some drops
// at levels that do not depend on `max_conversations`, and the two cases are
// deliberately not unified:
//
// * MMVU warns once per missing-video row (`mmvu.py:73-79`) but only counts a
//   missing prompt, reporting it once when every row was skipped
//   (`mmvu.py:93-96`).
// * ShareGPT (`sharegpt.py:171-174`) and HF conversation
//   (`hf_conversation.py:279-282`) emit a DEBUG summary unconditionally,
//   including a zero-survivor load.

fn inline_rows(rows: Vec<Value>) -> Vec<RawRow> {
    rows.into_iter()
        .enumerate()
        .map(|(index, value)| RawRow {
            source_scope: None,
            value,
            wire: None,
            session_id: None,
            group_key: None,
            typed: None,
            origin: RowOrigin::Inline { index },
        })
        .collect()
}

fn compose_mmvu(rows: Vec<RawRow>, options: Map<String, Value>) -> Result<Vec<Conversation>> {
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.dataset_format = Some("mmvu".into());
    compose.format_options = options;
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    MmvuComposer.compose(
        rows,
        &compose,
        &TiktokenTokenizer::builtin(),
        &mut segments,
        &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
        &mut session_ids,
    )
}

fn compose_sharegpt(rows: Vec<RawRow>, compose: &ComposeConfig) -> Result<Vec<Conversation>> {
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    ShareGptComposer.compose(
        rows,
        compose,
        &ScalarWordTokenizer,
        &mut segments,
        &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
        &mut session_ids,
    )
}

fn compose_hf_conversation(
    rows: Vec<RawRow>,
    compose: &ComposeConfig,
) -> Result<Vec<Conversation>> {
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    HfConversationComposer.compose(
        rows,
        compose,
        &ScalarWordTokenizer,
        &mut segments,
        &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
        &mut session_ids,
    )
}

fn compose_hf_auto(rows: Vec<RawRow>, compose: &ComposeConfig) -> Result<Vec<Conversation>> {
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    HfAutoComposer.compose(
        rows,
        compose,
        &ScalarWordTokenizer,
        &mut segments,
        &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
        &mut session_ids,
    )
}

/// Each MMVU row whose video column is empty is accounted for at DEBUG. That
/// accounting is independent of `max_conversations`: the cap-dependent
/// shortfall summary alone leaves these skips silent on an uncapped load. It is
/// DEBUG rather than INFO because a public MMVU row cap reaches tens of
/// thousands of rows, so a per-row INFO line would dominate a load.
#[test]
fn mmvu_accounts_for_each_missing_video_row_at_debug_without_a_cap() {
    let rows = inline_rows(vec![
        json!({"question":"q1","choices":{"A":"a"},"video":{"url":"https://example.com/v.mp4"}}),
        json!({"question":"q2","choices":{"A":"a"}}),
        json!({"question":"q3","choices":{"A":"a"}}),
    ]);
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs_at(
        tracing::level_filters::LevelFilter::DEBUG,
        || compose_mmvu(rows, Map::new()).expect("mmvu compose"),
    );

    assert_eq!(conversations.len(), 1);
    assert_eq!(
        logs.matches("has no video in the configured video column")
            .count(),
        2,
        "each missing-video row must be accounted for, got: {logs}"
    );
    assert!(
        !logs.contains("all 2 MMVU rows were skipped"),
        "one row survived, so the all-skipped warning must not fire, got: {logs}"
    );
    assert!(
        !logs.contains("fewer conversations than the requested max_conversations"),
        "no cap was requested, so only the per-row warnings apply, got: {logs}"
    );
}

/// A missing prompt is counted, not warned per row: the oracle's per-row
/// warning is for a missing video only (`mmvu.py:73-79`). It reports the
/// missing-prompt case once, when every row was skipped (`mmvu.py:93-96`).
#[test]
fn mmvu_missing_prompt_rows_warn_only_when_every_row_is_skipped() {
    let rows = inline_rows(vec![json!({}), json!({})]);
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        compose_mmvu(rows, Map::new()).expect("mmvu compose")
    });

    assert!(conversations.is_empty());
    assert!(
        !logs.contains("has no video"),
        "a missing prompt is not a missing-video row and must not warn per row, got: {logs}"
    );
    assert!(
        logs.contains("all 2 MMVU rows were skipped"),
        "the all-skipped warning must fire, got: {logs}"
    );
}

/// ShareGPT rejects a row whose pair fails the token budget. The oracle emits a
/// DEBUG summary unconditionally (`sharegpt.py:171-174`), so two rejected rows
/// and no `max_conversations` must still be accounted for at debug verbosity.
#[test]
fn sharegpt_reports_token_budget_rejections_at_debug_without_a_cap() {
    let rows = inline_rows(vec![
        json!({"conversations":[
            {"from":"human","value":"one two three four"},
            {"from":"gpt","value":"five six seven"}
        ]}),
        json!({"conversations":[
            {"from":"human","value":"one two three four"},
            {"from":"gpt","value":"five six seven"}
        ]}),
    ]);
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("max_prompt_tokens".into(), json!(2));
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs_at(
        tracing::level_filters::LevelFilter::DEBUG,
        || compose_sharegpt(rows, &compose).expect("sharegpt compose"),
    );

    assert!(
        conversations.is_empty(),
        "both pairs exceed the token budget"
    );
    assert!(
        logs.contains("produced=0") && logs.contains("skipped=2"),
        "the DEBUG accounting must fire for a zero-survivor load with no cap, got: {logs}"
    );
}

/// HF conversation rejects a multi-turn row whose pair fails the token budget.
/// The oracle emits a DEBUG summary unconditionally (`hf_conversation.py:279-282`),
/// so a zero-survivor load with no `max_conversations` must still be accounted
/// for at debug verbosity.
#[test]
fn hf_conversation_reports_token_budget_rejections_at_debug_without_a_cap() {
    let rows = inline_rows(vec![
        json!({"messages":[
            {"role":"user","content":"one two three four"},
            {"role":"assistant","content":"five six seven"}
        ]}),
        json!({"messages":[
            {"role":"user","content":"one two three four"},
            {"role":"assistant","content":"five six seven"}
        ]}),
    ]);
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    compose
        .format_options
        .insert("multi_turn".into(), json!(true));
    compose
        .format_options
        .insert("max_prompt_tokens".into(), json!(2));
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs_at(
        tracing::level_filters::LevelFilter::DEBUG,
        || compose_hf_conversation(rows, &compose).expect("hf conversation compose"),
    );

    assert!(
        conversations.is_empty(),
        "both pairs exceed the token budget"
    );
    assert!(
        logs.contains("produced=0") && logs.contains("skipped=2"),
        "the DEBUG accounting must fire for a zero-survivor load with no cap, got: {logs}"
    );
}

/// HF auto returns an error when every row is rejected, but the accounting and
/// the cap warning must be emitted before that error. With two rejected rows
/// and `max_conversations = 2`, the generic "no valid samples" text alone
/// explains neither the rejected count nor the missed cap.
#[test]
fn hf_auto_accounts_for_all_rejected_rows_before_the_empty_error() {
    let rows = inline_rows(vec![
        json!({"prompt":"one two three four","completion":"five six seven"}),
        json!({"prompt":"one two three four","completion":"five six seven"}),
    ]);
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose
        .format_options
        .insert("max_prompt_tokens".into(), json!(2));
    compose
        .format_options
        .insert("max_conversations".into(), json!(2));
    let (result, logs) = aiperf_test_support::tracing_capture::capture_logs_at(
        tracing::level_filters::LevelFilter::DEBUG,
        || compose_hf_auto(rows, &compose),
    );

    let error = result.expect_err("an all-rejected load still fails");
    // Pin the whole text: it is user-visible, and it changed with this work so
    // an operator can see how many rows were rejected.
    assert_eq!(
        error.to_string(),
        "invalid dataset: no valid samples after processing HF dataset (2 of 2 rows were \
         rejected by the token budget or had no usable prompt); try --hf-text-column or a \
         different subset/split",
        "the error must name the rejected count and keep the remedy"
    );
    assert!(
        logs.contains("kept=0") && logs.contains("skipped=2"),
        "the DEBUG accounting must fire before the empty error, got: {logs}"
    );
    assert!(
        logs.contains("fewer conversations than the requested max_conversations"),
        "the cap shortfall must fire before the empty error, got: {logs}"
    );
}

// ---- Cap shortfall on the remaining row-skipping composers ----
//
// Each composer below drops a row for its own reason and reports the shortfall
// against the requested cap. Without the report the load succeeds with a
// smaller corpus than the author asked for and says nothing; deleting the
// `warn_on_short_conversation_cap` call from any of these composers must fail
// its test.

fn compose_hf_instruction(rows: Vec<RawRow>, compose: &ComposeConfig) -> Result<Vec<Conversation>> {
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    HfInstructionComposer.compose(
        rows,
        compose,
        &ScalarWordTokenizer,
        &mut segments,
        &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
        &mut session_ids,
    )
}

/// `hf_instruction_response` drops a row whose prompt is blank. A two-row cap
/// that loses one row composes one conversation and must say so.
#[test]
fn hf_instruction_reports_a_corpus_shorter_than_the_requested_cap() {
    let rows = inline_rows(vec![
        json!({"prompt": "one two three four five six"}),
        json!({"prompt": "   "}),
    ]);
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.dataset_format = Some("hf_instruction_response".into());
    compose
        .format_options
        .insert("prompt_column".into(), json!("prompt"));
    compose
        .format_options
        .insert("max_conversations".into(), json!(2));
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        compose_hf_instruction(rows, &compose).expect("hf instruction compose")
    });

    assert_eq!(conversations.len(), 1, "the blank prompt row is dropped");
    assert!(
        logs.contains("fewer conversations than the requested max_conversations"),
        "the shortfall must be reported, got: {logs}"
    );
    assert!(
        logs.contains("hf_instruction_response"),
        "the report must name the registered format, got: {logs}"
    );
    assert!(
        logs.contains("requested=2") && logs.contains("skipped=1"),
        "the report must name the requested cap and the dropped row count, got: {logs}"
    );
}

/// `hf_conversation` drops a row whose conversation column carries no prompts.
/// A two-row cap that loses one row composes one conversation and must say so.
#[test]
fn hf_conversation_reports_a_corpus_shorter_than_the_requested_cap() {
    let rows = inline_rows(vec![
        json!({"messages": [
            {"role": "user", "content": "one two three four five six"},
            {"role": "assistant", "content": "seven eight nine"}
        ]}),
        json!({"messages": []}),
    ]);
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.dataset_format = Some("hf_conversation".into());
    compose
        .format_options
        .insert("conversation_column".into(), json!("messages"));
    compose
        .format_options
        .insert("max_conversations".into(), json!(2));
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        compose_hf_conversation(rows, &compose).expect("hf conversation compose")
    });

    assert_eq!(
        conversations.len(),
        1,
        "the empty conversation row is dropped"
    );
    assert!(
        logs.contains("fewer conversations than the requested max_conversations"),
        "the shortfall must be reported, got: {logs}"
    );
    assert!(
        logs.contains("hf_conversation"),
        "the report must name the registered format, got: {logs}"
    );
    assert!(
        logs.contains("requested=2") && logs.contains("skipped=1"),
        "the report must name the requested cap and the dropped row count, got: {logs}"
    );
}

/// `sharegpt` drops a row with no usable pair. A two-row cap that loses one row
/// composes one conversation and must say so.
#[test]
fn sharegpt_reports_a_corpus_shorter_than_the_requested_cap() {
    let rows = inline_rows(vec![
        json!({"conversations": [
            {"from": "human", "value": "one two three four"},
            {"from": "gpt", "value": "five six seven eight"}
        ]}),
        json!({"conversations": []}),
    ]);
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.dataset_format = Some("sharegpt".into());
    compose
        .format_options
        .insert("max_conversations".into(), json!(2));
    let (conversations, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        compose_sharegpt(rows, &compose).expect("sharegpt compose")
    });

    assert_eq!(conversations.len(), 1, "the pairless row is dropped");
    assert!(
        logs.contains("fewer conversations than the requested max_conversations"),
        "the shortfall must be reported, got: {logs}"
    );
    assert!(
        logs.contains("sharegpt"),
        "the report must name the registered format, got: {logs}"
    );
    assert!(
        logs.contains("requested=2") && logs.contains("skipped=1"),
        "the report must name the requested cap and the dropped row count, got: {logs}"
    );
}
