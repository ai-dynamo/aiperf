// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Offline SentencePiece-style exact-ISL coverage through both loader families.

use std::path::Path;
use std::sync::Arc;

use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
use aiperf_core::rng::{RngRoot, SamplingDistribution};
use aiperf_core::segment_store::segment::{ContentMetadata, MediaKind};
use aiperf_core::tokenizers::HuggingFaceTokenizer;
use aiperf_workloads::dataset::error::Result;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::model::Turn;
use aiperf_workloads::dataset::synthesis::generator::{
    SyntheticDatasetConfig, SyntheticPromptConfig,
};
use aiperf_workloads::dataset::synthesis::prompt::{
    CorpusPromptGeneratorFactory, GeneratedPrompt, PromptGenerator, PromptGeneratorFactory,
};
use aiperf_workloads::dataset::{Dataset, DatasetSource, LoadConfig};
use serde_json::{Value, json};

#[derive(Clone)]
struct HashLayout {
    len: usize,
    block_size: usize,
    hash_rows: Vec<Vec<i64>>,
}

/// Supply hash identities through the synthetic composer, whose public shape
/// otherwise generates count-only prompts. The wrapped generator is the real
/// corpus implementation used by trace loaders.
struct SyntheticHashFactory {
    corpus: Arc<str>,
    layout: HashLayout,
}

impl PromptGeneratorFactory for SyntheticHashFactory {
    fn create<'a>(
        &self,
        tokenizer: &'a dyn TextTokenizer,
        root: RngRoot,
    ) -> Result<Box<dyn PromptGenerator + 'a>> {
        Ok(Box::new(SyntheticHashGenerator {
            inner: CorpusPromptGeneratorFactory::new(self.corpus.as_ref())?
                .create(tokenizer, root)?,
            hash_rows: self.layout.hash_rows.clone(),
            block_size: self.layout.block_size,
            next: 0,
        }))
    }
}

struct SyntheticHashGenerator<'a> {
    inner: Box<dyn PromptGenerator + 'a>,
    hash_rows: Vec<Vec<i64>>,
    block_size: usize,
    next: usize,
}

impl SyntheticHashGenerator<'_> {
    fn next_hashes(&mut self) -> Vec<i64> {
        let index = self.next % self.hash_rows.len();
        self.next += 1;
        self.hash_rows[index].clone()
    }
}

impl PromptGenerator for SyntheticHashGenerator<'_> {
    fn generate_token_ids(
        &mut self,
        num_tokens: usize,
        _hash_ids: &[i64],
        _block_size: usize,
    ) -> Result<Vec<u32>> {
        let hashes = self.next_hashes();
        self.inner
            .generate_token_ids(num_tokens, &hashes, self.block_size)
    }

    fn generate(
        &mut self,
        num_tokens: usize,
        _hash_ids: &[i64],
        _block_size: usize,
    ) -> Result<GeneratedPrompt> {
        let hashes = self.next_hashes();
        self.inner.generate(num_tokens, &hashes, self.block_size)
    }
}

/// A failing control: identical encoding and decoding, but vocabulary
/// enumeration is unavailable, so the trait's default `None` keeps drawn starts.
struct WithoutWordStarts<'a>(&'a HuggingFaceTokenizer);

impl TextTokenizer for WithoutWordStarts<'_> {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.0.encode(text)
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.0.decode(token_ids)
    }

    fn decode_lossy(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        self.0.decode_lossy(token_ids)
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.0.bos_token_id()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.0.eos_token_id()
    }

    fn vocab_size(&self) -> Option<u32> {
        self.0.vocab_size()
    }

    fn special_token_ids(&self) -> Option<Arc<[u32]>> {
        self.0.special_token_ids()
    }

    fn name(&self) -> &str {
        "sentencepiece-without-word-starts"
    }
}

fn write_sentencepiece_fixture(directory: &Path) -> HuggingFaceTokenizer {
    // Every word has one marked piece and one multi-character continuation.
    // Starting a prompt at that continuation then splits into two pieces when
    // the encoder adds its own leading marker, making a word-start drift observable.
    let pieces = [
        "<unk>", "▁a", "lpha", "▁l", "pha", "mma", "a", "▁b", "eta", "▁g", "amma", "▁d", "elta",
        "lta", "▁e", "psilon", "▁p", "silon", "ta", "▁z", "▁t", "heta", "▁h", "▁", "▁▁", "ĠĊ",
    ];
    let vocab: Vec<_> = pieces
        .iter()
        .map(|piece| ((*piece).to_owned(), -1.0))
        .collect();
    let fixture = json!({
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
    let path = directory.join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&fixture).unwrap()).unwrap();
    HuggingFaceTokenizer::from_file(path).unwrap()
}

fn corpus() -> &'static str {
    "alpha beta gamma delta epsilon zeta eta theta alpha beta gamma delta epsilon zeta eta theta \
     alpha beta gamma delta epsilon zeta eta theta alpha beta gamma delta epsilon zeta eta theta \
     alpha beta gamma delta epsilon zeta eta theta alpha beta gamma delta epsilon zeta eta theta"
}

async fn build_synthetic(tokenizer: &dyn TextTokenizer, layout: HashLayout) -> Dataset {
    let registry = LoaderRegistry::with_core_formats().unwrap();
    let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(19)));
    compose.prompt_generator = Arc::new(SyntheticHashFactory {
        corpus: Arc::from(corpus()),
        layout: layout.clone(),
    });
    compose.synthetic_config = Some(SyntheticDatasetConfig {
        entries: layout.hash_rows.len(),
        turns: SamplingDistribution::fixed(1.0).unwrap(),
        prompts: Some(SyntheticPromptConfig {
            input_tokens: SamplingDistribution::fixed(layout.len as f64).unwrap(),
            batch_size: 1,
            ..SyntheticPromptConfig::default()
        }),
        ..SyntheticDatasetConfig::default()
    });
    registry
        .build_dataset(Some("synthetic"), &load, &compose, tokenizer)
        .await
        .unwrap()
}

async fn build_trace(tokenizer: &dyn TextTokenizer, layout: HashLayout) -> Dataset {
    let registry = LoaderRegistry::with_core_formats().unwrap();
    let rows: Vec<Value> = layout
        .hash_rows
        .iter()
        .enumerate()
        .map(|(index, hashes)| {
            json!({
                "session_id": format!("session-{index}"),
                "timestamp": index,
                "input_length": layout.len,
                "output_length": 1,
                "hash_ids": hashes,
            })
        })
        .collect();
    let load = LoadConfig::new(DatasetSource::Inline(Value::Array(rows)));
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(19)));
    compose
        .format_options
        .insert("block_size".into(), json!(layout.block_size));
    compose.prompt_generator = Arc::new(CorpusPromptGeneratorFactory::new(corpus()).unwrap());
    registry
        .build_dataset(Some("mooncake_trace"), &load, &compose, tokenizer)
        .await
        .unwrap()
}

fn turn_text(dataset: &Dataset, turn: &Turn) -> String {
    let mut text = String::new();
    for group in turn
        .content
        .iter()
        .filter(|group| group.kind == MediaKind::Text)
    {
        for handle in &group.handles {
            match dataset
                .segments()
                .required_node(*handle)
                .expect("text handle resolves")
                .metadata
            {
                ContentMetadata::Text { .. } => text.push_str(
                    std::str::from_utf8(
                        dataset
                            .segments()
                            .bytes(dataset.segments().view(*handle).unwrap())
                            .unwrap(),
                    )
                    .unwrap(),
                ),
                other => panic!("expected text, got {other:?}"),
            }
        }
    }
    text
}

fn texts(dataset: &Dataset) -> Vec<String> {
    dataset
        .conversations()
        .iter()
        .map(|conversation| turn_text(dataset, &conversation.turns[0]))
        .collect()
}

fn assert_exact_isl(tokenizer: &dyn TextTokenizer, dataset: &Dataset, expected: usize) {
    for conversation in dataset.conversations() {
        let turn = &conversation.turns[0];
        let text = turn_text(dataset, turn);
        let encoded = tokenizer.encode(&text).unwrap();
        assert_eq!(encoded.len(), expected, "round-tripped text: {text:?}");
        assert_eq!(turn.input_tokens, Some(expected as u64));
    }
}

#[derive(Clone, Copy)]
enum LoaderPath {
    Synthetic,
    Trace,
}

impl LoaderPath {
    fn name(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::Trace => "trace",
        }
    }

    async fn build(self, tokenizer: &dyn TextTokenizer, layout: HashLayout) -> Dataset {
        match self {
            Self::Synthetic => build_synthetic(tokenizer, layout).await,
            Self::Trace => build_trace(tokenizer, layout).await,
        }
    }
}

#[tokio::test]
async fn sentencepiece_hash_layouts_hold_exact_isl_through_both_loader_paths() {
    let directory = tempfile::tempdir().unwrap();
    let tokenizer = write_sentencepiece_fixture(directory.path());
    let without_word_starts = WithoutWordStarts(&tokenizer);
    let layouts = [
        HashLayout {
            len: 8,
            block_size: 4,
            hash_rows: vec![vec![0, 90], vec![1, 90], vec![2, 90], vec![3, 90]],
        },
        HashLayout {
            len: 7,
            block_size: 4,
            hash_rows: vec![vec![4, 90], vec![5, 90], vec![6, 90], vec![7, 90]],
        },
        HashLayout {
            len: 10,
            block_size: 4,
            hash_rows: vec![vec![8], vec![9], vec![10], vec![11]],
        },
    ];

    for path in [LoaderPath::Synthetic, LoaderPath::Trace] {
        let mut saw_moved_start = false;
        let mut saw_failing_control = false;
        let mut control_lengths = Vec::new();
        for layout in layouts.iter().cloned() {
            let aligned = path.build(&tokenizer, layout.clone()).await;
            assert_eq!(
                aligned.conversations().len(),
                layout.hash_rows.len(),
                "{}: aligned dataset must contain every layout row",
                path.name()
            );
            assert_exact_isl(&tokenizer, &aligned, layout.len);
            let control = path.build(&without_word_starts, layout.clone()).await;
            assert_eq!(
                control.conversations().len(),
                layout.hash_rows.len(),
                "{}: control dataset must contain every layout row",
                path.name()
            );
            let aligned_texts = texts(&aligned);
            let control_texts = texts(&control);
            saw_moved_start |= aligned_texts != control_texts;
            let lengths: Vec<_> = control_texts
                .iter()
                .map(|text| without_word_starts.encode(text).unwrap().len())
                .collect();
            saw_failing_control |= lengths.iter().any(|len| *len != layout.len);
            control_lengths.push((layout.len, lengths));
        }
        assert!(
            saw_moved_start,
            "{}: the fixture must force a mid-word draw",
            path.name()
        );
        assert!(
            saw_failing_control,
            "{}: the no-vocabulary control must demonstrate the ISL drift: {control_lengths:?}",
            path.name()
        );
    }
}

#[tokio::test]
async fn shared_hash_prefixes_survive_reencoding_through_both_loader_paths() {
    let directory = tempfile::tempdir().unwrap();
    let tokenizer = write_sentencepiece_fixture(directory.path());
    let without_word_starts = WithoutWordStarts(&tokenizer);
    let mut discriminating_common_id = None;
    for candidate in 0_i64..64 {
        let layout = HashLayout {
            len: 8,
            block_size: 4,
            hash_rows: vec![vec![candidate, 12], vec![candidate, 13]],
        };
        let aligned = build_synthetic(&tokenizer, layout.clone()).await;
        let control = build_synthetic(&without_word_starts, layout).await;
        if texts(&aligned)[0] != texts(&control)[0] {
            discriminating_common_id = Some(candidate);
            break;
        }
    }
    let common_id = discriminating_common_id
        .expect("a shared hash ID must exercise alignment, not merely prefix identity");
    let layout = HashLayout {
        len: 8,
        block_size: 4,
        hash_rows: vec![vec![common_id, 12], vec![common_id, 13]],
    };

    for path in [LoaderPath::Synthetic, LoaderPath::Trace] {
        let dataset = path.build(&tokenizer, layout.clone()).await;
        let control = path.build(&without_word_starts, layout.clone()).await;
        assert_exact_isl(&tokenizer, &dataset, 8);
        let aligned_texts = texts(&dataset);
        let control_texts = texts(&control);
        assert_ne!(aligned_texts, control_texts, "{}", path.name());
        let encoded: Vec<_> = aligned_texts
            .iter()
            .map(|text| tokenizer.encode(text).unwrap())
            .collect();
        assert_eq!(encoded.len(), 2, "{}", path.name());
        assert_eq!(encoded[0][..4], encoded[1][..4], "{}", path.name());
        assert_ne!(encoded[0], encoded[1], "{}", path.name());
    }
}
