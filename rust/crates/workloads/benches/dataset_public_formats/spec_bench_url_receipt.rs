// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load receipt for the `spec_bench` catalog key's shipped route.
//!
//! The catalog entry resolves to `source.type: url` — a whole-document fetch of
//! a GitHub-raw `.jsonl`. This bench drives the format registry's `spec_bench`
//! loader with a `DatasetSource::Url` config whose fetcher returns the exact
//! document that key fetches, so the measured code is the route the key ships
//! on rather than a local-file fixture.
//!
//! `AIPERF_SPEC_BENCH_URL_TYPED` selects the typed URL decode arm; unset or
//! `0` is the shipped generic path. Both arms live in one binary, so an A/B is
//! a same-binary toggle.
//!
//! Run with
//! `cargo bench -p aiperf-workloads --bench dataset_public_formats_spec_bench_url_receipt -- --corpus <question.jsonl> --iters 2000`.
//! Prints one JSON receipt on stdout.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::sync::Arc;
use std::time::Instant;

use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::{ContentMetadata, LayeredSegmentStore, SegmentStore};
use aiperf_workloads::dataset::error::{DatasetError, Result as DatasetResult};
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow};
use aiperf_workloads::dataset::loaders::DatasetFormatRegistration;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::{ComposeConfig, SessionIdGenerator};
use aiperf_workloads::dataset::model::Conversation;
use aiperf_workloads::dataset::public_formats::BuiltinPublicDatasetFormats;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// The URL the catalog key resolves to.
const SHIPPED_URL: &str = "https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl";

/// The catalog key's document digest.
const SHIPPED_SHA256: &str = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04";

fn main() {
    let args = Args::parse();
    let bytes = std::fs::read(&args.corpus).expect("read the corpus");
    let digest = hex(&Sha256::digest(&bytes));
    assert_eq!(
        digest, SHIPPED_SHA256,
        "corpus is not the shipped document: {digest}"
    );
    let bytes = bytes::Bytes::from(bytes);

    let mut registry = LoaderRegistry::new();
    BuiltinPublicDatasetFormats::apply(&mut registry).expect("register public dataset formats");
    let registration = registry
        .get("spec_bench")
        .expect("spec_bench is registered");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the runtime");

    let mut load_config = LoadConfig::new(DatasetSource::Url(SHIPPED_URL.to_string()));
    load_config.bearer_token = None;
    load_config.max_rows = None;
    load_config.fetcher = Arc::new(StubFetcher {
        bytes: bytes.clone(),
    });

    let mut compose_config = ComposeConfig::new("bench-model", RngRoot::new(Some(0x5eed)));
    compose_config.format_options = Map::new();

    let tokenizer = BenchTokenizer;

    // Untimed: the loaded rows and the composed output, so a change to either
    // shows up in a printed checksum instead of inside the measured interval.
    let rows = runtime
        .block_on(registration.loader.load(&load_config))
        .expect("load the shipped document");
    let loaded_rows = rows.len();
    let typed_rows = rows
        .iter()
        .filter(|row| {
            matches!(
                row.typed,
                Some(aiperf_workloads::dataset::loader::TypedRowPayload::SpecBench(_))
            )
        })
        .count();
    let wire_rows = rows.iter().filter(|row| row.wire.is_some()).count();
    let value_rows = rows
        .iter()
        .filter(|row| !matches!(row.value, Value::Null))
        .count();
    let composed = compose(registration, rows, &compose_config, &tokenizer);
    let composed_checksum = checksum_composed(&composed);
    let composed_turns: usize = composed.conversations.iter().map(|c| c.turns.len()).sum();

    for _ in 0..args.warmup {
        let _ = runtime.block_on(registration.loader.load(&load_config));
    }

    let mut load_ns = Vec::with_capacity(args.iters);
    for _ in 0..args.iters {
        let started = Instant::now();
        let rows = runtime
            .block_on(registration.loader.load(&load_config))
            .expect("load the shipped document");
        load_ns.push(started.elapsed().as_nanos() as u64);
        std::hint::black_box(rows.len());
    }

    // Compose-only pass: the same loaded rows through the composer, so the
    // compose term is separable from the load term.
    let mut compose_ns = Vec::with_capacity(args.iters);
    for _ in 0..args.iters {
        let rows = runtime
            .block_on(registration.loader.load(&load_config))
            .expect("load the shipped document");
        let started = Instant::now();
        let composed = compose(registration, rows, &compose_config, &tokenizer);
        compose_ns.push(started.elapsed().as_nanos() as u64);
        std::hint::black_box(composed.conversations.len());
    }

    let receipt = json!({
        "corpus_sha256": digest,
        "corpus_bytes": bytes.len(),
        "url_typed_arm": std::env::var("AIPERF_SPEC_BENCH_URL_TYPED").unwrap_or_default(),
        "iterations": args.iters,
        "warmup": args.warmup,
        "loaded_rows": loaded_rows,
        "typed_rows": typed_rows,
        "wire_rows": wire_rows,
        "value_rows": value_rows,
        "composed_turns": composed_turns,
        "composed_checksum": composed_checksum,
        "load_ns": stats(&load_ns),
        "compose_ns": stats(&compose_ns),
    });
    println!("{receipt}");
}

struct Args {
    corpus: String,
    iters: usize,
    warmup: usize,
}

impl Args {
    fn parse() -> Self {
        let mut corpus = None;
        let mut iters = 2000_usize;
        let mut warmup = 200_usize;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--corpus" => corpus = args.next(),
                "--iters" => iters = args.next().expect("--iters value").parse().expect("iters"),
                "--warmup" => {
                    warmup = args
                        .next()
                        .expect("--warmup value")
                        .parse()
                        .expect("warmup")
                }
                other => panic!("unknown argument {other}"),
            }
        }
        Self {
            corpus: corpus.expect("--corpus is required"),
            iters,
            warmup,
        }
    }
}

/// A fetcher that returns the shipped document for any request.
struct StubFetcher {
    bytes: bytes::Bytes,
}

#[async_trait::async_trait]
impl DatasetFetcher for StubFetcher {
    async fn fetch(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> DatasetResult<bytes::Bytes> {
        Ok(self.bytes.clone())
    }

    async fn fetch_uncached(
        &self,
        _url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> DatasetResult<bytes::Bytes> {
        Err(DatasetError::Validation(
            "the receipt fetcher serves one document only".into(),
        ))
    }
}

struct Composed {
    conversations: Vec<Conversation>,
    store: LayeredSegmentStore,
}

fn compose(
    registration: &DatasetFormatRegistration,
    rows: Vec<RawRow>,
    compose_config: &ComposeConfig,
    tokenizer: &BenchTokenizer,
) -> Composed {
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = registration
        .composer
        .compose(
            rows,
            compose_config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        )
        .expect("compose the shipped document");
    let store = segments.freeze().expect("freeze the composed segments");
    Composed {
        conversations,
        store,
    }
}

struct BenchTokenizer;

impl TextTokenizer for BenchTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(text
            .split_whitespace()
            .map(|word| u32::try_from(word.len()).unwrap_or(u32::MAX))
            .collect())
    }

    fn decode(&self, token_ids: &[u32]) -> TokenizerResult<String> {
        Ok(token_ids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(" "))
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "bench-whitespace"
    }
}

/// Order-sensitive digest of the composed output: session ids, turn roles, and
/// the interned text bytes. Identical for both loader arms iff they compose to
/// the same conversations.
fn checksum_composed(composed: &Composed) -> String {
    let mut hasher = Sha256::new();
    hasher.update((composed.conversations.len() as u64).to_le_bytes());
    for conversation in &composed.conversations {
        hasher.update((conversation.session_id.as_str().len() as u64).to_le_bytes());
        hasher.update(conversation.session_id.as_str().as_bytes());
        hasher.update((conversation.turns.len() as u64).to_le_bytes());
        for turn in &conversation.turns {
            hasher.update((turn.role.as_deref().unwrap_or("").len() as u64).to_le_bytes());
            hasher.update(turn.role.as_deref().unwrap_or("").as_bytes());
            hasher.update((turn.content.len() as u64).to_le_bytes());
            for group in &turn.content {
                hasher.update(group.kind.as_str().as_bytes());
                hasher.update((group.handles.len() as u64).to_le_bytes());
                for handle in &group.handles {
                    let node = composed
                        .store
                        .required_node(*handle)
                        .expect("composed handle resolves");
                    if let ContentMetadata::Text { token_count, .. } = node.metadata {
                        hasher.update(u64::from(token_count).to_le_bytes());
                    }
                    if let Some(view) = node.bytes {
                        let text = composed
                            .store
                            .bytes(view)
                            .expect("composed text bytes are readable");
                        hasher.update((text.len() as u64).to_le_bytes());
                        hasher.update(text);
                    }
                }
            }
        }
    }
    hex(&hasher.finalize())
}

fn stats(samples: &[u64]) -> Value {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let pick = |q: f64| -> u64 {
        if sorted.is_empty() {
            return 0;
        }
        let index = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[index]
    };
    let sum: u64 = sorted.iter().sum();
    json!({
        "n": sorted.len(),
        "median_ns": pick(0.5),
        "p10_ns": pick(0.10),
        "p90_ns": pick(0.90),
        "mean_ns": sum as f64 / sorted.len().max(1) as f64,
        "min_ns": sorted.first().copied().unwrap_or(0),
        "max_ns": sorted.last().copied().unwrap_or(0),
    })
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}
