// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Same-binary toggle for the shipped URL route of the catalog typed decoders.
//!
//! Run with
//! `cargo bench -p aiperf-workloads --bench dataset_public_formats_catalog_url_typed_receipt`.
//!
//! Two catalog keys are URL-backed and are the only ones whose typed decode
//! the routing change can reach on a body that is *not* a Dataset Viewer page:
//!
//! * `spec_bench` serves **JSONL**, so the generic route builds one
//!   `serde_json::Value` per line and the typed route decodes the one column
//!   instead.
//! * `sharegpt` serves a **whole-document JSON array**, so the generic reader's
//!   whole-body `Value` decode is the acceptance authority and the typed route
//!   still pays it before applying the decoder per element. This bench exists
//!   to measure whether that route is actually a speedup or only a
//!   reachability change.
//!
//! Both arms run in one process over the same bytes, so the only difference is
//! the decode path: the registered loader (typed) versus
//! `load_public_rows` (generic). The composed conversations are checksummed on
//! every iteration and must be identical across arms.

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
use aiperf_core::segment_store::{ContentMetadata, LayeredSegmentBuilder, SegmentStore};
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow};
use aiperf_workloads::dataset::loaders::compose::{ComposeConfig, SessionIdGenerator};
use aiperf_workloads::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
use aiperf_workloads::dataset::public_formats::BuiltinPublicDatasetFormats;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::json;

/// Rows in the `spec_bench` fixture. The shipped corpus is 480 rows.
const SPEC_BENCH_ROWS: usize = 480;
/// Conversations in the `sharegpt` fixture.
const SHAREGPT_ROWS: usize = 2_000;
/// Measured iterations per arm.
const ITERATIONS: u64 = 40;
/// Untimed warmup iterations per arm.
const WARMUP: u64 = 4;

struct StaticFetcher(Bytes);

#[async_trait]
impl DatasetFetcher for StaticFetcher {
    async fn fetch(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::error::Result<Bytes> {
        Ok(self.0.clone())
    }

    async fn fetch_uncached(
        &self,
        _url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::error::Result<Bytes> {
        Ok(self.0.clone())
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

/// A `spec_bench` JSONL body: one authored line per row.
fn spec_bench_corpus(rows: usize) -> Bytes {
    let mut body = String::new();
    for index in 0..rows {
        let line = json!({
            "turns": [
                format!("question {index} about speculative decoding acceptance length"),
                format!("follow-up {index} with a second turn"),
            ],
        });
        body.push_str(&line.to_string());
        body.push('\n');
    }
    Bytes::from(body)
}

/// A `sharegpt` whole-document body: one JSON array of conversation objects.
fn sharegpt_corpus(rows: usize) -> Bytes {
    let values: Vec<serde_json::Value> = (0..rows)
        .map(|index| {
            json!({
                "id": format!("conv-{index}"),
                "conversations": [
                    {"from": "human", "value": format!("prompt {index} for a sharegpt conversation")},
                    {"from": "gpt", "value": format!("answer {index} with a reasonably long completion")},
                    {"from": "human", "value": format!("second prompt {index}")},
                    {"from": "gpt", "value": format!("second answer {index}")},
                ],
            })
        })
        .collect();
    Bytes::from(serde_json::to_vec(&values).expect("serialize the sharegpt fixture"))
}

fn compose_config() -> ComposeConfig {
    ComposeConfig::new("bench-model", RngRoot::new(Some(0x5eed)))
}

fn compose(
    registration: &DatasetFormatRegistration,
    rows: Vec<RawRow>,
    tokenizer: &BenchTokenizer,
) -> (
    Vec<aiperf_workloads::dataset::model::Conversation>,
    aiperf_core::segment_store::LayeredSegmentStore,
) {
    let config = compose_config();
    let mut segments = LayeredSegmentBuilder::new();
    let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let conversations = registration
        .composer
        .compose(
            rows,
            &config,
            tokenizer,
            &mut segments,
            &mut programs,
            &mut session_ids,
        )
        .expect("compose the fixture");
    let store = segments.freeze().expect("freeze the composed segments");
    (conversations, store)
}

struct Checksum(u64);

impl Checksum {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn value(self) -> u64 {
        self.0
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn int(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    fn text(&mut self, value: &str) {
        self.int(value.len() as u64);
        self.bytes(value.as_bytes());
    }

    fn optional_text(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.int(1);
                self.text(value);
            }
            None => self.int(0),
        }
    }

    fn optional_int(&mut self, value: Option<u64>) {
        match value {
            Some(value) => {
                self.int(1);
                self.int(value);
            }
            None => self.int(0),
        }
    }

    fn composed(
        &mut self,
        conversations: &[aiperf_workloads::dataset::model::Conversation],
        store: &aiperf_core::segment_store::LayeredSegmentStore,
    ) {
        self.int(conversations.len() as u64);
        for conversation in conversations {
            self.text(conversation.session_id.as_str());
            self.int(conversation.turns.len() as u64);
            for turn in &conversation.turns {
                self.optional_text(turn.role.as_deref());
                self.optional_int(turn.max_tokens.map(u64::from));
                self.optional_int(turn.input_tokens);
                self.int(turn.content.len() as u64);
                for group in &turn.content {
                    self.text(group.kind.as_str());
                    self.text(&group.name);
                    self.int(group.handles.len() as u64);
                    for handle in &group.handles {
                        let node = store.required_node(*handle).expect("handle resolves");
                        if let ContentMetadata::Text { token_count, .. } = node.metadata {
                            self.int(u64::from(token_count));
                        }
                        if let Some(view) = node.bytes {
                            self.bytes(store.bytes(view).expect("text bytes readable"));
                        }
                    }
                }
            }
        }
    }
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn run_key(
    runtime: &tokio::runtime::Runtime,
    registry: &LoaderRegistry,
    key: &str,
    corpus: Bytes,
    tokenizer: &BenchTokenizer,
) {
    let registration = registry.get(key).expect("registered format");
    let mut config = LoadConfig::new(DatasetSource::Url(format!("http://fixture/{key}")));
    config.fetcher = Arc::new(StaticFetcher(corpus.clone()));

    let generic_rows = runtime
        .block_on(aiperf_workloads::dataset::huggingface::load_public_rows(
            &config,
        ))
        .expect("generic load");
    let typed_rows = runtime
        .block_on(registration.loader.load(&config))
        .expect("typed load");

    let generic_row_count = generic_rows.len();
    let typed_count = typed_rows.iter().filter(|row| row.typed.is_some()).count();
    let value_count = typed_rows.iter().filter(|row| !row.value.is_null()).count();
    let generic_typed_count = generic_rows
        .iter()
        .filter(|row| row.typed.is_some())
        .count();

    let (generic_conversations, generic_store) = compose(registration, generic_rows, tokenizer);
    let (typed_conversations, typed_store) = compose(registration, typed_rows, tokenizer);
    let mut generic_checksum = Checksum::new();
    generic_checksum.composed(&generic_conversations, &generic_store);
    let mut typed_checksum = Checksum::new();
    typed_checksum.composed(&typed_conversations, &typed_store);
    let typed_checksum_value = typed_checksum.value();
    assert_eq!(
        generic_checksum.value(),
        typed_checksum_value,
        "{key}: typed and generic arms compose to different conversations"
    );

    for _ in 0..WARMUP {
        runtime
            .block_on(aiperf_workloads::dataset::huggingface::load_public_rows(
                &config,
            ))
            .expect("generic warmup");
        runtime
            .block_on(registration.loader.load(&config))
            .expect("typed warmup");
    }

    let mut generic_ns = Vec::with_capacity(ITERATIONS as usize);
    let mut typed_ns = Vec::with_capacity(ITERATIONS as usize);
    for _ in 0..ITERATIONS {
        let started = Instant::now();
        runtime
            .block_on(aiperf_workloads::dataset::huggingface::load_public_rows(
                &config,
            ))
            .expect("generic measured load");
        generic_ns.push(u64::try_from(started.elapsed().as_nanos()).expect("fits u64"));

        let started = Instant::now();
        runtime
            .block_on(registration.loader.load(&config))
            .expect("typed measured load");
        typed_ns.push(u64::try_from(started.elapsed().as_nanos()).expect("fits u64"));
    }

    let generic_median = median(&mut generic_ns);
    let typed_median = median(&mut typed_ns);
    let delta = (typed_median as f64 - generic_median as f64) / generic_median as f64 * 100.0;
    println!(
        "{}",
        json!({
            "key": key,
            "corpus_bytes": corpus.len(),
            "generic_rows": generic_row_count,
            "typed_rows": typed_count,
            "generic_typed_rows": generic_typed_count,
            "value_rows": value_count,
            "generic_load_ns_median": generic_median,
            "typed_load_ns_median": typed_median,
            "load_delta_percent": delta,
            "composed_checksum": typed_checksum_value,
            "content_identical": true,
        })
    );
}

fn main() {
    let mut registry = LoaderRegistry::new();
    BuiltinPublicDatasetFormats::apply(&mut registry).expect("register the public dataset formats");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the bench runtime");
    let tokenizer = BenchTokenizer;

    run_key(
        &runtime,
        &registry,
        "spec_bench",
        spec_bench_corpus(SPEC_BENCH_ROWS),
        &tokenizer,
    );
    run_key(
        &runtime,
        &registry,
        "sharegpt",
        sharegpt_corpus(SHAREGPT_ROWS),
        &tokenizer,
    );
}
