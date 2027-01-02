// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Random-pool composition cost must be a function of the pool, not of the
//! number of output conversations.
//!
//! Sampling picks one entry per pool per conversation, and the composed turn
//! content-addresses that entry's text, so every conversation that samples the
//! same entry points at one segment handle. Copying the authored text while
//! sampling therefore buys nothing and costs
//! `num_conversations x prompt size` instead of the pool size.
//!
//! These probes pin that shape through an allocation receipt rather than a
//! timing. The allocator reports bytes allocated on the measuring thread; the
//! difference between two conversation counts cancels every fixed cost (source
//! parsing, the segment store's first chunk, registry construction), leaving
//! per-conversation work. That work must stay far below one copy of the pool
//! text. No speed claim is made or implied: this asserts the mechanism, not a
//! measured improvement.

use std::sync::Arc;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::exchange::{TextTokenizer, TokenizerResult};
use aiperf_core::rng::{RngRoot, RuntimeRngBackend, configured_runtime_rng_backend};
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::{
    DatasetFormatRegistration, LoaderRegistry, RandomPoolComposer, RandomPoolDatasetLoader,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Pool text size: large enough that a per-conversation copy dwarfs every
/// structural allocation composition makes.
const POOL_TEXT_BYTES: usize = 256 * 1024;

/// Control text size in the same fixture shape. The text-size differential at
/// a fixed conversation count is the cost of one large entry (source copies
/// plus one interned segment); it is independent of the conversation count
/// when the sampled text is borrowed.
const SMALL_POOL_TEXT_BYTES: usize = 64;

/// Conversation counts compared against each other. The interaction between
/// the text-size differential and the conversation count is what must stay at
/// zero.
const FEW_CONVERSATIONS: usize = 8;
const MANY_CONVERSATIONS: usize = 64;

/// The pinned digest of the composed fixture below, for the default (Python)
/// RNG backend; see the assertion in the test.
const COMPOSED_CONTENT_SHA256: &str =
    "aed78bac90e3ac29a8ce728e8acbed00a6232cd7878643cab0f28a86b8f21cc8";

/// Returns no tokens and allocates nothing. Tokenizer cost is not what this
/// probe is about, and a real tokenizer's per-conversation token vector would
/// itself scale with the text and mask the copy under test.
struct ZeroTokenTokenizer;

impl TextTokenizer for ZeroTokenTokenizer {
    fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(Vec::new())
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Ok(String::new())
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "zero-token"
    }
}

fn registry() -> LoaderRegistry {
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(RandomPoolDatasetLoader),
            Arc::new(RandomPoolComposer),
        ))
        .expect("register random_pool");
    registry
}

fn compose_config(conversations: usize) -> ComposeConfig {
    let mut config = ComposeConfig::new("model", RngRoot::new(Some(7)));
    config
        .format_options
        .insert("num_conversations".into(), Value::from(conversations));
    config
}

/// Compose a one-entry pool of `text_bytes` into `conversations`
/// conversations and return the allocation receipt for the whole call.
async fn compose_receipt(conversations: usize, text_bytes: usize) -> (u64, u64) {
    let text = "x".repeat(text_bytes);
    let source = DatasetSource::Inline(json!([{ "text": text }]));
    let load = LoadConfig::new(source);
    let config = compose_config(conversations);

    let probe = AllocationProbe::start();
    let dataset = registry()
        .build_dataset(Some("random_pool"), &load, &config, &ZeroTokenTokenizer)
        .await
        .expect("compose the random_pool fixture");
    let sample = probe.finish();

    assert_eq!(dataset.conversations().len(), conversations);
    (sample.allocation_count, sample.allocated_bytes)
}

/// Deterministic digest of everything composition produced: conversation and
/// turn boundaries, every group's kind, name, cache UUIDs, and the exact
/// interned bytes of each handle.
fn content_sha256(dataset: &aiperf_workloads::dataset::Dataset) -> String {
    let store = dataset.segments();
    let mut hasher = Sha256::new();
    for conversation in dataset.conversations() {
        hasher.update((conversation.turns.len() as u64).to_le_bytes());
        for turn in &conversation.turns {
            hasher.update((turn.content.len() as u64).to_le_bytes());
            for group in &turn.content {
                hasher.update(format!("{:?}", group.kind));
                hasher.update((group.name.len() as u64).to_le_bytes());
                hasher.update(group.name.as_bytes());
                hasher.update((group.uuids.len() as u64).to_le_bytes());
                for uuid in &group.uuids {
                    hasher.update((uuid.len() as u64).to_le_bytes());
                    hasher.update(uuid.as_bytes());
                }
                hasher.update((group.handles.len() as u64).to_le_bytes());
                for handle in &group.handles {
                    let node = store.node(*handle).expect("interned handle resolves");
                    let bytes = node
                        .bytes
                        .map(|view| store.bytes(view).expect("interned bytes resolve"))
                        .unwrap_or(&[]);
                    hasher.update((bytes.len() as u64).to_le_bytes());
                    hasher.update(bytes);
                }
            }
        }
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// **The assertion this probe exists for.** Composing more conversations from
/// the same pool entry must not allocate more text: every conversation
/// references the one interned segment.
///
/// The measured quantity is the *interaction* of prompt size and conversation
/// count. For each conversation count, compose the same fixture with a large
/// and with a tiny pool text; the difference is the cost of one large entry —
/// source copies plus one interned segment — and is independent of how many
/// conversations were composed. Both fixed costs cancel: parsing the source is
/// identical at 8 and 64 conversations, and per-conversation structural
/// bookkeeping is identical between the large and the tiny text. What remains
/// must be flat. A per-conversation copy of the sampled text makes the
/// large-text difference grow by exactly one copy per extra conversation.
#[tokio::test]
async fn random_pool_text_fan_out_does_not_copy_the_pool_entry_per_conversation() {
    let (few_large_allocations, few_large_bytes) =
        compose_receipt(FEW_CONVERSATIONS, POOL_TEXT_BYTES).await;
    let (few_small_allocations, few_small_bytes) =
        compose_receipt(FEW_CONVERSATIONS, SMALL_POOL_TEXT_BYTES).await;
    let (many_large_allocations, many_large_bytes) =
        compose_receipt(MANY_CONVERSATIONS, POOL_TEXT_BYTES).await;
    let (many_small_allocations, many_small_bytes) =
        compose_receipt(MANY_CONVERSATIONS, SMALL_POOL_TEXT_BYTES).await;

    let few_text_cost = few_large_bytes.saturating_sub(few_small_bytes);
    let many_text_cost = many_large_bytes.saturating_sub(many_small_bytes);
    // With the text borrowed, one large entry costs the same at either
    // conversation count, so this is ~0.
    let fan_out_bytes = many_text_cost.saturating_sub(few_text_cost);
    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        json!({
            "path": "random_pool_compose_text_fan_out",
            "pool_text_bytes": POOL_TEXT_BYTES,
            "small_pool_text_bytes": SMALL_POOL_TEXT_BYTES,
            "few_conversations": FEW_CONVERSATIONS,
            "few_large_allocations": few_large_allocations,
            "few_large_allocated_bytes": few_large_bytes,
            "few_small_allocations": few_small_allocations,
            "few_small_allocated_bytes": few_small_bytes,
            "few_text_cost_bytes": few_text_cost,
            "many_conversations": MANY_CONVERSATIONS,
            "many_large_allocations": many_large_allocations,
            "many_large_allocated_bytes": many_large_bytes,
            "many_small_allocations": many_small_allocations,
            "many_small_allocated_bytes": many_small_bytes,
            "many_text_cost_bytes": many_text_cost,
            "fan_out_bytes": fan_out_bytes,
            "extra_conversations": MANY_CONVERSATIONS - FEW_CONVERSATIONS,
        })
    );

    // Four copies of the pool text is far more than the (constant) source-copy
    // cost and far less than one copy per extra conversation.
    let allowance = 4 * POOL_TEXT_BYTES as u64;
    assert!(
        fan_out_bytes < allowance,
        "the cost of one {POOL_TEXT_BYTES}-byte pool entry grew by {fan_out_bytes} \
         bytes when the conversation count rose from {FEW_CONVERSATIONS} to \
         {MANY_CONVERSATIONS} (allowance {allowance}). Borrowed sampled text keeps \
         that difference flat; copying it adds one entry per extra conversation, \
         which is {} bytes. Each conversation must reference the interned text, \
         not duplicate it.",
        (MANY_CONVERSATIONS - FEW_CONVERSATIONS) as u64 * POOL_TEXT_BYTES as u64,
    );
}

/// The composed content of a five-entry pool sampled with replacement is
/// byte-identical before and after the borrowing change. The digest covers
/// conversation order, group metadata, and the exact interned bytes, so any
/// change in which entry was drawn, in what order, or in the interned text
/// moves it.
#[tokio::test]
async fn composed_random_pool_content_checksum_is_pinned() {
    assert_eq!(
        configured_runtime_rng_backend(),
        RuntimeRngBackend::Python,
        "the pinned digest was recorded under the default oracle-compatible \
         backend; unset AIPERF_RNG_BACKEND (or select `python`) to re-check it"
    );
    let source = DatasetSource::Inline(json!({
        "queries": [
            {"text": "alpha"},
            {"text": "beta"},
            {"text": "gamma"},
            {"text": "delta"},
            {"text": "epsilon"},
        ]
    }));
    let config = compose_config(MANY_CONVERSATIONS);
    let dataset = registry()
        .build_dataset(
            Some("random_pool"),
            &LoadConfig::new(source),
            &config,
            &ZeroTokenTokenizer,
        )
        .await
        .expect("compose the random_pool fixture");
    assert_eq!(dataset.conversations().len(), MANY_CONVERSATIONS);

    let checksum = content_sha256(&dataset);
    println!("AIPERF_RANDOM_POOL_CONTENT_SHA256 {checksum}");
    assert_eq!(checksum, COMPOSED_CONTENT_SHA256);
}
