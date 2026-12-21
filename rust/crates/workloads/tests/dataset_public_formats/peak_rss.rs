// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Peak-RSS retention proof for the ShareGPT corpus encode.
//!
//! Its own test binary, installing the system-backed counting allocator
//! (`aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator`): the
//! kernel peak RSS it asserts on must measure what the composer retains, not a
//! retaining arena allocator's high-water mark. The crate's other test binaries
//! keep the mimalloc-backed counting allocator (`src/test_counting_allocator.rs`)
//! for their allocation-count probes, which do not depend on the backend.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[cfg(target_os = "linux")]
use aiperf_core::host_probe::process_memory::ProcessMemorySnapshot;
#[cfg(target_os = "linux")]
use aiperf_core::model::exchange::{TextTokenizer, TokenizerError, TokenizerResult};
#[cfg(target_os = "linux")]
use aiperf_core::rng::RngRoot;
#[cfg(target_os = "linux")]
use aiperf_core::segment_store::LayeredSegmentBuilder;
#[cfg(target_os = "linux")]
use aiperf_workloads::dataset::loaders::LoaderRegistry;
#[cfg(target_os = "linux")]
use aiperf_workloads::dataset::loaders::compose::{ComposeConfig, SessionIdGenerator};
#[cfg(target_os = "linux")]
use aiperf_workloads::dataset::public_formats::BuiltinPublicDatasetFormats;
#[cfg(target_os = "linux")]
use serde_json::json;

#[global_allocator]
static TEST_ALLOCATOR: aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator =
    aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator::new();

/// Texts per ShareGPT tokenizer batch, mirroring the composer's private
/// `SHAREGPT_TOKENIZER_BATCH_SIZE`; used only to size the failure message.
#[cfg(target_os = "linux")]
const SHAREGPT_TOKENIZER_BATCH_TEXTS: usize = 4096;

/// Token ids the stand-in emits per text.
///
/// Dense enough that a corpus's retained token bytes exceed its own text bytes
/// by more than two orders of magnitude, so the peak reflects token retention
/// rather than the fixtures' strings.
#[cfg(target_os = "linux")]
const DENSE_TOKENS_PER_TEXT: usize = 1_000;

#[cfg(target_os = "linux")]
fn dense_token_vector() -> Vec<u32> {
    vec![7; DENSE_TOKENS_PER_TEXT]
}

/// A stand-in that spares the fixture a real BPE pass while still allocating
/// one owned token vector per text, which is what the retention bound is about.
#[cfg(target_os = "linux")]
struct DenseTokenTokenizer;

#[cfg(target_os = "linux")]
impl TextTokenizer for DenseTokenTokenizer {
    fn encode(&self, _text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(dense_token_vector())
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        Ok((0..texts.len()).map(|_| dense_token_vector()).collect())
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
        "dense-token"
    }
}

/// Rows and pairs per row in the peak-retention fixture.
///
/// 2,000 rows × 10 pairs is 40,000 texts — ten tokenizer batches — while the
/// per-row compose state (conversations, prepared pairs, segment nodes) stays
/// small, so retained token vectors dominate the measured peak.
#[cfg(target_os = "linux")]
const SHAREGPT_PEAK_ROWS: usize = 2_000;
#[cfg(target_os = "linux")]
const SHAREGPT_PEAK_PAIRS: usize = 10;

/// Explicit rows, so the corpus is fully materialized before the baseline peak
/// is read and only the compose stage is measured.
#[cfg(target_os = "linux")]
fn sharegpt_memory_rows(count: usize) -> Vec<aiperf_workloads::dataset::loader::RawRow> {
    (0..count)
        .map(|index| {
            let conversations = (0..SHAREGPT_PEAK_PAIRS)
                .flat_map(|pair| {
                    [
                        json!({"from":"human","value":format!("prompt {index} {pair}")}),
                        json!({"from":"gpt","value":format!("completion {index} {pair}")}),
                    ]
                })
                .collect::<Vec<_>>();
            aiperf_workloads::dataset::loader::RawRow {
                value: json!({"conversations": conversations}),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                source_scope: None,
                origin: aiperf_workloads::dataset::loader::RowOrigin::Inline { index },
            }
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn peak_rss_kib() -> u64 {
    ProcessMemorySnapshot::read_current()
        .expect("procfs process memory is readable")
        .peak_rss_kib
        .expect("Linux reports the kernel peak RSS")
}

/// The corpus encode retains one tokenizer batch, not the whole corpus.
///
/// At 40,000 texts × 1,000 token IDs, retaining every vector in one
/// `Vec<Vec<u32>>` needs about 153 MiB. Consuming batches as they encode
/// retains one 4096-text batch, about 16 MiB. Both strategies allocate
/// the same vectors; their lifetimes differ. Kernel peak RSS, rather
/// than allocation count, distinguishes those bounds.
#[cfg(target_os = "linux")]
#[test]
fn sharegpt_compose_peak_rss_stays_bounded_by_one_tokenizer_batch() {
    const BOUND_KIB: u64 = 64 * 1024;
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::sharegpt_compose_peak_rss_stays_bounded_by_one_tokenizer_batch"
        ),
        &[],
    ) {
        return;
    }

    let mut registry = LoaderRegistry::new();
    BuiltinPublicDatasetFormats::apply(&mut registry).expect("register the public formats");
    let composer = &registry.get("sharegpt").expect("sharegpt format").composer;

    let rows = sharegpt_memory_rows(SHAREGPT_PEAK_ROWS);
    let config = ComposeConfig::new("model", RngRoot::new(Some(5)));
    let mut segments = LayeredSegmentBuilder::new();
    let mut session_ids = SessionIdGenerator::new("session");
    let baseline_kib = peak_rss_kib();

    let conversations = composer
        .compose(
            rows,
            &config,
            &DenseTokenTokenizer,
            &mut segments,
            &mut aiperf_core::segment_store::program::ProgramBuilder::new(),
            &mut session_ids,
        )
        .unwrap();

    let grown_kib = peak_rss_kib().saturating_sub(baseline_kib);
    assert_eq!(conversations.len(), SHAREGPT_PEAK_ROWS);
    assert_eq!(conversations[0].turns.len(), SHAREGPT_PEAK_PAIRS);
    assert_eq!(
        conversations[0].turns[0].input_tokens,
        Some(DENSE_TOKENS_PER_TEXT as u64)
    );
    assert!(
        grown_kib < BOUND_KIB,
        "ShareGPT compose grew peak RSS by {grown_kib} KiB; one tokenizer batch is \
         ~{} KiB, so this retained the whole corpus instead of one batch",
        SHAREGPT_TOKENIZER_BATCH_TEXTS * DENSE_TOKENS_PER_TEXT * std::mem::size_of::<u32>() / 1024
    );
}
