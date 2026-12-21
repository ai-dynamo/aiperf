// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Per-format load-speed receipt for the synthetic dataset formats.
//!
//! Run with `cargo bench -p aiperf-workloads --bench dataset_synthesis_load_speed`.
//!
//! One JSON line is printed per format id. Each line reports the allocation
//! counters and wall time for a fixed, deterministic fixture, so a branch can be
//! compared against `origin/main` by re-running the same binary inputs. The
//! `checksum` folds the generated text and token ids in generation order: it
//! must be identical on both sides, otherwise the "optimization" changed the
//! generated sequence and is a defect rather than a speedup.
//!
//! Both formats are composed by `crate::dataset::loaders`, which owns the format
//! registration; the per-row work they perform is this crate's prompt
//! generation, which is what this receipt measures. `synthetic` alternates the
//! text path (`generate`) and the raw-token path (`generate_token_ids`) because
//! a run selects one of them wholesale from `requires_raw_token_ids`.
//! `synthetic_rankings` measures one query plus its passages per row.
//!
//! The corpus is tokenized once during setup and excluded from the measured
//! interval; per-row generation is what the counters describe.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::synthesis::{
    CorpusPromptGeneratorFactory, PromptGenerator, PromptGeneratorFactory,
};

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Rows generated per measured iteration.
const ROWS_PER_ITERATION: usize = 300;
/// Unmeasured iterations that warm the tokenizer, caches, and allocator.
const WARMUP_ITERATIONS: usize = 2;
/// Measured iterations; the receipt reports counters over all of them.
const MEASURED_ITERATIONS: usize = 10;
/// Fixed root seed for every generator, so the sequence is reproducible.
const ROOT_SEED: u64 = 0x5EED_1E55;

/// Representative input lengths cycled across rows.
const SYNTHETIC_INPUT_TOKENS: [usize; 5] = [128, 256, 512, 1024, 2048];
const RANKINGS_QUERY_TOKENS: [usize; 3] = [32, 64, 128];
const RANKINGS_PASSAGE_COUNTS: [usize; 3] = [4, 8, 12];
const RANKINGS_PASSAGE_TOKENS: [usize; 3] = [64, 128, 256];

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let tokenizer = TiktokenTokenizer::builtin();
    let prepared = CorpusPromptGeneratorFactory::sonnet()
        .prepare(&tokenizer)
        .expect("tokenize the sonnet corpus");

    for format in Format::ALL {
        let receipt = measure(format, &prepared, &tokenizer);
        println!("{}", receipt.to_json());
    }
}

#[derive(Clone, Copy)]
enum Format {
    Synthetic,
    SyntheticRankings,
}

impl Format {
    const ALL: [Self; 2] = [Self::Synthetic, Self::SyntheticRankings];

    const fn id(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::SyntheticRankings => "synthetic_rankings",
        }
    }

    /// Generate one row, folding its content into `checksum`.
    fn generate_row(
        self,
        generator: &mut dyn PromptGenerator,
        row: usize,
        checksum: &mut u64,
    ) -> Result<(), String> {
        match self {
            Self::Synthetic => {
                let length = SYNTHETIC_INPUT_TOKENS[row % SYNTHETIC_INPUT_TOKENS.len()];
                if row.is_multiple_of(2) {
                    let prompt = generator
                        .generate(length, &[], 1)
                        .map_err(|error| error.to_string())?;
                    fold_bytes(checksum, prompt.text.as_bytes());
                    fold_tokens(checksum, &prompt.tokens);
                } else {
                    let tokens = generator
                        .generate_token_ids(length, &[], 1)
                        .map_err(|error| error.to_string())?;
                    fold_tokens(checksum, &tokens);
                }
            }
            Self::SyntheticRankings => {
                let query_length = RANKINGS_QUERY_TOKENS[row % RANKINGS_QUERY_TOKENS.len()];
                let query = generator
                    .generate(query_length, &[], 1)
                    .map_err(|error| error.to_string())?;
                fold_bytes(checksum, query.text.as_bytes());
                fold_tokens(checksum, &query.tokens);
                let passages = RANKINGS_PASSAGE_COUNTS[row % RANKINGS_PASSAGE_COUNTS.len()];
                for passage in 0..passages {
                    let length =
                        RANKINGS_PASSAGE_TOKENS[(row + passage) % RANKINGS_PASSAGE_TOKENS.len()];
                    let generated = generator
                        .generate(length, &[], 1)
                        .map_err(|error| error.to_string())?;
                    fold_bytes(checksum, generated.text.as_bytes());
                    fold_tokens(checksum, &generated.tokens);
                }
            }
        }
        Ok(())
    }
}

struct Receipt {
    format: &'static str,
    iterations: usize,
    allocation_count: u64,
    allocated_bytes: u64,
    allocs_per_row: f64,
    nanoseconds: u128,
    ns_per_row: f64,
    checksum: u64,
}

impl Receipt {
    fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\"format\":\"{}\",\"iterations\":{},\"allocation_count\":{},",
                "\"allocated_bytes\":{},\"allocs_per_row\":{:.6},\"nanoseconds\":{},",
                "\"ns_per_row\":{:.3},\"checksum\":{}}}"
            ),
            self.format,
            self.iterations,
            self.allocation_count,
            self.allocated_bytes,
            self.allocs_per_row,
            self.nanoseconds,
            self.ns_per_row,
            self.checksum,
        )
    }
}

fn measure(
    format: Format,
    prepared: &aiperf_workloads::dataset::synthesis::PreparedCorpusPromptGeneratorFactory,
    tokenizer: &TiktokenTokenizer,
) -> Receipt {
    let mut generator = prepared
        .create(tokenizer, RngRoot::new(Some(ROOT_SEED)))
        .expect("create the prompt generator");

    let mut discarded = 0_u64;
    for _ in 0..WARMUP_ITERATIONS {
        for row in 0..ROWS_PER_ITERATION {
            format
                .generate_row(generator.as_mut(), row, &mut discarded)
                .expect("warmup generation");
        }
    }

    let mut checksum = FNV_OFFSET_BASIS;
    let probe = AllocationProbe::start();
    let started = Instant::now();
    for _ in 0..MEASURED_ITERATIONS {
        for row in 0..ROWS_PER_ITERATION {
            format
                .generate_row(generator.as_mut(), row, &mut checksum)
                .expect("measured generation");
        }
    }
    let nanoseconds = started.elapsed().as_nanos();
    let sample = probe.finish();

    let rows = (MEASURED_ITERATIONS * ROWS_PER_ITERATION) as f64;
    Receipt {
        format: format.id(),
        iterations: MEASURED_ITERATIONS,
        allocation_count: sample.allocation_count,
        allocated_bytes: sample.allocated_bytes,
        allocs_per_row: sample.allocation_count as f64 / rows,
        nanoseconds,
        ns_per_row: nanoseconds as f64 / rows,
        checksum,
    }
}

/// FNV-1a over raw bytes; stable across platforms and Rust versions.
fn fold_bytes(checksum: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *checksum ^= u64::from(byte);
        *checksum = checksum.wrapping_mul(FNV_PRIME);
    }
}

/// Fold token ids in little-endian order so the fold is endianness-independent.
fn fold_tokens(checksum: &mut u64, tokens: &[u32]) {
    for &token in tokens {
        fold_bytes(checksum, &token.to_le_bytes());
    }
}
