// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load cost of the tokenizer crate's public encode entry points.
//!
//! One sample is one complete pass over a fixed corpus through the real public
//! entry point — never an internal helper:
//!
//! - `encoder_warm` drives [`TextTokenizer::create_encoder`] (the dataset-build
//!   path) with one persistent encoder over a repeated corpus, which is the
//!   steady state of a synthetic build: the same prompt fragments recur across
//!   requests, so the piece tables are warm.
//! - `encoder_cold` drives the same entry point with a fresh encoder over a
//!   disjoint batch of texts each sample, so every piece is a miss and the
//!   full encode path runs.
//! - `tokenizer_encode` drives [`TextTokenizer::encode`] directly, the
//!   post-response count path (`count` defaults to `encode().len()`).
//! - `encoder_long_pieces` is `encoder_warm` over text with unbroken runs
//!   longer than the piece-cache admission bound, where a piece can never be
//!   retained by either table.
//!
//! Primary instrument: allocation count and allocated bytes from the shared
//! counting global allocator, taken over the whole pass. They are deterministic
//! integers, so a before/after comparison is airtight.
//!
//! Wall-clock nanoseconds are reported as the median of repeated samples on the
//! same binary. The median, not the mean: one scheduling hiccup on a shared
//! cluster moves the mean and leaves the median alone. Allocation counts are a
//! proxy for allocator pressure, not a speed measurement, so a claim of a
//! speedup is read from `median_ns` alone.
//!
//! `checksum` folds every produced token id in order, so an optimization that
//! changes any id fails the run instead of silently "winning". Tokenization is
//! correctness-critical: an id change is a regression, not a trade-off.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-core --features test-util --bench tokenizers_encode_whole_load
//! ```
//!
//! Prints exactly one JSON line per case.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

use std::hint::black_box;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::{TiktokenEncoding, TiktokenTokenizer};

/// Texts encoded per sample.
const CORPUS_TEXTS: usize = 64;
/// Measured samples per case.
const ITERATIONS: usize = 100;
/// Discarded samples before measuring.
const WARMUP: usize = 5;
/// Disjoint batches available to the cold case.
const COLD_BATCHES: usize = 64;

/// Words of a plausible benchmark prompt corpus. Repetition across texts is
/// deliberate: a synthetic dataset reuses the same vocabulary in every request.
const WORDS: &[&str] = &[
    "the",
    "system",
    "message",
    "user",
    "assistant",
    "request",
    "response",
    "token",
    "model",
    "latency",
    "throughput",
    "benchmark",
    "profile",
    "dataset",
    "prompt",
    "output",
    "input",
    "sequence",
    "length",
    "context",
    "window",
    "cache",
    "memory",
    "compute",
    "network",
    "client",
    "server",
    "queue",
    "stream",
    "batch",
    "sample",
    "metric",
    "percentile",
    "average",
    "median",
    "distribution",
    "error",
    "retry",
    "timeout",
    "worker",
    "cluster",
    "node",
    "gpu",
    "inference",
    "generation",
    "completion",
    "embedding",
    "vector",
];

/// Deterministic LCG so every run and every build sees the same corpus.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize
    }
}

/// Build `count` space-separated word texts of 40..80 words each.
fn word_corpus(seed: u64, count: usize) -> Vec<String> {
    let mut rng = Lcg(seed);
    (0..count)
        .map(|_| {
            let words = 40 + rng.next() % 40;
            let mut text = String::with_capacity(words * 8);
            for index in 0..words {
                if index > 0 {
                    text.push(' ');
                }
                text.push_str(WORDS[rng.next() % WORDS.len()]);
            }
            text.push('.');
            text
        })
        .collect()
}

/// Texts whose pieces exceed the 256-byte piece-cache admission bound: long
/// unbroken runs (base64-shaped payloads, long identifiers) that no table can
/// retain, so every sample re-encodes them.
fn long_piece_corpus(count: usize) -> Vec<String> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut rng = Lcg(0xC0FFEE);
    (0..count)
        .map(|_| {
            let mut text = String::with_capacity(1024);
            for word in 0..4 {
                if word > 0 {
                    text.push(' ');
                }
                for _ in 0..(300 + rng.next() % 200) {
                    text.push(ALPHABET[rng.next() % ALPHABET.len()] as char);
                }
            }
            text.push('.');
            text
        })
        .collect()
}

/// Fold every token id, in order, into one checksum.
fn fold(checksum: &mut u64, ids: &[u32]) {
    for id in ids {
        *checksum ^= u64::from(*id);
        *checksum = checksum.wrapping_mul(0x100_0000_01b3);
    }
    *checksum ^= ids.len() as u64;
    *checksum = checksum.wrapping_mul(0x100_0000_01b3);
}

/// Whether an on/off environment flag is set.
fn env_flag(name: &str) -> bool {
    match std::env::var_os(name) {
        Some(value) => {
            let value = value.as_encoded_bytes();
            let value = value.trim_ascii();
            value.eq_ignore_ascii_case(b"1")
                || value.eq_ignore_ascii_case(b"true")
                || value.eq_ignore_ascii_case(b"yes")
                || value.eq_ignore_ascii_case(b"on")
        }
        None => false,
    }
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Measure one case. `run` returns `(checksum, key)`: the checksum of every
/// token id produced by one pass, and the identity of the input batch that
/// produced it. A case that varies its input between passes returns a distinct
/// key per batch, so each batch's checksum is pinned on first sight and every
/// later pass over that batch must reproduce it.
fn measure(case: &str, texts_per_pass: usize, mut run: impl FnMut() -> (u64, u64)) {
    let mut expected: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
    for pass in 0..WARMUP {
        let (checksum, key) = run();
        match expected.get(&key) {
            None => {
                expected.insert(key, checksum);
            }
            Some(previous) => {
                assert_eq!(
                    checksum, *previous,
                    "warmup pass {pass} drifted for batch {key}"
                );
            }
        }
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut elapsed_ns = Vec::with_capacity(ITERATIONS);

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by probe overhead.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..ITERATIONS {
        let (checksum, key) = if elapsed_with_probe {
            // Diagnostic: the allocation probe is active while the encode is
            // timed.
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let (checksum, key) = black_box(run());
            elapsed_ns.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
            let _ = probe.finish();
            (checksum, key)
        } else {
            let started = Instant::now();
            let (checksum, key) = black_box(run());
            elapsed_ns.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
            (checksum, key)
        };
        match expected.get(&key) {
            None => {
                expected.insert(key, checksum);
            }
            Some(previous) => {
                assert_eq!(
                    checksum, *previous,
                    "iteration {iteration} drifted for batch {key}"
                );
            }
        }
    }

    // Allocation pass: the same encodes again, this time counted. Its wall-clock
    // is not reported.
    for iteration in 0..ITERATIONS {
        let probe = AllocationProbe::start();
        let (checksum, key) = black_box(run());
        let sample = probe.finish();
        match expected.get(&key) {
            Some(previous) => assert_eq!(
                checksum, *previous,
                "counted iteration {iteration} drifted for batch {key}"
            ),
            None => panic!("counted iteration {iteration} saw an unpinned batch {key}"),
        }
        allocation_count += sample.allocation_count;
        allocated_bytes += sample.allocated_bytes;
    }

    let median_ns = median(&mut elapsed_ns);
    // Aggregate the pinned per-batch checksums in key order so the printed
    // value is stable regardless of map iteration order.
    let mut keys: Vec<u64> = expected.keys().copied().collect();
    keys.sort_unstable();
    let mut checksum = 0_u64;
    for key in keys {
        checksum ^= expected[&key];
        checksum = checksum.wrapping_mul(0x100_0000_01b3);
    }
    let texts = u64::try_from(texts_per_pass * ITERATIONS).unwrap_or(1);
    println!(
        "{{\"case\":\"{case}\",\"texts\":{texts_per_pass},\"iterations\":{ITERATIONS},\
         \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
         \"allocs_per_text\":{:.3},\"bytes_per_text\":{:.1},\
         \"median_ns\":{median_ns},\"ns_per_text\":{:.1},\"checksum\":{checksum}}}",
        allocation_count as f64 / texts as f64,
        allocated_bytes as f64 / texts as f64,
        median_ns as f64 / texts_per_pass as f64,
    );
}

/// Texts from `AIPERF_BENCH_CORPUS_FILE` (one text per line), when set.
///
/// The synthetic word corpus is a plausible benchmark prompt; a real corpus is
/// what a catalog key actually encodes. Math and LaTeX text splits into many
/// short pieces, so its per-byte cost on the pinned path is not the word
/// corpus's, and the publication break-even moves with it.
fn corpus_from_env() -> Option<Vec<String>> {
    let path = std::env::var_os("AIPERF_BENCH_CORPUS_FILE")?;
    let bytes = std::fs::read(&path).expect("corpus file is readable");
    let text = String::from_utf8(bytes).expect("corpus file is UTF-8");
    let texts: Vec<String> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_owned)
        .collect();
    assert!(!texts.is_empty(), "corpus file has no non-empty lines");
    Some(texts)
}

/// The built-in encoding named by `AIPERF_BENCH_ENCODING`, defaulting to o200k.
fn encoding_from_env() -> TiktokenEncoding {
    match std::env::var("AIPERF_BENCH_ENCODING").as_deref() {
        Ok("cl100k_base") => TiktokenEncoding::Cl100kBase,
        Ok("o200k_base") | Err(_) => TiktokenEncoding::O200kBase,
        Ok(other) => panic!("unsupported AIPERF_BENCH_ENCODING {other:?}"),
    }
}

/// The one-pass measurement mode named by `AIPERF_BENCH_SINGLE_PASS`.
///
/// A dataset build encodes its corpus exactly once. The multi-case suite below
/// repeats a corpus a hundred times, which amortizes a one-time publication
/// over those passes and cannot show what a single build pays. `time` measures
/// the first pass without the allocation probe active; `alloc` measures the
/// first pass with it active. Each is a fresh process, so the measured pass is
/// the first pass in both.
fn single_pass_mode() -> Option<&'static str> {
    match std::env::var("AIPERF_BENCH_SINGLE_PASS").as_deref() {
        Ok("time") => Some("time"),
        Ok("alloc") => Some("alloc"),
        Ok("") | Err(_) => None,
        Ok(other) => panic!("unsupported AIPERF_BENCH_SINGLE_PASS {other:?}"),
    }
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    // A built-in encoding needs no network or model assets, so the receipt is
    // reproducible on any host. Construction is outside every measured region.
    let tokenizer = TiktokenTokenizer::new(encoding_from_env());
    // Production publishes the rank table inside the dataset build, through the
    // `prepare_batch_for` seam the composer's count prepass calls. Every case
    // below is therefore the path a served request actually takes. Without this
    // the bench measures the unprepared fallback, which a built dataset never
    // reaches, and the linear-time encoder is never exercised at all.
    //
    // `AIPERF_BENCH_UNPREPARED=1` skips the publication so the same binary can
    // report the pinned fallback beside the linear-time path. That is the state
    // a single-build invocation whose corpus never states its total actually
    // runs in: no composer seam publishes the table, so every encode takes the
    // pinned dependency path.
    let unprepared = env_flag("AIPERF_BENCH_UNPREPARED");
    if !unprepared {
        // The publication is a one-time process cost that every later encode
        // avoids. Report it so a corpus can be compared against the break-even
        // instead of assuming the gate's constant fits this corpus's shape.
        let probe = AllocationProbe::start();
        let started = Instant::now();
        tokenizer.prepare_encode_path(usize::MAX);
        let publication_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let publication = probe.finish();
        println!(
            "{{\"case\":\"publication\",\"ns\":{publication_ns},\
             \"allocation_count\":{},\"allocated_bytes\":{}}}",
            publication.allocation_count, publication.allocated_bytes
        );
    }
    let corpus = corpus_from_env().unwrap_or_else(|| word_corpus(0x5EED, CORPUS_TEXTS));
    let corpus_texts = corpus.len();
    let corpus_bytes: usize = corpus.iter().map(String::len).sum();
    eprintln!(
        "corpus: texts={corpus_texts} bytes={corpus_bytes} prepared={}",
        !unprepared
    );

    // One-pass whole-load receipt: the corpus is encoded exactly once, as a
    // dataset build does, so a one-time publication is inside the measured
    // pass instead of amortized across a hundred repeats.
    if let Some(mode) = single_pass_mode() {
        let mut checksum = 0_u64;
        let (median_ns, allocation_count, allocated_bytes) = if mode == "time" {
            let started = Instant::now();
            for text in &corpus {
                fold(&mut checksum, &tokenizer.encode(text).expect("encode"));
            }
            (
                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                0,
                0,
            )
        } else {
            let probe = AllocationProbe::start();
            for text in &corpus {
                fold(&mut checksum, &tokenizer.encode(text).expect("encode"));
            }
            let sample = probe.finish();
            (0, sample.allocation_count, sample.allocated_bytes)
        };
        let texts = u64::try_from(corpus_texts).unwrap_or(1);
        println!(
            "{{\"case\":\"tokenizer_encode_single_pass\",\"mode\":\"{mode}\",\
             \"texts\":{corpus_texts},\"corpus_bytes\":{corpus_bytes},\
             \"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\
             \"allocs_per_text\":{:.3},\"median_ns\":{median_ns},\
             \"ns_per_text\":{:.1},\"checksum\":{checksum}}}",
            allocation_count as f64 / texts as f64,
            median_ns as f64 / texts as f64,
        );
        return;
    }

    let long_corpus = long_piece_corpus(CORPUS_TEXTS);

    // Steady state of a dataset build: one encoder, the same corpus each pass.
    let mut warm = tokenizer
        .create_encoder()
        .expect("builtin exposes an encoder");
    measure("encoder_warm", corpus_texts, || {
        let mut checksum = 0_u64;
        for text in &corpus {
            fold(&mut checksum, &warm.encode(text).expect("encode"));
        }
        (checksum, 0)
    });

    // Cold path: a fresh encoder over a disjoint batch each pass, so no piece
    // is served from either table.
    let cold_batches: Vec<Vec<String>> = (0..COLD_BATCHES)
        .map(|batch| word_corpus(0xABCD_0000 + batch as u64, CORPUS_TEXTS))
        .collect();
    let mut batch_index = 0_usize;
    measure("encoder_cold", CORPUS_TEXTS, || {
        let key = batch_index % COLD_BATCHES;
        let batch = &cold_batches[key];
        batch_index += 1;
        let mut encoder = tokenizer
            .create_encoder()
            .expect("builtin exposes an encoder");
        let mut checksum = 0_u64;
        for text in batch {
            fold(&mut checksum, &encoder.encode(text).expect("encode"));
        }
        (checksum, key as u64)
    });

    // Post-response count path: the tokenizer's own encode, no piece tables.
    measure("tokenizer_encode", corpus_texts, || {
        let mut checksum = 0_u64;
        for text in &corpus {
            fold(&mut checksum, &tokenizer.encode(text).expect("encode"));
        }
        (checksum, 0)
    });

    // Count-only path: what a composer that keeps only each text's token count
    // calls. `count` defaults to `encode().len()`, so this case pins whether a
    // backend that can count without materializing the id vector actually does.
    measure("tokenizer_count", corpus_texts, || {
        let mut checksum = 0_u64;
        for text in &corpus {
            let count = tokenizer.count(text).expect("count");
            fold(
                &mut checksum,
                &[u32::try_from(count).expect("count fits u32")],
            );
        }
        (checksum, 0)
    });

    // Pieces longer than the admission bound can never be retained.
    let mut long_warm = tokenizer
        .create_encoder()
        .expect("builtin exposes an encoder");
    measure("encoder_long_pieces", CORPUS_TEXTS, || {
        let mut checksum = 0_u64;
        for text in &long_corpus {
            fold(&mut checksum, &long_warm.encode(text).expect("encode"));
        }
        (checksum, 0)
    });
}
