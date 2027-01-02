// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JSON decode A/B: the byte-slice entry point against the `&str` entry point.
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench dataset_json_decode_ab
//! ```
//!
//! `serde_json::from_slice` drives `SliceRead`, whose `parse_str` validates
//! UTF-8 for every string it borrows (`read.rs`, `as_str` ->
//! `str::from_utf8`). `serde_json::from_str` drives `StrRead`, which delegates
//! to the same `SliceRead` scanner but returns the borrowed bytes with
//! `str::from_utf8_unchecked`, because a `&str` input already carries the
//! guarantee. Everything else — the escape scan, the control-character
//! rejection, the `\u` escape checks — is identical: both call
//! `parse_str_bytes(scratch, true, ..)`.
//!
//! So the only question this bench answers is what the per-string UTF-8
//! validation costs, and whether validating once per line instead is cheaper.
//!
//! Three arms run over the same bytes:
//!
//! * `slice` — `from_slice::<Value>(line)`, the current decode;
//! * `str_hoisted` — `str::from_utf8(line)` once, then `from_str::<Value>`,
//!   the proposed decode;
//! * `str_pre` — `from_str` over a `&str` built before the measured interval,
//!   so the arm carries no UTF-8 validation at all. It is a lower bound, not a
//!   candidate: the product cannot skip the check, only move it.
//!
//! A verification pass decodes the whole corpus with every arm and asserts one
//! content digest, so a leg cannot win by decoding less.
//!
//! Corpora: a built-in size mix (64 B .. 16 KiB of prompt text, ASCII and
//! non-ASCII) plus any real JSONL files named by
//! `AIPERF_JSON_DECODE_CORPUS` (colon-separated paths). Real files are read
//! once, outside every measured interval.
//!
//! Instrument: the allocation count and allocated bytes from the thread-local
//! counting allocator (this bench is single-threaded), collected in a pass with
//! no clock running. Wall clock is
//! collected in a separate pass with the probe inactive, so the two counters
//! never distort each other. On Windows no counting allocator is installed, so
//! the allocation fields are zero there; measure on Linux.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::path::PathBuf;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use serde_json::{Value, json};

#[cfg(not(windows))]
#[path = "support/counting_allocator.rs"]
mod counting_allocator;

/// Timed repetitions per corpus, before the large-corpus reduction.
const ITERATIONS: usize = 12;
/// Untimed repetitions that warm parser and allocator state.
const WARMUP_ITERATIONS: usize = 2;
/// Corpora at or above this size get fewer repetitions; one decode of a
/// multi-hundred-megabyte file is already a stable sample.
const LARGE_CORPUS_BYTES: u64 = 64 * 1024 * 1024;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown json_decode_ab argument");
    }

    for corpus in corpora() {
        measure(&corpus);
    }
}

/// One corpus: a label and the JSONL lines to decode.
struct Corpus {
    label: String,
    lines: Vec<Vec<u8>>,
}

fn corpora() -> Vec<Corpus> {
    let mut corpora = vec![synthetic_corpus()];
    if let Ok(paths) = std::env::var("AIPERF_JSON_DECODE_CORPUS") {
        for path in paths.split(':').filter(|path| !path.is_empty()) {
            let path = PathBuf::from(path);
            let bytes = std::fs::read(&path).expect("read a corpus file");
            let lines = bytes
                .split(|byte| *byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(<[u8]>::to_vec)
                .collect();
            corpora.push(Corpus {
                label: format!("real:{}", path.display()),
                lines,
            });
        }
    }
    corpora
}

/// A deterministic size mix: five prompt sizes, ASCII and non-ASCII.
fn synthetic_corpus() -> Corpus {
    let mut lines = Vec::new();
    for size in [64_usize, 256, 1024, 4096, 16_384] {
        for non_ascii in [false, true] {
            for index in 0..8 {
                let mut text = format!("row {index:04} ");
                while text.len() < size {
                    text.push_str("lorem ipsum dolor sit amet consectetur adipiscing elit ");
                }
                if non_ascii {
                    text.push_str(" — ünïcödé ✓");
                }
                lines.push(
                    json!({
                        "model": "bench-model",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": text}],
                    })
                    .to_string()
                    .into_bytes(),
                );
            }
        }
    }
    Corpus {
        label: "synthetic:size-mix".to_string(),
        lines,
    }
}

/// The three decode strategies.
#[derive(Clone, Copy)]
enum Arm {
    Slice,
    StrHoisted,
    StrPre,
}

impl Arm {
    const ALL: [Arm; 3] = [Arm::Slice, Arm::StrHoisted, Arm::StrPre];

    fn name(self) -> &'static str {
        match self {
            Arm::Slice => "slice",
            Arm::StrHoisted => "str_hoisted",
            Arm::StrPre => "str_pre",
        }
    }

    fn decode(self, line: &[u8], pre: &str) -> Value {
        match self {
            Arm::Slice => serde_json::from_slice(line).expect("decode the line"),
            Arm::StrHoisted => {
                let text = std::str::from_utf8(line).expect("the corpus is UTF-8");
                serde_json::from_str(text).expect("decode the line")
            }
            Arm::StrPre => serde_json::from_str(pre).expect("decode the line"),
        }
    }
}

/// Content digest of a decoded value, so every arm must decode the same thing.
///
/// Walks the value instead of re-serializing it: the digest has to be cheap
/// enough to run over a multi-hundred-megabyte corpus while still changing if
/// any string content or structure changes.
fn digest(value: &Value, hasher: &mut blake3::Hasher) {
    match value {
        Value::Null => {
            hasher.update(b"n");
        }
        Value::Bool(flag) => {
            hasher.update(if *flag { b"t" } else { b"f" });
        }
        Value::Number(number) => {
            hasher.update(number.to_string().as_bytes());
        }
        Value::String(text) => {
            hasher.update(b"s");
            hasher.update(&(text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        Value::Array(items) => {
            hasher.update(b"a");
            hasher.update(&(items.len() as u64).to_le_bytes());
            for item in items {
                digest(item, hasher);
            }
        }
        Value::Object(map) => {
            hasher.update(b"o");
            hasher.update(&(map.len() as u64).to_le_bytes());
            for (key, item) in map {
                hasher.update(&(key.len() as u64).to_le_bytes());
                hasher.update(key.as_bytes());
                digest(item, hasher);
            }
        }
    }
}

fn corpus_digest(corpus: &Corpus, arm: Arm, pre: &[&str]) -> u64 {
    let mut hasher = blake3::Hasher::new();
    for (line, pre) in corpus.lines.iter().zip(pre) {
        digest(&arm.decode(line, pre), &mut hasher);
    }
    let finished = hasher.finalize();
    u64::from_le_bytes(finished.as_bytes()[..8].try_into().expect("8 bytes"))
}

fn measure(corpus: &Corpus) {
    let bytes: u64 = corpus.lines.iter().map(|line| line.len() as u64).sum();
    let lines = corpus.lines.len() as u64;
    let pre: Vec<&str> = corpus
        .lines
        .iter()
        .map(|line| std::str::from_utf8(line).expect("the corpus is UTF-8"))
        .collect();

    // Verification pass: every arm must produce the same content digest.
    let expected = corpus_digest(corpus, Arm::Slice, &pre);
    for arm in [Arm::StrHoisted, Arm::StrPre] {
        assert_eq!(
            expected,
            corpus_digest(corpus, arm, &pre),
            "{}:{} changed the decoded content",
            corpus.label,
            arm.name()
        );
    }

    for _ in 0..WARMUP_ITERATIONS {
        for arm in Arm::ALL {
            for (line, pre) in corpus.lines.iter().zip(&pre) {
                std::hint::black_box(arm.decode(line, pre));
            }
        }
    }

    let iterations = if bytes >= LARGE_CORPUS_BYTES {
        (ITERATIONS / 3).max(3)
    } else {
        ITERATIONS
    };

    // Timing pass: no allocation probe is active, so the counters cost nothing.
    let mut nanoseconds = [0_u128; 3];
    for _ in 0..iterations {
        for (index, arm) in Arm::ALL.into_iter().enumerate() {
            let started = Instant::now();
            for (line, pre) in corpus.lines.iter().zip(&pre) {
                std::hint::black_box(arm.decode(line, pre));
            }
            nanoseconds[index] += started.elapsed().as_nanos();
        }
    }

    // Allocation pass: no clock is running, so the probe cannot distort it.
    let mut allocation_count = [0_u64; 3];
    let mut allocated_bytes = [0_u64; 3];
    for _ in 0..iterations {
        for (index, arm) in Arm::ALL.into_iter().enumerate() {
            let probe = AllocationProbe::start();
            for (line, pre) in corpus.lines.iter().zip(&pre) {
                std::hint::black_box(arm.decode(line, pre));
            }
            let sample = probe.finish();
            allocation_count[index] += sample.allocation_count;
            allocated_bytes[index] += sample.allocated_bytes;
        }
    }

    for (index, arm) in Arm::ALL.into_iter().enumerate() {
        let nanoseconds_per_iteration = nanoseconds[index] as f64 / iterations as f64;
        println!(
            "{}",
            json!({
                "corpus": corpus.label,
                "arm": arm.name(),
                "lines": lines,
                "bytes": bytes,
                "iterations": iterations,
                "allocation_count": allocation_count[index] / iterations as u64,
                "allocated_bytes": allocated_bytes[index] / iterations as u64,
                "nanoseconds": nanoseconds_per_iteration,
                "ns_per_byte": nanoseconds_per_iteration / bytes as f64,
                "checksum": expected,
            })
        );
    }
}
