// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ASR whole-load calibration: `cargo bench -p aiperf-workloads --bench dataset_asr_load_whole`.
//!
//! Measures the exact public entry point production uses for the `hf_asr`
//! format id: [`LoaderRegistry::build_dataset`], which runs
//! [`HfAsrDatasetLoader`]`::load` and then [`HfAsrComposer`]`::compose` over an
//! in-memory JSONL fixture of PCM16 WAV clips. The loader-only
//! `load_speed` bench does not enter the composer, so it cannot see a change
//! in the composer's per-row audio validation or media framing; this bench
//! does.
//!
//! The receipt is one JSON line:
//!
//! ```text
//! {"format":"hf_asr","rows":N,"fixture_bytes":N,"clip_seconds":[..],
//!  "iterations":N,"allocation_count":..,"allocated_bytes":..,
//!  "allocs_per_row":..,"nanoseconds":..,"ns_per_row":..,"checksum":..}
//! ```
//!
//! Corpus size and shape are override-able so the same receipt can be taken at
//! a small split and at production scale: `AIPERF_ASR_BENCH_ROWS`,
//! `AIPERF_ASR_BENCH_CLIP_SECONDS` (comma-separated mix),
//! `AIPERF_ASR_BENCH_WARMUP`, and `AIPERF_ASR_BENCH_ITERATIONS`. Defaults are
//! the small default split.
//!
//! `AIPERF_ASR_BENCH_REMOTE_MS` authors the fixture as remote `src` URLs and
//! injects a fetcher that answers each URL after that many milliseconds, so the
//! receipt measures the remote-clip path instead of the embedded-bytes path.
//! That is the corpus where per-row fetch latency is visible.
//!
//! Allocation counts are the primary, deterministic instrument; the elapsed
//! nanoseconds are a secondary signal compared only across interleaved runs.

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

use std::sync::Arc;
use std::time::{Duration, Instant};

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::SegmentStore;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::asr::{HfAsrComposer, HfAsrDatasetLoader};
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::json;

/// Rows in the fixture: a plausible small Hugging Face ASR split. Override
/// with `AIPERF_ASR_BENCH_ROWS` to measure a mid- or production-sized corpus.
const DEFAULT_ROWS: usize = 256;
/// Clip lengths cycled across rows, in seconds: the short end of a real ASR
/// corpus at 16 kHz mono PCM16. Override with
/// `AIPERF_ASR_BENCH_CLIP_SECONDS` (comma-separated) to measure one length or
/// a different mix.
const DEFAULT_CLIP_SECONDS: &[usize] = &[1];
const SAMPLE_RATE: u32 = 16_000;
const CHANNELS: u16 = 1;
const TRANSCRIPTION: &str = "a man said that in the middle of the night the door opened";
const DEFAULT_WARMUP_ITERATIONS: u64 = 3;
const DEFAULT_MEASURED_ITERATIONS: u64 = 10;
/// Fixed seed for the dataset RNG root (the fixture does not sample rows).
const RNG_SEED: u64 = 20261104;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let rows = env_usize("AIPERF_ASR_BENCH_ROWS", DEFAULT_ROWS);
    let clip_seconds = env_clip_seconds();
    let warmup_iterations = env_u64("AIPERF_ASR_BENCH_WARMUP", DEFAULT_WARMUP_ITERATIONS);
    let measured_iterations = env_u64("AIPERF_ASR_BENCH_ITERATIONS", DEFAULT_MEASURED_ITERATIONS);
    let remote_delay_ms = env_u64_opt("AIPERF_ASR_BENCH_REMOTE_MS");
    let fixture = fixture(rows, &clip_seconds, remote_delay_ms.is_some());
    assert!(!fixture.is_empty(), "fixture must not be empty");
    let fixture_bytes = fixture.len();

    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(HfAsrDatasetLoader::default()),
            Arc::new(HfAsrComposer),
        ))
        .expect("register hf_asr");
    let mut load = LoadConfig::new(DatasetSource::Bytes(fixture));
    if let Some(delay_ms) = remote_delay_ms {
        load.fetcher = Arc::new(LatencyFetcher::new(
            Duration::from_millis(delay_ms),
            &clip_seconds,
        ));
    }
    let compose = ComposeConfig::new("model", RngRoot::new(Some(RNG_SEED)));
    let tokenizer = TiktokenTokenizer::builtin();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the ASR calibration runtime");

    let load_once = || {
        runtime
            .block_on(registry.build_dataset(Some("hf_asr"), &load, &compose, &tokenizer))
            .expect("hf_asr fixture must load")
    };

    let mut expected_checksum = 0_u64;
    for pass in 0..warmup_iterations {
        let checksum = checksum(&load_once());
        if pass == 0 {
            expected_checksum = checksum;
        } else {
            assert_eq!(
                checksum, expected_checksum,
                "loaded content drifted between warmup passes"
            );
        }
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u64;
    for iteration in 0..measured_iterations {
        // The probe is thread-local: the measured work runs on this thread, so
        // every allocation in the load and compose path is counted.
        let probe = AllocationProbe::start();
        let start = Instant::now();
        let dataset = load_once();
        nanoseconds = nanoseconds
            .checked_add(u64::try_from(start.elapsed().as_nanos()).expect("iteration fits u64"))
            .expect("measured duration fits u64");
        let sample = probe.finish();
        allocation_count = allocation_count
            .checked_add(sample.allocation_count)
            .expect("allocation count fits u64");
        allocated_bytes = allocated_bytes
            .checked_add(sample.allocated_bytes)
            .expect("allocated bytes fit u64");
        assert_eq!(
            checksum(&dataset),
            expected_checksum,
            "loaded content drifted on iteration {iteration}"
        );
    }

    let processed_rows = u64::try_from(rows).expect("row count fits u64") * measured_iterations;
    println!(
        "{}",
        json!({
            "format": "hf_asr",
            "rows": rows,
            "fixture_bytes": fixture_bytes,
            "clip_seconds": clip_seconds,
            "remote_delay_ms": remote_delay_ms,
            "iterations": measured_iterations,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "allocs_per_row": per_row(allocation_count, processed_rows),
            "nanoseconds": nanoseconds,
            "ns_per_row": per_row(nanoseconds, processed_rows),
            "checksum": expected_checksum,
        })
    );
}

/// Read a `usize` override from the environment, falling back to `default`.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer, got {value:?}")),
        Err(_) => default,
    }
}

/// Read a `u64` override from the environment, falling back to `default`.
fn env_u64(name: &str, default: u64) -> u64 {
    env_u64_opt(name).unwrap_or(default)
}

/// Read an optional `u64` override from the environment.
fn env_u64_opt(name: &str) -> Option<u64> {
    let value = std::env::var(name).ok()?;
    Some(
        value
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer, got {value:?}")),
    )
}

/// The clip-length mix, from `AIPERF_ASR_BENCH_CLIP_SECONDS` when set.
fn env_clip_seconds() -> Vec<usize> {
    let Ok(value) = std::env::var("AIPERF_ASR_BENCH_CLIP_SECONDS") else {
        return DEFAULT_CLIP_SECONDS.to_vec();
    };
    let lengths: Vec<usize> = value
        .split(',')
        .map(|part| {
            part.trim()
                .parse()
                .unwrap_or_else(|_| panic!("clip length must be an integer, got {part:?}"))
        })
        .collect();
    assert!(!lengths.is_empty(), "clip length mix must not be empty");
    lengths
}

/// Four-decimal per-row ratio, so the receipt reads the same on every run.
fn per_row(total: u64, rows: u64) -> f64 {
    let ratio = total as f64 / rows as f64;
    (ratio * 10_000.0).round() / 10_000.0
}

/// Stable fold over the composed dataset: conversation ids, per-turn scalars,
/// and the exact stored bytes behind every content handle, so a change in the
/// normalized audio or the framed media payload is visible independent of both
/// counters.
fn checksum(dataset: &Dataset) -> u64 {
    let store: &dyn SegmentStore = dataset.segments().as_ref();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(
        hash,
        u64::try_from(dataset.conversations().len()).expect("count fits u64"),
    );
    for conversation in dataset.conversations() {
        hash = fold_bytes(hash, conversation.session_id.as_str().as_bytes());
        hash = fold(
            hash,
            u64::try_from(conversation.turns.len()).expect("count fits u64"),
        );
        for turn in &conversation.turns {
            hash = fold(hash, turn.input_tokens.unwrap_or(u64::MAX));
            hash = fold(
                hash,
                turn.audio_duration_seconds
                    .map(f64::to_bits)
                    .unwrap_or(u64::MAX),
            );
            for group in &turn.content {
                hash = fold_bytes(hash, format!("{:?}", group.kind).as_bytes());
                hash = fold(
                    hash,
                    u64::try_from(group.handles.len()).expect("count fits u64"),
                );
                for handle in &group.handles {
                    hash = fold_handle(hash, store, *handle);
                }
            }
        }
    }
    hash
}

fn fold_handle(mut hash: u64, store: &dyn SegmentStore, handle: Handle) -> u64 {
    let Some(node) = store.node(handle) else {
        return fold(hash, u64::MAX);
    };
    match node.bytes {
        Some(view) => match store.bytes(view) {
            Ok(bytes) => {
                hash = fold(hash, u64::try_from(bytes.len()).expect("length fits u64"));
                fold_bytes(hash, bytes)
            }
            Err(_) => fold(hash, u64::MAX - 1),
        },
        None => fold(hash, u64::MAX),
    }
}

fn fold(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// In-memory JSONL fixture: `rows` rows of an embedded PCM16 WAV clip and a
/// transcription, the shape a Hugging Face `Audio` column produces. Clip
/// lengths cycle through `clip_seconds`, so a mixed-length corpus exercises
/// the per-row payload copy at more than one size.
///
/// With `remote`, each row instead carries the Hugging Face datasets-server
/// `Audio` shape — a single-element array with a signed `src` URL — and the
/// clip bytes come from [`LatencyFetcher`] when the loader fetches that URL.
fn fixture(rows: usize, clip_seconds: &[usize], remote: bool) -> Bytes {
    let encoded: Vec<String> = clip_seconds
        .iter()
        .map(|seconds| STANDARD.encode(wav_clip(seconds * SAMPLE_RATE as usize)))
        .collect();
    let encoded_len: usize = encoded.iter().map(String::len).sum::<usize>() / encoded.len();
    let mut jsonl = String::with_capacity(rows * (encoded_len + 128));
    for index in 0..rows {
        let row = if remote {
            json!({
                "id": index,
                "audio": [{"src": format!("https://asr.bench.invalid/clip-{index}.wav")}],
                "transcription": TRANSCRIPTION,
            })
        } else {
            json!({
                "id": index,
                "audio": {
                    "bytes": encoded[index % encoded.len()].as_str(),
                    "path": format!("clips/{index:05}.wav"),
                },
                "transcription": TRANSCRIPTION,
            })
        };
        jsonl.push_str(&row.to_string());
        jsonl.push('\n');
    }
    Bytes::from(jsonl)
}

/// A fetcher that answers each remote clip after a fixed delay, so the bench
/// measures the loader's remote-clip path with a controlled per-request
/// latency instead of a network.
struct LatencyFetcher {
    delay: Duration,
    clips: Vec<Bytes>,
}

impl LatencyFetcher {
    fn new(delay: Duration, clip_seconds: &[usize]) -> Self {
        Self {
            delay,
            clips: clip_seconds
                .iter()
                .map(|seconds| Bytes::from(wav_clip(seconds * SAMPLE_RATE as usize)))
                .collect(),
        }
    }

    /// The clip a `.../clip-{index}.wav` URL names, cycling through the mix.
    fn clip(&self, url: &str) -> &Bytes {
        let index: usize = url
            .rsplit('/')
            .next()
            .and_then(|name| name.strip_suffix(".wav"))
            .and_then(|name| name.strip_prefix("clip-"))
            .and_then(|digits| digits.parse().ok())
            .expect("the bench URL names its clip index");
        &self.clips[index % self.clips.len()]
    }
}

#[async_trait::async_trait]
impl DatasetFetcher for LatencyFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::error::Result<Bytes> {
        tokio::time::sleep(self.delay).await;
        Ok(self.clip(url).clone())
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::error::Result<Bytes> {
        self.fetch(url, "", None).await
    }
}

/// One canonical PCM16 WAV clip with deterministic sample data, so the
/// fixture bytes are identical on every host and run.
fn wav_clip(samples: usize) -> Vec<u8> {
    let data_len = samples * 2;
    let align = u32::from(CHANNELS) * 2;
    let mut clip = Vec::with_capacity(44 + data_len);
    clip.extend_from_slice(b"RIFF");
    clip.extend_from_slice(
        &u32::try_from(36 + data_len)
            .expect("fixture clip fits the RIFF size field")
            .to_le_bytes(),
    );
    clip.extend_from_slice(b"WAVEfmt ");
    clip.extend_from_slice(&16_u32.to_le_bytes());
    clip.extend_from_slice(&1_u16.to_le_bytes());
    clip.extend_from_slice(&CHANNELS.to_le_bytes());
    clip.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    clip.extend_from_slice(&(SAMPLE_RATE * align).to_le_bytes());
    clip.extend_from_slice(
        &u16::try_from(align)
            .expect("fixture block alignment fits u16")
            .to_le_bytes(),
    );
    clip.extend_from_slice(&16_u16.to_le_bytes());
    clip.extend_from_slice(b"data");
    clip.extend_from_slice(
        &u32::try_from(data_len)
            .expect("fixture clip fits the RIFF size field")
            .to_le_bytes(),
    );
    let mut state = 0x1234_5678_u32;
    for _ in 0..samples {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sample = (state >> 16) as u16;
        clip.extend_from_slice(&sample.to_le_bytes());
    }
    clip
}
