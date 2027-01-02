// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ASR dataset load-speed calibration:
//! `cargo bench -p aiperf-workloads --bench dataset_asr_load_speed`.
//!
//! Measures [`HfAsrDatasetLoader`]'s `DatasetLoader::load` over an in-memory
//! JSONL fixture of PCM16 WAV clips and prints one JSON receipt line.
//!
//! Allocation counts are the primary evidence: they are exact integers
//! produced by the counting allocator, so comparing two builds is not
//! sensitive to machine drift on a shared host. Timing is reported as a
//! secondary, interleaved-comparison signal only. The checksum is a stable
//! fold over the loaded rows, so any change in loaded content is detectable
//! independently of both counters.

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

use std::time::Instant;

use aiperf_workloads::dataset::asr::HfAsrDatasetLoader;
use aiperf_workloads::dataset::loader::{DatasetLoader, DatasetSource, LoadConfig, RawRow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use serde_json::json;

/// Rows in the fixture: a plausible small Hugging Face ASR split.
const ROWS: usize = 256;
/// Clips are one second of 16 kHz mono PCM16 — the short end of a real ASR
/// corpus, and large enough that per-row payload copies dominate the cost.
const CLIP_SECONDS: usize = 1;
const SAMPLE_RATE: u32 = 16_000;
const CHANNELS: u16 = 1;
const TRANSCRIPTION: &str = "a man said that in the middle of the night the door opened";
const WARMUP_ITERATIONS: u64 = 3;
const MEASURED_ITERATIONS: u64 = 10;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let config = LoadConfig::new(DatasetSource::Bytes(fixture()));
    let loader = HfAsrDatasetLoader::default();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the ASR calibration runtime");

    for _ in 0..WARMUP_ITERATIONS {
        let rows = runtime
            .block_on(loader.load(&config))
            .expect("warm the ASR loader");
        assert_eq!(rows.len(), ROWS, "fixture produced an unexpected row count");
    }

    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut nanoseconds = 0_u64;
    for _ in 0..MEASURED_ITERATIONS {
        // The probe is thread-local: allocations made on the blocking-pool
        // threads the loader dispatches to are outside both scans, on every
        // build being compared.
        let probe = aiperf_core::host_probe::allocation_probe::AllocationProbe::start();
        let start = Instant::now();
        let rows = runtime
            .block_on(loader.load(&config))
            .expect("load the ASR calibration fixture");
        nanoseconds = nanoseconds
            .checked_add(u64::try_from(start.elapsed().as_nanos()).expect("iteration fits u64"))
            .expect("measured duration fits u64");
        let sample = probe.finish();
        assert_eq!(
            rows.len(),
            ROWS,
            "every iteration must load the whole fixture"
        );
        allocation_count = allocation_count
            .checked_add(sample.allocation_count)
            .expect("allocation count fits u64");
        allocated_bytes = allocated_bytes
            .checked_add(sample.allocated_bytes)
            .expect("allocated bytes fit u64");
    }

    // Outside the measured interval: the fold itself allocates, and it must
    // not enter the counters it is used to interpret.
    let rows = runtime
        .block_on(loader.load(&config))
        .expect("load the ASR calibration fixture for its checksum");
    assert_eq!(rows.len(), ROWS, "checksum load must be the whole fixture");
    let checksum = checksum(&rows);

    let processed_rows = u64::try_from(ROWS).expect("row count fits u64") * MEASURED_ITERATIONS;
    println!(
        "{}",
        json!({
            "format": "asr",
            "iterations": MEASURED_ITERATIONS,
            "allocation_count": allocation_count,
            "allocated_bytes": allocated_bytes,
            "allocs_per_row": per_row(allocation_count, processed_rows),
            "nanoseconds": nanoseconds,
            "ns_per_row": per_row(nanoseconds, processed_rows),
            "checksum": checksum,
        })
    );
}

/// Four-decimal per-row ratio, so the receipt reads the same on every run.
fn per_row(total: u64, rows: u64) -> f64 {
    let ratio = total as f64 / rows as f64;
    (ratio * 10_000.0).round() / 10_000.0
}

/// Stable fold over the loaded rows: FNV-1a 64 over the row count and each
/// row's canonical JSON. `serde_json` is built with `preserve_order` here, so
/// object key order — and therefore the fold — is deterministic.
fn checksum(rows: &[RawRow]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(hash, u64::try_from(rows.len()).expect("row count fits u64"));
    for row in rows {
        let serialized = serde_json::to_vec(&row.value).expect("serialize a loaded ASR row");
        hash = fold(
            hash,
            u64::try_from(serialized.len()).expect("row length fits u64"),
        );
        hash = fold_bytes(hash, &serialized);
    }
    hash
}

fn fold(hash: u64, value: u64) -> u64 {
    fold_bytes(hash, &value.to_le_bytes())
}

fn fold_bytes(hash: u64, bytes: &[u8]) -> u64 {
    let mut hash = hash;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// In-memory JSONL fixture: `ROWS` rows of an embedded PCM16 WAV clip and a
/// transcription, the shape a Hugging Face `Audio` column produces.
fn fixture() -> Bytes {
    let encoded = STANDARD.encode(wav_clip(CLIP_SECONDS * SAMPLE_RATE as usize));
    let mut jsonl = String::with_capacity(ROWS * (encoded.len() + 128));
    for index in 0..ROWS {
        let row = json!({
            "id": index,
            "audio": {
                "bytes": encoded.as_str(),
                "path": format!("clips/{index:05}.wav"),
            },
            "transcription": TRANSCRIPTION,
        });
        jsonl.push_str(&row.to_string());
        jsonl.push('\n');
    }
    Bytes::from(jsonl)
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
