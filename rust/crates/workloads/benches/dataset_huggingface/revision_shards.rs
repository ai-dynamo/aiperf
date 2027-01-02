// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Revision-pinned shard load calibration:
//! `cargo bench -p aiperf-workloads --bench dataset_huggingface_revision_shards`.
//!
//! Measures the whole revision-pinned load (`load_public_rows` over a
//! `HuggingFace { revision: Some(..) }` source) in one interval: resolve the
//! split's files, download every shard, decode its rows, and build the row
//! list. It prints one JSON receipt per case: multi-shard and single-shard,
//! capped and uncapped.
//!
//! The fixture is a synthetic Hub served by an in-process fetcher that holds
//! each shard download for [`SHARD_LATENCY`]. It inherits the fetcher trait's
//! false streaming gate, so it measures only the injected whole-body fetch: not
//! hf-hub's production JSONL/Parquet Local download/read path. This is a synthetic
//! latency-hiding calibration, not a live-Hub or bandwidth speedup. Allocation counts
//! are the primary, machine-independent evidence and are taken in a separate
//! probe-enabled pass, because an active process-global interval serializes
//! every worker and would dominate the elapsed measurement. The checksum is a
//! stable fold over the loaded rows, so any change in content is detectable
//! independently of both counters.
//!
//! `max_rows` is the source's own row cap. A capped case must download only the
//! shards it reads, which is why it is measured alongside the uncapped one.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/process_allocator.rs"]
mod process_allocator;

use std::sync::Arc;
use std::time::{Duration, Instant};

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_workloads::dataset::DatasetFetcher;
use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::huggingface::load_public_rows;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow};
use async_trait::async_trait;
use bytes::Bytes;

const DATASET: &str = "acme/revision-shards";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
/// Rows per shard in the fixture.
const ROWS_PER_SHARD: usize = 8;
/// Held duration of each shard download.
const SHARD_LATENCY: Duration = Duration::from_millis(5);
/// Tokio workers available to the read-window tasks.
const WORKER_THREADS: usize = 4;
const WARMUP_ITERATIONS: u64 = 3;
const TIMED_ITERATIONS: u64 = 20;
/// The allocation pass is slower (the probe serializes workers), so it takes
/// fewer iterations.
const ALLOC_ITERATIONS: u64 = 5;

/// One served shard.
struct Shard {
    path: String,
    body: Bytes,
}

/// A Hub stub that holds every shard download for a fixed latency.
struct LatencyHub {
    shards: Vec<Shard>,
    metadata: Bytes,
}

impl LatencyHub {
    fn new(shard_count: usize) -> Self {
        let shards: Vec<Shard> = (0..shard_count)
            .map(|index| {
                let mut body = String::new();
                for row in 0..ROWS_PER_SHARD {
                    body.push_str(&format!("{{\"shard\":{index},\"row\":{row}}}\n"));
                }
                Shard {
                    path: format!("data/train-{index:05}-of-{shard_count:05}.jsonl"),
                    body: Bytes::from(body),
                }
            })
            .collect();
        let siblings: Vec<serde_json::Value> = shards
            .iter()
            .map(|shard| {
                serde_json::json!({
                    "rfilename": shard.path,
                    "size": shard.body.len(),
                })
            })
            .collect();
        let metadata = Bytes::from(
            serde_json::json!({"sha": COMMIT, "siblings": siblings})
                .to_string()
                .into_bytes(),
        );
        Self { shards, metadata }
    }
}

#[async_trait]
impl DatasetFetcher for LatencyHub {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        if url.contains("/api/datasets/") {
            return Ok(self.metadata.clone());
        }
        let marker = format!("/resolve/{COMMIT}/");
        let path = url
            .split_once(&marker)
            .map(|(_, tail)| tail)
            .ok_or_else(|| DatasetError::Validation(format!("unexpected URL {url}")))?;
        tokio::time::sleep(SHARD_LATENCY).await;
        self.shards
            .iter()
            .find(|shard| shard.path == path)
            .map(|shard| shard.body.clone())
            .ok_or_else(|| DatasetError::Validation(format!("unknown shard {path}")))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

fn config(shard_count: usize, max_rows: Option<usize>) -> LoadConfig {
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: DATASET.to_owned(),
        config: "default".to_owned(),
        split: "train".to_owned(),
        max_rows,
        revision: Some(COMMIT.to_owned()),
    });
    config.fetcher = Arc::new(LatencyHub::new(shard_count));
    config.bearer_token = None;
    config
}

/// Order-sensitive FNV-1a over every loaded row's decoded value.
fn row_checksum(rows: &[RawRow]) -> u64 {
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *hash ^= u64::from(*byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for row in rows {
        feed(
            &mut hash,
            &serde_json::to_vec(&row.value).unwrap_or_default(),
        );
        feed(&mut hash, b"\x1f");
    }
    hash
}

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(WORKER_THREADS)
        .enable_all()
        .build()
        .expect("build the calibration runtime");

    let cases = [
        ("multi-shard-uncapped", 8usize, None),
        ("multi-shard-capped", 8, Some(4)),
        ("single-shard-uncapped", 1, None),
        ("single-shard-capped", 1, Some(4)),
    ];
    for (name, shard_count, max_rows) in cases {
        let config = config(shard_count, max_rows);
        let load = || {
            runtime
                .block_on(load_public_rows(&config))
                .expect("load the calibration fixture")
        };
        for _ in 0..WARMUP_ITERATIONS {
            std::hint::black_box(load());
        }
        let expected_rows = max_rows.unwrap_or(shard_count * ROWS_PER_SHARD);
        let checksum = row_checksum(&load());
        assert_eq!(
            load().len(),
            expected_rows,
            "the fixture must load the expected row count"
        );

        // Elapsed first, with no probe active: the process-global counter
        // serializes workers and would dominate the wall time.
        let mut elapsed_ns = Vec::with_capacity(TIMED_ITERATIONS as usize);
        for _ in 0..TIMED_ITERATIONS {
            let started = Instant::now();
            std::hint::black_box(load());
            elapsed_ns.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        let median_nanoseconds = median_u64(&mut elapsed_ns);

        // Allocation receipt in its own pass.
        let probe = AllocationProbe::start();
        for _ in 0..ALLOC_ITERATIONS {
            std::hint::black_box(load());
        }
        let sample = probe.finish();
        let max_rows_json = match max_rows {
            Some(cap) => cap.to_string(),
            None => "null".to_owned(),
        };

        println!(
            "{{\"format\":\"huggingface-revision\",\"case\":\"{name}\",\
             \"shards\":{shard_count},\"max_rows\":{max_rows_json},\
             \"rows\":{expected_rows},\"timed_iterations\":{TIMED_ITERATIONS},\
             \"allocation_iterations\":{ALLOC_ITERATIONS},\
             \"allocation_count\":{},\"allocated_bytes\":{},\
             \"median_nanoseconds\":{median_nanoseconds},\"checksum\":{checksum},\
             \"counting_allocator\":\"bench-installed\"}}",
            sample.allocation_count, sample.allocated_bytes,
        );
    }
}
