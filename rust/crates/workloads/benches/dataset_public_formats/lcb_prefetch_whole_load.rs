// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load receipt for the SPEED-Bench LiveCodeBench prefetch.
//!
//! Drives the shipped `speed_bench` loader through its pinned resolve path with
//! a stub fetcher that serves a synthetic but manifest-valid `throughput_1k`
//! placeholder file and the six LiveCodeBench shard URLs. Every shard fetch
//! sleeps a fixed latency, so the measured `load()` is the whole cold resolve:
//! placeholder load, prepare/resolve, manifest validation, and cache read.
//!
//! The fixture's `question_id|category|turn_count` triples are the pinned
//! `throughput_1k` skeleton, so the resolved cache must match the pinned
//! manifest; a content change fails the load instead of printing a number.
//! Every `throughput_1k` skeleton row is single-turn, which is what the
//! LiveCodeBench arm produces, so the synthetic rows are manifest-valid.
//!
//! The stub is the instrument, not a shortcut: it makes the six shard fetches
//! reachable without the multi-GB real resolve, and its fixed latency is what
//! the serial and concurrent prefetch differ on. The cache file is removed
//! before every measured load so each sample is a cold resolve.
//!
//! `AIPERF_BENCH_CONFIG` overrides the aggregate config and
//! `AIPERF_BENCH_CATEGORY` scopes a throughput tier. In particular, the 100K
//! low/high-entropy controls each resolve exactly 128 rows with no token or
//! gated fetch, proving the public non-`mixed` tier path rather than merely the
//! aggregate path.
//!
//! Run with
//! `cargo bench -p aiperf-workloads --bench dataset_public_formats_lcb_prefetch_whole_load -- --iters 12 --latency-ms 225`.
//! Prints one JSON receipt on stdout, including every per-iteration load
//! duration so two legs can be paired.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aiperf_core::config::model::speed_bench::{SPEED_BENCH_DATASET, SPEED_BENCH_REVISION};
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_workloads::dataset::error::{DatasetError, Result as DatasetResult};
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow};
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::public_formats::BuiltinPublicDatasetFormats;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Sentinel the published dataset puts in front of a placeholder prompt.
const PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";
/// LiveCodeBench prompt template the published rows carry.
const TEMPLATE: &str = "Problem:\n\n{question}\n\n```python\n{starter_code}\n```";
/// Pinned config whose skeleton is entirely single-turn.
const CONFIG: &str = "throughput_1k";
/// Pinned skeleton: `question_id|category|turn_count`, one row per line.
const SKELETON: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/benches/dataset_public_formats/fixtures/speed_bench/throughput_1k.skeleton"
);
/// Shards the LiveCodeBench prefetch fetches.
const LCB_SHARDS: usize = 6;
/// Per-fetch latency, matching the ~225 ms measured against the real origin.
const DEFAULT_LATENCY_MS: u64 = 225;
/// Timed repetitions after warmup.
const DEFAULT_ITERATIONS: usize = 12;
/// Untimed repetitions that warm the parser and allocator.
const DEFAULT_WARMUP: usize = 2;

fn main() {
    let args = Args::parse();
    let skeleton = read_skeleton(&args.skeleton);
    assert!(
        !skeleton.is_empty(),
        "the pinned skeleton fixture must not be empty"
    );
    assert!(
        skeleton.iter().all(|(_, _, turns)| *turns == 1),
        "every {CONFIG} skeleton row must be single-turn for the LiveCodeBench arm"
    );
    let placeholders = placeholder_jsonl(&skeleton);
    let shards: Vec<Bytes> = (0..LCB_SHARDS)
        .map(|shard| Bytes::from(shard_jsonl(&skeleton, shard)))
        .collect();
    let metadata = Bytes::from(
        serde_json::to_vec(&json!({
            "sha": SPEED_BENCH_REVISION,
            "siblings": [{"rfilename": "test.jsonl", "size": placeholders.len()}],
        }))
        .expect("serialize the revision metadata"),
    );

    let cache_directory = tempfile::tempdir().expect("create the SPEED-Bench cache directory");
    // SAFETY: this bench is a single-threaded process; the variable is set
    // before any loader reads it and never changes afterwards.
    unsafe {
        std::env::set_var("AIPERF_DATASET_CACHE_DIR", cache_directory.path());
    }

    let fetcher = Arc::new(LcbStubFetcher {
        metadata,
        placeholders: Bytes::from(placeholders),
        shards,
        latency: Duration::from_millis(args.latency_ms),
        calls: Mutex::new(Vec::new()),
    });

    let mut registry = LoaderRegistry::new();
    BuiltinPublicDatasetFormats::apply(&mut registry).expect("register the public dataset formats");
    let registration = registry
        .get("speed_bench")
        .expect("speed_bench is registered");

    let mut load_config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: SPEED_BENCH_DATASET.to_string(),
        config: args.config.clone(),
        split: "test".to_string(),
        max_rows: None,
        revision: Some(SPEED_BENCH_REVISION.to_string()),
    });
    let fetcher_for_config: Arc<dyn DatasetFetcher> = fetcher.clone();
    load_config.fetcher = fetcher_for_config;
    load_config.bearer_token = None;
    if let Some(category) = &args.category {
        load_config
            .options
            .insert("category".into(), json!(category));
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the current-thread runtime");
    let cache_file = args.category.as_ref().map_or_else(
        || format!("{}.jsonl", args.config),
        |category| format!("{}__{category}.jsonl", args.config),
    );
    let cache_path = cache_directory
        .path()
        .join("speed-bench/v1.1")
        .join(cache_file);
    let expected_rows = args.category.as_ref().map_or(skeleton.len(), |category| {
        skeleton
            .iter()
            .filter(|(_, row_category, _)| row_category == category)
            .count()
    });
    assert!(expected_rows > 0, "the selected category must have rows");

    // Untimed: the whole load must resolve, match the pinned manifest, and
    // produce one checksum every later sample is compared against.
    let expected_checksum = {
        let _ = std::fs::remove_file(&cache_path);
        let rows = runtime
            .block_on(registration.loader.load(&load_config))
            .expect("the synthetic pinned fixture must resolve");
        assert_eq!(rows.len(), expected_rows, "resolved row count");
        checksum_rows(&rows)
    };

    for _ in 0..args.warmup {
        let _ = std::fs::remove_file(&cache_path);
        let rows = runtime
            .block_on(registration.loader.load(&load_config))
            .expect("warmup load");
        assert_eq!(checksum_rows(&rows), expected_checksum, "warmup drifted");
    }

    // Elapsed pass: no allocation probe is active, so the sample is not
    // distorted by counter updates.
    let mut load_ns = Vec::with_capacity(args.iterations);
    for _ in 0..args.iterations {
        let _ = std::fs::remove_file(&cache_path);
        let started = Instant::now();
        let rows = runtime
            .block_on(registration.loader.load(&load_config))
            .expect("measured load");
        load_ns.push(u64::try_from(started.elapsed().as_nanos()).expect("duration fits u64"));
        assert_eq!(
            checksum_rows(&rows),
            expected_checksum,
            "measured content drifted"
        );
    }

    // Allocation receipt: the same cold whole load, counted.
    let _ = std::fs::remove_file(&cache_path);
    let probe = AllocationProbe::start();
    let rows = runtime
        .block_on(registration.loader.load(&load_config))
        .expect("allocation-pass load");
    let sample = probe.finish();
    assert_eq!(
        checksum_rows(&rows),
        expected_checksum,
        "allocation-pass content drifted"
    );

    let calls = fetcher
        .calls
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let gated_calls = calls.iter().filter(|url| url.contains("cais/hle")).count();
    assert_eq!(gated_calls, 0, "public tier must not fetch gated HLE rows");
    let expected_calls = (args.iterations + args.warmup + 2) * (LCB_SHARDS + 2);
    assert_eq!(
        calls.len(),
        expected_calls,
        "every load must be a cold resolve"
    );
    let receipt = json!({
        "config": args.config,
        "category": args.category,
        "resolved_rows": expected_rows,
        "skeleton_rows": skeleton.len(),
        "latency_ms": args.latency_ms,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "allocation_count": sample.allocation_count,
        "allocated_bytes": sample.allocated_bytes,
        "counting_allocator_installed":
            aiperf_core::host_probe::allocation_probe::COUNTING_ALLOCATOR_INSTALLED,
        "load_ns_samples": load_ns,
        "load_ns": stats(&load_ns),
        "checksum": expected_checksum,
        "fetcher_calls": calls.len(),
        "expected_cold_fetcher_calls": expected_calls,
        "gated_fetcher_calls": gated_calls,
        "bearer_token_configured": load_config.bearer_token.is_some(),
    });
    println!("{receipt}");
}

struct Args {
    skeleton: String,
    iterations: usize,
    warmup: usize,
    latency_ms: u64,
    config: String,
    category: Option<String>,
}

impl Args {
    fn parse() -> Self {
        let mut skeleton = SKELETON.to_string();
        let mut iterations = DEFAULT_ITERATIONS;
        let mut warmup = DEFAULT_WARMUP;
        let mut latency_ms = DEFAULT_LATENCY_MS;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bench" => {}
                "--skeleton" => {
                    skeleton = args.next().expect("--skeleton value");
                }
                "--iters" => {
                    iterations = args
                        .next()
                        .expect("--iters value")
                        .parse()
                        .expect("--iters must be a positive integer");
                }
                "--warmup" => {
                    warmup = args
                        .next()
                        .expect("--warmup value")
                        .parse()
                        .expect("--warmup must be a non-negative integer");
                }
                "--latency-ms" => {
                    latency_ms = args
                        .next()
                        .expect("--latency-ms value")
                        .parse()
                        .expect("--latency-ms must be a non-negative integer");
                }
                other => panic!("unknown argument {other}"),
            }
        }
        assert!(iterations > 0, "--iters must be positive");
        let config = std::env::var("AIPERF_BENCH_CONFIG").unwrap_or_else(|_| CONFIG.to_string());
        let category = std::env::var("AIPERF_BENCH_CATEGORY")
            .ok()
            .filter(|value| !value.is_empty());
        if let Some(category) = &category {
            assert!(
                ["low_entropy", "mixed", "high_entropy"].contains(&category.as_str()),
                "unknown AIPERF_BENCH_CATEGORY {category}"
            );
        }
        Self {
            skeleton,
            iterations,
            warmup,
            latency_ms,
            config,
            category,
        }
    }
}

/// Read the pinned `question_id|category|turn_count` skeleton fixture.
fn read_skeleton(path: &str) -> Vec<(String, String, usize)> {
    let text = std::fs::read_to_string(path).expect("read the pinned skeleton fixture");
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut columns = line.split('|');
        let question_id = columns.next().expect("question_id column").to_string();
        let category = columns.next().expect("category column").to_string();
        let turn_count = columns
            .next()
            .expect("turn_count column")
            .parse()
            .expect("turn_count is an integer");
        assert!(columns.next().is_none(), "unexpected skeleton column");
        rows.push((question_id, category, turn_count));
    }
    rows
}

/// The pinned placeholder rows, one JSON object per line.
fn placeholder_jsonl(rows: &[(String, String, usize)]) -> Vec<u8> {
    let mut out = String::new();
    for (index, (question_id, category, turn_count)) in rows.iter().enumerate() {
        let row = json!({
            "question_id": question_id,
            "src_id": index.to_string(),
            "source": "livecodebench/code_generation_lite",
            "category": category,
            "turn_count": turn_count,
            "turns": [format!("{PLACEHOLDER}\n\n{TEMPLATE}")],
        });
        out.push_str(&serde_json::to_string(&row).expect("serialize a placeholder row"));
        out.push('\n');
    }
    out.into_bytes()
}

/// One shard's LiveCodeBench rows, one JSON object per line.
fn shard_jsonl(rows: &[(String, String, usize)], shard: usize) -> Vec<u8> {
    let mut out = String::new();
    for (index, _) in rows.iter().enumerate() {
        if index % LCB_SHARDS != shard {
            continue;
        }
        let row = json!({
            "question_id": index,
            "question_content": format!("question {index}"),
            "starter_code": "",
        });
        out.push_str(&serde_json::to_string(&row).expect("serialize a shard row"));
        out.push('\n');
    }
    out.into_bytes()
}

/// A fetcher that serves the synthetic pinned fixture and the six shard URLs.
struct LcbStubFetcher {
    metadata: Bytes,
    placeholders: Bytes,
    shards: Vec<Bytes>,
    latency: Duration,
    calls: Mutex<Vec<String>>,
}

/// Shard index of a LiveCodeBench shard URL, or `None` for any other URL.
///
/// `test.jsonl` is shard 0 and `testN.jsonl` is shard N-1, matching the
/// published file names: `test2.jsonl` is the second shard, not the third.
fn lcb_shard(url: &str) -> Option<usize> {
    if !url.contains("livecodebench/code_generation_lite") {
        return None;
    }
    let stem = url.rsplit('/').next()?.strip_suffix(".jsonl")?;
    if stem == "test" {
        return Some(0);
    }
    let file: usize = stem.strip_prefix("test")?.parse().ok()?;
    (2..=LCB_SHARDS).contains(&file).then_some(file - 1)
}

#[async_trait]
impl DatasetFetcher for LcbStubFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> DatasetResult<Bytes> {
        self.calls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(url.to_string());
        // The shard URLs also contain `/resolve/`, so they must be matched
        // before the placeholder-file arm.
        if let Some(shard) = lcb_shard(url) {
            tokio::time::sleep(self.latency).await;
            return Ok(self.shards[shard].clone());
        }
        if url.contains("/api/datasets/") {
            return Ok(self.metadata.clone());
        }
        if url.contains("/resolve/") {
            return Ok(self.placeholders.clone());
        }
        Err(DatasetError::Validation(format!("unexpected URL {url}")))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> DatasetResult<Bytes> {
        self.fetch(url, url, bearer_token).await
    }
}

/// Deterministic content checksum over the loaded rows.
fn checksum_rows(rows: &[RawRow]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((rows.len() as u64).to_le_bytes());
    for row in rows {
        let bytes = serde_json::to_vec(&row.value).expect("serialize a loaded row");
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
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
