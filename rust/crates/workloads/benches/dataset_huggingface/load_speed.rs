// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face dataset load calibration.
//!
//! `cargo bench -p aiperf-workloads --bench dataset_huggingface_load_speed`
//!
//! Loads a synthetic Dataset Viewer split through the crate's public entry
//! point, `load_public_rows`, and prints exactly one JSON line:
//!
//! ```text
//! {"format":"huggingface","iterations":N,"allocation_count":..,
//!  "allocated_bytes":..,"allocs_per_row":..,"nanoseconds":..,
//!  "median_nanoseconds":..,"ns_per_row":..,"median_ns_per_row":..,
//!  "checksum":<u64>}
//! ```
//!
//! `allocation_count`, `allocated_bytes` and `nanoseconds` are totals over the
//! measured iterations; `allocs_per_row` and `ns_per_row` divide those totals by
//! the rows loaded (`iterations` x `rows`). `median_nanoseconds` is the
//! median of the per-iteration elapsed times (`median_ns_per_row` divides it by
//! one iteration's rows) and is the wall-clock figure to compare across builds.
//! Two builds are comparable when they print the same `iterations` and the same
//! `checksum`.
//!
//! The fixture is a Dataset Viewer `/rows` split: `AIPERF_BENCH_ROWS` chat rows
//! (default 300) with realistic message arrays, paged at the loader's own
//! 100-row page cap, served by an in-memory fetcher. Nothing is read from disk
//! or the network, so the default measurement is the loader's own decode,
//! capture, and row construction. `AIPERF_BENCH_PAGE_LATENCY_MS` adds a
//! simulated round trip on each network miss, never on a cache hit. The first
//! load starts cold; later loads reuse accepted continuation pages and refetch
//! page 0. `AIPERF_BENCH_WARMUP=0` includes that cold load in the measurement;
//! the default warmup excludes it. The synthetic receipt's `network_requests`
//! and `cache_hits` cover only measured iterations, excluding warmup and the
//! checksum load. Compare cache state and these counts as well as row identity.
//! `AIPERF_BENCH_ITERATIONS` / `AIPERF_BENCH_WARMUP` bound the run.
//! `AIPERF_BENCH_REAL_DATASET=<namespace/name>` swaps the fixture for the live
//! `/rows` endpoint and prints one line per pass plus a summary carrying the
//! page-request and `429` counts.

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

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::huggingface::load_public_rows;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow, RowOrigin};
use bytes::Bytes;

#[path = "support/counting_allocator.rs"]
mod counting_allocator;

#[path = "support/page_fetcher.rs"]
mod page_fetcher;
use page_fetcher::{DATASET, PageFetcher, SPLIT, SUBSET};

/// Default rows in the synthetic split.
const DEFAULT_TOTAL_ROWS: usize = 300;
/// Default measured loads.
const DEFAULT_ITERATIONS: u64 = 64;
/// Default unmeasured loads before the interval starts.
const DEFAULT_WARMUP_ITERATIONS: u64 = 8;

/// `AIPERF_BENCH_*` knobs, so one harness measures a many-page split with a
/// simulated per-page round trip and a single-page split without one. The
/// defaults are 300 rows, 64 iterations, zero page latency.
fn bench_env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(default)
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let total_rows = usize::try_from(bench_env("AIPERF_BENCH_ROWS", DEFAULT_TOTAL_ROWS as u64))
        .expect("the row count fits usize");
    let iterations = bench_env("AIPERF_BENCH_ITERATIONS", DEFAULT_ITERATIONS);
    let warmup_iterations = bench_env("AIPERF_BENCH_WARMUP", DEFAULT_WARMUP_ITERATIONS);
    let page_latency =
        std::time::Duration::from_millis(bench_env("AIPERF_BENCH_PAGE_LATENCY_MS", 0));

    // A real-endpoint leg measures what the synthetic fixture cannot: the live
    // page latency and whether the leg trips the Viewer's `429` throttle.
    if let Ok(dataset) = std::env::var("AIPERF_BENCH_REAL_DATASET") {
        real_load(
            &dataset,
            &std::env::var("AIPERF_BENCH_REAL_SUBSET").unwrap_or_else(|_| SUBSET.to_owned()),
            &std::env::var("AIPERF_BENCH_REAL_SPLIT").unwrap_or_else(|_| SPLIT.to_owned()),
            total_rows,
            iterations,
            warmup_iterations,
        );
        return;
    }

    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: DATASET.to_owned(),
        config: SUBSET.to_owned(),
        split: SPLIT.to_owned(),
        max_rows: Some(total_rows),
        revision: None,
    });
    let fetcher = Arc::new(PageFetcher::new(total_rows, page_latency));
    config.fetcher = fetcher.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the calibration runtime");

    let load = || {
        let rows = runtime
            .block_on(load_public_rows(&config))
            .expect("load the calibration fixture");
        assert_eq!(rows.len(), total_rows, "the fixture must load every row");
        rows
    };

    for _ in 0..warmup_iterations {
        std::hint::black_box(load());
    }

    // Allocation accounting is thread-local, so the whole measured interval
    // stays on this thread: the fetcher is in-memory and the runtime is
    // current-thread. Each iteration is timed individually so the receipt can
    // report the median elapsed time, which is robust to a single slow pass on
    // a shared machine; the allocation totals still cover the whole interval.
    let (network_before, hits_before) = fetcher.counts();
    let probe = AllocationProbe::start();
    let mut elapsed_ns = Vec::with_capacity(iterations as usize);
    for _ in 0..iterations {
        let started = Instant::now();
        std::hint::black_box(load());
        elapsed_ns.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    let sample = probe.finish();
    let (network_after, hits_after) = fetcher.counts();
    let network_requests = network_after - network_before;
    let cache_hits = hits_after - hits_before;
    let (allocation_count, allocated_bytes) = (sample.allocation_count, sample.allocated_bytes);
    let nanoseconds: u64 = elapsed_ns.iter().sum();
    let median_nanoseconds = median_u64(&mut elapsed_ns);

    let checksum = row_checksum(&load());
    let rows_loaded = iterations * total_rows as u64;
    let allocs_per_row = allocation_count as f64 / rows_loaded as f64;
    let ns_per_row = nanoseconds as f64 / rows_loaded as f64;
    let median_ns_per_row = median_nanoseconds as f64 / total_rows as f64;
    println!(
        "{{\"format\":\"huggingface\",\"iterations\":{iterations},\"rows\":{total_rows},\
         \"page_latency_ms\":{},\"allocation_count\":{allocation_count},\
         \"allocated_bytes\":{allocated_bytes},\
         \"warmup_iterations\":{warmup_iterations},\
         \"network_requests\":{network_requests},\"cache_hits\":{cache_hits},\
         \"allocs_per_row\":{allocs_per_row:.3},\"nanoseconds\":{nanoseconds},\
         \"median_nanoseconds\":{median_nanoseconds},\"ns_per_row\":{ns_per_row:.1},\
         \"median_ns_per_row\":{median_ns_per_row:.1},\"checksum\":{checksum}}}",
        page_latency.as_millis()
    );
}

/// Median of the per-iteration elapsed times. Sorts in place.
fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Load a real Hugging Face split through the production HTTP fetcher.
///
/// `AIPERF_BENCH_REAL_DATASET=<namespace/name>` replaces the synthetic fixture
/// with the live Dataset Viewer, so a leg reports the real page latency, the
/// real rows, and whether it tripped the `429` throttle. The cache directory is
/// a fresh temporary one per process, so the first pass is always cold; later
/// passes reuse it. A build with the revision-keyed page cache serves pages
/// 2..N from that cache after the first page teaches the walk its revision, so
/// `network_requests` and `cache_hits` are reported per pass to show which leg
/// actually hit the cache.
fn real_load(
    dataset: &str,
    subset: &str,
    split: &str,
    max_rows: usize,
    iterations: u64,
    warmup: u64,
) {
    use std::sync::atomic::Ordering;

    let directory = tempfile::tempdir().expect("create the calibration cache directory");
    let fetcher = Arc::new(ThrottleCountingFetcher {
        inner: aiperf_workloads::dataset::HttpDatasetFetcher::new(directory.path()),
        pages: std::sync::atomic::AtomicUsize::new(0),
        throttled: std::sync::atomic::AtomicUsize::new(0),
        network_requests: std::sync::atomic::AtomicUsize::new(0),
        cache_hits: std::sync::atomic::AtomicUsize::new(0),
    });
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: dataset.to_owned(),
        config: subset.to_owned(),
        split: split.to_owned(),
        max_rows: Some(max_rows),
        revision: None,
    });
    config.fetcher = fetcher.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the calibration runtime");

    let mut elapsed_ns = Vec::with_capacity(iterations as usize);
    for pass in 0..warmup + iterations {
        let network_before = fetcher.network_requests.load(Ordering::SeqCst);
        let hits_before = fetcher.cache_hits.load(Ordering::SeqCst);
        let started = Instant::now();
        let rows = runtime
            .block_on(load_public_rows(&config))
            .expect("load the real split");
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        assert_eq!(rows.len(), max_rows, "the real split must load every row");
        if pass >= warmup {
            elapsed_ns.push(elapsed);
        }
        println!(
            "{{\"pass\":{pass},\"rows\":{},\"nanoseconds\":{elapsed},\
             \"network_requests\":{},\"cache_hits\":{},\"checksum\":{}}}",
            rows.len(),
            fetcher.network_requests.load(Ordering::SeqCst) - network_before,
            fetcher.cache_hits.load(Ordering::SeqCst) - hits_before,
            row_checksum(&rows)
        );
    }
    let median = median_u64(&mut elapsed_ns);
    println!(
        "{{\"format\":\"huggingface-real\",\"dataset\":\"{dataset}\",\"rows\":{max_rows},\
         \"iterations\":{iterations},\"median_nanoseconds\":{median},\
         \"page_requests\":{},\"throttled_pages\":{},\"network_requests\":{},\
         \"cache_hits\":{}}}",
        fetcher.pages.load(Ordering::SeqCst),
        fetcher.throttled.load(Ordering::SeqCst),
        fetcher.network_requests.load(Ordering::SeqCst),
        fetcher.cache_hits.load(Ordering::SeqCst),
    );
}

/// The production fetcher, counting the pages it served and the pages that
/// ended in a `429` after the retry budget.
struct ThrottleCountingFetcher {
    inner: aiperf_workloads::dataset::HttpDatasetFetcher,
    pages: std::sync::atomic::AtomicUsize,
    throttled: std::sync::atomic::AtomicUsize,
    /// Fetcher calls that reached the network, and calls served from the
    /// revision-keyed page cache. A call with no cache key is always a network
    /// request (the first page of a walk); a keyed call that reports no
    /// `x-revision` was served from cache.
    network_requests: std::sync::atomic::AtomicUsize,
    cache_hits: std::sync::atomic::AtomicUsize,
}

impl ThrottleCountingFetcher {
    fn count(&self, result: Result<Bytes>) -> Result<Bytes> {
        self.pages.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if matches!(&result, Err(DatasetError::HttpStatus { status: 429, .. })) {
            self.throttled
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        result
    }
}

#[async_trait::async_trait]
impl aiperf_workloads::dataset::DatasetFetcher for ThrottleCountingFetcher {
    async fn fetch(&self, url: &str, cache_key: &str, bearer_token: Option<&str>) -> Result<Bytes> {
        self.count(self.inner.fetch(url, cache_key, bearer_token).await)
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.count(self.inner.fetch_uncached(url, bearer_token, None).await)
    }

    async fn fetch_retrying(
        &self,
        url: &str,
        cache_key: Option<&str>,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.count(
            self.inner
                .fetch_retrying(url, cache_key, bearer_token, None)
                .await,
        )
    }

    async fn fetch_retrying_revisioned(
        &self,
        url: &str,
        cache_key: Option<&str>,
        bearer_token: Option<&str>,
    ) -> Result<aiperf_workloads::dataset::fetch::FetchOutcome> {
        use std::sync::atomic::Ordering;
        self.pages.fetch_add(1, Ordering::SeqCst);
        let outcome = self
            .inner
            .fetch_retrying_revisioned(url, cache_key, bearer_token)
            .await;
        match &outcome {
            Ok(outcome) => {
                // `from_cache` is the fetcher's own answer, not an inference
                // from the revision: a keyed network response whose origin sent
                // no `x-revision` is still a network request.
                if outcome.from_cache {
                    self.cache_hits.fetch_add(1, Ordering::SeqCst);
                } else {
                    self.network_requests.fetch_add(1, Ordering::SeqCst);
                }
            }
            Err(DatasetError::HttpStatus { status: 429, .. }) => {
                self.throttled.fetch_add(1, Ordering::SeqCst);
                self.network_requests.fetch_add(1, Ordering::SeqCst);
            }
            Err(_) => {
                self.network_requests.fetch_add(1, Ordering::SeqCst);
            }
        }
        outcome
    }

    async fn persist_cache_entry(&self, cache_key: &str, bytes: &[u8]) -> Result<()> {
        self.inner.persist_cache_entry(cache_key, bytes).await
    }

    fn allows_hf_hub_streaming(&self) -> bool {
        self.inner.allows_hf_hub_streaming()
    }
}

/// Order-sensitive FNV-1a over every loaded row's source coordinate and
/// decoded value. Any change in loaded content moves it.
///
/// `load_public_rows` releases authored bytes, so `wire` is empty here and the
/// checksum does not cover them; the decoded tree is the content it pins.
fn row_checksum(rows: &[RawRow]) -> u64 {
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *hash ^= u64::from(*byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for row in rows {
        if let RowOrigin::JsonPointer { pointer, .. } = &row.origin {
            feed(&mut hash, pointer.as_bytes());
        }
        // The decoded tree is part of the contract too: a change that altered a
        // value must still move the checksum.
        feed(
            &mut hash,
            &serde_json::to_vec(&row.value).unwrap_or_default(),
        );
        feed(&mut hash, b"\x1f");
    }
    hash
}
