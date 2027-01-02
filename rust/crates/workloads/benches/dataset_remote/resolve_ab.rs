// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Interleaved whole-path receipts for the dataset fetch/cache layer.
//!
//! Two arms, each measured on its own fixture:
//!
//! * `fetch_cache_hit` — `HttpDatasetFetcher::fetch` against a warm, seeded
//!   cache entry. This is the common repeat-run path for public datasets: the
//!   probe must serve the verified bytes without touching the origin.
//! * `resolve_whole` — `aiperf_workloads::dataset::remote::resolve_with_fetcher`, the
//!   remote `--input-file` entry point: reference parse, sidecar manifest
//!   probe, format reconciliation, data fetch, sha256, declared-digest check,
//!   and the content-addressed cache write. The fetcher is injected and
//!   in-memory, so no socket timing is included.
//!
//! Each arm runs two legs in ONE binary. Both legs run every iteration and
//! alternate which goes first, so each leg receives the same number of
//! first-in-pair and second-in-pair samples:
//!
//! * `baseline` — the reference implementations in `support/baseline_fetch.rs`
//!   and `support/baseline_resolve.rs`;
//! * `optimized` — the shipped implementation.
//!
//! Every arm asserts both legs return identical bytes and identity before it
//! measures anything, so a copy cannot silently diverge from production.
//!
//! The remote resolver has a validated cache hit: after warmup the resolve
//! arm resets the fetcher's counters and runs one more resolve per leg.
//! `warm_cache_fetcher_calls` reports how many UNCONDITIONAL fetches a repeat
//! run still issues; a validated hit reports `0`, because both the sidecar and
//! the data revalidate and answer `304 Not Modified`.
//! `warm_cache_conditional_calls` reports the revalidations that replaced them.
//! The baseline leg still reports `2` unconditional fetches (sidecar + data),
//! while the production leg uses conditional revalidation.
//!
//! Primary instrument: allocation count and allocated bytes from the shared
//! process-global counting allocator. Wall clock is reported per iteration; the
//! summary is the median over the samples each leg received.
//!
//! ```text
//! cargo bench -p aiperf-workloads --bench dataset_remote_resolve_ab
//! ```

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

#[path = "support/baseline_fetch.rs"]
mod baseline_fetch;

#[path = "support/baseline_resolve.rs"]
mod baseline_resolve;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationSample;
use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::fetch::FetchOutcome;
use aiperf_workloads::dataset::fetch::HttpDatasetFetcher;
use aiperf_workloads::dataset::remote::ResolvedInput;
use aiperf_workloads::dataset::remote::resolve_with_fetcher;
use async_trait::async_trait;
use bytes::Bytes;
use sha2::Digest;
use sha2::Sha256;

/// Interleaved iterations. Both legs run every iteration, so each leg gets
/// `ITERATIONS` samples, half of them first-in-pair.
const ITERATIONS: u32 = 40;
/// Untimed warmup passes per leg.
const WARMUP_PASSES: u32 = 2;
/// Approximate size of the trace fixture, in bytes.
const FIXTURE_BYTES: usize = 1 << 20;
/// Fixed reference host; never contacted in either arm.
const BASE_URL: &str = "https://bench.invalid/traces/chat.jsonl";

/// Which implementation a measured leg runs.
#[derive(Clone, Copy)]
enum Leg {
    Baseline,
    Optimized,
}

impl Leg {
    fn label(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Optimized => "optimized",
        }
    }
}

/// In-memory fetcher serving one data object and its sidecar manifest.
///
/// A conditional request (one carrying a validator) is answered `304 Not
/// Modified`, so a warm resolve proves it served the cache instead of
/// downloading. The two counters separate unconditional downloads from
/// revalidations, which is the distinction the receipt reports.
struct MemoryFetcher {
    data_url: String,
    sidecar_url: String,
    data: Bytes,
    sidecar: Bytes,
    unconditional_calls: AtomicU64,
    conditional_calls: AtomicU64,
}

impl MemoryFetcher {
    fn answer(&self, url: &str) -> aiperf_workloads::dataset::Result<Bytes> {
        if url == self.data_url {
            return Ok(self.data.clone());
        }
        if url == self.sidecar_url {
            return Ok(self.sidecar.clone());
        }
        Err(DatasetError::HttpStatus {
            status: 404,
            message: "not found".to_owned(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        })
    }
}

#[async_trait]
impl DatasetFetcher for MemoryFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.fetch_uncached(url, None, None).await
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::Result<Bytes> {
        self.unconditional_calls.fetch_add(1, Ordering::Relaxed);
        self.answer(url)
    }

    async fn fetch_conditional(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        validator: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::Result<FetchOutcome> {
        if let Some(validator) = validator {
            self.conditional_calls.fetch_add(1, Ordering::Relaxed);
            return Ok(FetchOutcome {
                bytes: None,
                validator: Some(validator.to_owned()),
                version: None,
                revision: None,
                from_cache: false,
            });
        }
        self.unconditional_calls.fetch_add(1, Ordering::Relaxed);
        Ok(FetchOutcome {
            bytes: Some(self.answer(url)?),
            validator: Some("etag:\"bench\"".to_owned()),
            version: None,
            revision: None,
            from_cache: false,
        })
    }
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown resolve_ab argument");
    }
    let (directory, cache_kind) = cache_directory();
    // SAFETY: this bench is a single-threaded driver and sets the variable
    // before any resolve reads it.
    unsafe {
        std::env::set_var("AIPERF_DATASET_REMOTE_CACHE_DIR", directory.path());
    }

    let trace = trace_fixture(FIXTURE_BYTES);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    measure_fetch_arm(&runtime, &trace, directory.path(), cache_kind);
    measure_resolve_arm(&runtime, &trace, cache_kind);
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

/// A cache root on a memory-backed filesystem when one is available.
///
/// The resolve arm writes the whole fixture to the cache every iteration. On a
/// disk-backed `/tmp` that write's page-cache writeback dominated the median and
/// swung it by tens of percent between runs of identical code (the control arm
/// recorded that). `/dev/shm` is memory-backed, so the measured interval is the
/// resolver's own work rather than the host's writeback schedule.
fn cache_directory() -> (tempfile::TempDir, &'static str) {
    match tempfile::tempdir_in("/dev/shm") {
        Ok(directory) => (directory, "tmpfs"),
        Err(_) => (
            tempfile::tempdir().expect("temporary cache directory"),
            "disk",
        ),
    }
}

/// The warm-cache `HttpDatasetFetcher::fetch` arm.
fn measure_fetch_arm(
    runtime: &tokio::runtime::Runtime,
    trace: &[u8],
    cache_root: &Path,
    cache_kind: &str,
) {
    let cache_directory = cache_root.join("fetch-store");
    let fetcher = HttpDatasetFetcher::new(&cache_directory);
    let data = Bytes::copy_from_slice(trace);
    fetcher
        .seed_cache_entry(BASE_URL, &data)
        .expect("seed the cache entry");

    let baseline_checksum = checksum_bytes(&fetch_baseline(runtime, &fetcher));
    let optimized_checksum = checksum_bytes(&fetch_optimized(runtime, &fetcher));
    assert_eq!(
        baseline_checksum, optimized_checksum,
        "the baseline fetch probe diverged from the shipped cache hit"
    );
    for _ in 0..WARMUP_PASSES {
        for leg in [Leg::Baseline, Leg::Optimized] {
            let checksum = match leg {
                Leg::Baseline => checksum_bytes(&fetch_baseline(runtime, &fetcher)),
                Leg::Optimized => checksum_bytes(&fetch_optimized(runtime, &fetcher)),
            };
            assert_eq!(
                checksum,
                baseline_checksum,
                "{} fetch leg drifted during warmup",
                leg.label()
            );
        }
    }

    let mut baseline = Samples::default();
    let mut optimized = Samples::default();

    // Elapsed pass: no allocation probe is active, so the allocator's counters
    // are untouched and the sample is not distorted by cross-worker atomics.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..ITERATIONS {
        // Run BOTH legs every iteration and alternate which goes first, so each
        // leg gets the same number of first-in-pair and second-in-pair samples.
        // A one-leg-per-iteration alternation lets the first leg absorb the
        // previous write's cost every time.
        let order = if iteration % 2 == 0 {
            [Leg::Baseline, Leg::Optimized]
        } else {
            [Leg::Optimized, Leg::Baseline]
        };
        for leg in order {
            let (bytes, elapsed) = if elapsed_with_probe {
                // Diagnostic: the defective ordering, with the probe active
                // while the fetch is timed.
                let probe = AllocationProbe::start();
                let started = Instant::now();
                let bytes = fetch(runtime, &fetcher, leg);
                let elapsed = started.elapsed().as_nanos();
                let _ = probe.finish();
                (bytes, elapsed)
            } else {
                let started = Instant::now();
                let bytes = fetch(runtime, &fetcher, leg);
                (bytes, started.elapsed().as_nanos())
            };
            assert_eq!(
                checksum_bytes(&bytes),
                baseline_checksum,
                "{} fetch leg drifted on iteration {iteration}",
                leg.label()
            );
            match leg {
                Leg::Baseline => baseline.push_elapsed(elapsed),
                Leg::Optimized => optimized.push_elapsed(elapsed),
            }
        }
    }

    // Allocation pass: the same legs again, this time counted. Its wall-clock
    // is not reported.
    for iteration in 0..ITERATIONS {
        let order = if iteration % 2 == 0 {
            [Leg::Baseline, Leg::Optimized]
        } else {
            [Leg::Optimized, Leg::Baseline]
        };
        for leg in order {
            let probe = AllocationProbe::start();
            let bytes = fetch(runtime, &fetcher, leg);
            let sample = probe.finish();
            assert_eq!(
                checksum_bytes(&bytes),
                baseline_checksum,
                "{} fetch leg counted content drifted on iteration {iteration}",
                leg.label()
            );
            match leg {
                Leg::Baseline => baseline.push_allocations(sample),
                Leg::Optimized => optimized.push_allocations(sample),
            }
        }
    }
    print_receipt(
        "fetch_cache_hit",
        trace.len(),
        &mut baseline,
        &mut optimized,
        &baseline_checksum,
        &format!(",\"cache_root\":\"{cache_kind}\""),
    );
}

/// Run one warm-cache fetch through `leg`.
fn fetch(runtime: &tokio::runtime::Runtime, fetcher: &HttpDatasetFetcher, leg: Leg) -> Bytes {
    match leg {
        Leg::Baseline => fetch_baseline(runtime, fetcher),
        Leg::Optimized => fetch_optimized(runtime, fetcher),
    }
}

/// Reference cache probe: compute the entry path, then read and verify it.
fn fetch_baseline(runtime: &tokio::runtime::Runtime, fetcher: &HttpDatasetFetcher) -> Bytes {
    let entry = fetcher.probe_cache_path(BASE_URL);
    runtime
        .block_on(async move {
            tokio::task::spawn_blocking(move || baseline_fetch::read_verified_cache(&entry))
                .await
                .expect("baseline probe task")
        })
        .expect("the seeded entry must verify")
}

/// The shipped probe: `HttpDatasetFetcher::fetch` on the same warm entry.
fn fetch_optimized(runtime: &tokio::runtime::Runtime, fetcher: &HttpDatasetFetcher) -> Bytes {
    runtime
        .block_on(fetcher.fetch(BASE_URL, BASE_URL, None))
        .expect("the seeded entry must verify")
}

/// The whole remote-resolve arm.
fn measure_resolve_arm(runtime: &tokio::runtime::Runtime, trace: &[u8], cache_kind: &str) {
    let sha256 = sha256_hex(trace);
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{sha256}\"}}"
    );
    let fetcher = Arc::new(MemoryFetcher {
        data_url: BASE_URL.to_owned(),
        sidecar_url: format!("{BASE_URL}.aiperf.json"),
        data: Bytes::copy_from_slice(trace),
        sidecar: Bytes::from(sidecar.into_bytes()),
        unconditional_calls: AtomicU64::new(0),
        conditional_calls: AtomicU64::new(0),
    });

    let baseline_checksum = checksum_of(&resolve(runtime, &fetcher, Leg::Baseline));
    let optimized_checksum = checksum_of(&resolve(runtime, &fetcher, Leg::Optimized));
    assert_eq!(
        baseline_checksum, optimized_checksum,
        "the baseline copy diverged from the shipped resolve path"
    );
    for _ in 0..WARMUP_PASSES {
        for leg in [Leg::Baseline, Leg::Optimized] {
            assert_eq!(
                checksum_of(&resolve(runtime, &fetcher, leg)),
                baseline_checksum,
                "{} resolve leg drifted during warmup",
                leg.label()
            );
        }
    }

    // How many fetches does one more (warm-cache) resolve still issue? The
    // unconditional count is the direct measure: a validated hit makes
    // zero, because both the sidecar and the data revalidate and answer 304.
    fetcher.unconditional_calls.store(0, Ordering::SeqCst);
    fetcher.conditional_calls.store(0, Ordering::SeqCst);
    let _ = resolve(runtime, &fetcher, Leg::Baseline);
    let baseline_warm_unconditional = fetcher.unconditional_calls.load(Ordering::SeqCst);
    let baseline_warm_conditional = fetcher.conditional_calls.load(Ordering::SeqCst);

    fetcher.unconditional_calls.store(0, Ordering::SeqCst);
    fetcher.conditional_calls.store(0, Ordering::SeqCst);
    let _ = resolve(runtime, &fetcher, Leg::Optimized);
    let warm_cache_fetcher_calls = fetcher.unconditional_calls.load(Ordering::SeqCst);
    let warm_cache_conditional_calls = fetcher.conditional_calls.load(Ordering::SeqCst);

    let mut baseline = Samples::default();
    let mut optimized = Samples::default();

    // Elapsed pass: no allocation probe is active.
    let elapsed_with_probe = env_flag("AIPERF_BENCH_ELAPSED_WITH_PROBE");
    for iteration in 0..ITERATIONS {
        // Both legs every iteration, alternating which goes first.
        let order = if iteration % 2 == 0 {
            [Leg::Baseline, Leg::Optimized]
        } else {
            [Leg::Optimized, Leg::Baseline]
        };
        for leg in order {
            let (resolved, elapsed) = if elapsed_with_probe {
                // Diagnostic: the defective ordering, with the probe active
                // while the resolve is timed.
                let probe = AllocationProbe::start();
                let started = Instant::now();
                let resolved = resolve(runtime, &fetcher, leg);
                let elapsed = started.elapsed().as_nanos();
                let _ = probe.finish();
                (resolved, elapsed)
            } else {
                let started = Instant::now();
                let resolved = resolve(runtime, &fetcher, leg);
                (resolved, started.elapsed().as_nanos())
            };
            assert_eq!(
                checksum_of(&resolved),
                baseline_checksum,
                "{} resolve leg drifted on iteration {iteration}",
                leg.label()
            );
            match leg {
                Leg::Baseline => baseline.push_elapsed(elapsed),
                Leg::Optimized => optimized.push_elapsed(elapsed),
            }
        }
    }

    // Allocation pass: the same legs again, this time counted. Its wall-clock
    // is not reported.
    for iteration in 0..ITERATIONS {
        let order = if iteration % 2 == 0 {
            [Leg::Baseline, Leg::Optimized]
        } else {
            [Leg::Optimized, Leg::Baseline]
        };
        for leg in order {
            let probe = AllocationProbe::start();
            let resolved = resolve(runtime, &fetcher, leg);
            let sample = probe.finish();
            assert_eq!(
                checksum_of(&resolved),
                baseline_checksum,
                "{} resolve leg counted content drifted on iteration {iteration}",
                leg.label()
            );
            match leg {
                Leg::Baseline => baseline.push_allocations(sample),
                Leg::Optimized => optimized.push_allocations(sample),
            }
        }
    }
    print_receipt(
        "resolve_whole",
        trace.len(),
        &mut baseline,
        &mut optimized,
        &baseline_checksum,
        &format!(
            ",\"warm_cache_fetcher_calls\":{warm_cache_fetcher_calls},\
             \"warm_cache_conditional_calls\":{warm_cache_conditional_calls},\
             \"baseline_warm_cache_fetcher_calls\":{baseline_warm_unconditional},\
             \"baseline_warm_cache_conditional_calls\":{baseline_warm_conditional},\
             \"cache_root\":\"{cache_kind}\""
        ),
    );

    // Control arm: both legs run the SHIPPED resolver with the same
    // order-balanced alternation. Any delta here is the measurement's own
    // residual noise, not the change.
    let mut control_first = Samples::default();
    let mut control_second = Samples::default();
    for iteration in 0..ITERATIONS {
        let first = iteration % 2 == 0;
        let (resolved, elapsed) = if elapsed_with_probe {
            let probe = AllocationProbe::start();
            let started = Instant::now();
            let resolved = resolve(runtime, &fetcher, Leg::Optimized);
            let elapsed = started.elapsed().as_nanos();
            let _ = probe.finish();
            (resolved, elapsed)
        } else {
            let started = Instant::now();
            let resolved = resolve(runtime, &fetcher, Leg::Optimized);
            (resolved, started.elapsed().as_nanos())
        };
        assert_eq!(checksum_of(&resolved), baseline_checksum);
        if first {
            control_first.push_elapsed(elapsed);
        } else {
            control_second.push_elapsed(elapsed);
        }
    }
    for iteration in 0..ITERATIONS {
        let first = iteration % 2 == 0;
        let probe = AllocationProbe::start();
        let resolved = resolve(runtime, &fetcher, Leg::Optimized);
        let sample = probe.finish();
        assert_eq!(checksum_of(&resolved), baseline_checksum);
        if first {
            control_first.push_allocations(sample);
        } else {
            control_second.push_allocations(sample);
        }
    }
    print_receipt(
        "resolve_control_identical_code",
        trace.len(),
        &mut control_first,
        &mut control_second,
        &baseline_checksum,
        &format!(",\"cache_root\":\"{cache_kind}\""),
    );
}

/// Run one whole resolve through `leg`.
fn resolve(
    runtime: &tokio::runtime::Runtime,
    fetcher: &Arc<MemoryFetcher>,
    leg: Leg,
) -> ResolvedInput {
    runtime.block_on(async {
        match leg {
            Leg::Baseline => baseline_resolve::resolve(BASE_URL, None, fetcher.as_ref()).await,
            Leg::Optimized => resolve_with_fetcher(BASE_URL, None, fetcher.clone()).await,
        }
        .unwrap_or_else(|error| panic!("{} resolve failed: {error}", leg.label()))
    })
}

/// Fold a resolved result into a checksum over the cached bytes and identity.
fn checksum_of(resolved: &ResolvedInput) -> String {
    let bytes = std::fs::read(&resolved.local_path).expect("cached file readable");
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    hasher.update(resolved.sha256.as_bytes());
    hasher.update(resolved.pinned_ref.as_bytes());
    hasher.update(resolved.format.as_deref().unwrap_or_default().as_bytes());
    sha256_hex(&hasher.finalize())
}

fn checksum_bytes(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

fn print_receipt(
    path: &str,
    fixture_bytes: usize,
    baseline: &mut Samples,
    optimized: &mut Samples,
    checksum: &str,
    extra: &str,
) {
    let (base_allocs, base_bytes, base_ns) = baseline.summary();
    let (opt_allocs, opt_bytes, opt_ns) = optimized.summary();
    let samples_per_leg = baseline.sample_count();
    println!(
        "{{\"path\":\"{path}\",\"fixture_bytes\":{fixture_bytes},\
         \"iterations\":{ITERATIONS},\"samples_per_leg\":{samples_per_leg},\
         \"baseline\":{{\"allocation_count\":{base_allocs},\"allocated_bytes\":{base_bytes},\
         \"median_nanoseconds\":{base_ns}}},\
         \"optimized\":{{\"allocation_count\":{opt_allocs},\"allocated_bytes\":{opt_bytes},\
         \"median_nanoseconds\":{opt_ns}}},\
         \"checksum\":\"{checksum}\"{extra}}}"
    );
}

/// Per-leg accumulated samples.
#[derive(Default)]
struct Samples {
    allocation_count: Vec<u64>,
    allocated_bytes: Vec<u64>,
    nanoseconds: Vec<u128>,
}

impl Samples {
    fn push_elapsed(&mut self, elapsed: u128) {
        self.nanoseconds.push(elapsed);
    }

    fn push_allocations(&mut self, probe: AllocationSample) {
        self.allocation_count.push(probe.allocation_count);
        self.allocated_bytes.push(probe.allocated_bytes);
    }

    fn median_u64(values: &mut [u64]) -> u64 {
        values.sort_unstable();
        values[values.len() / 2]
    }

    fn median_u128(values: &mut [u128]) -> u128 {
        values.sort_unstable();
        values[values.len() / 2]
    }

    fn summary(&mut self) -> (u64, u64, u128) {
        (
            Self::median_u64(&mut self.allocation_count),
            Self::median_u64(&mut self.allocated_bytes),
            Self::median_u128(&mut self.nanoseconds),
        )
    }

    fn sample_count(&self) -> usize {
        self.nanoseconds.len()
    }
}

/// A JSONL trace of approximately `bytes` bytes.
fn trace_fixture(bytes: usize) -> Vec<u8> {
    let mut trace = Vec::with_capacity(bytes + 128);
    let mut index = 0u64;
    while trace.len() < bytes {
        trace.extend_from_slice(
            format!(
                "{{\"timestamp\": {}, \"input_length\": {}, \"output_length\": {}, \
                 \"hash_ids\": [{}, {}, {}]}}\n",
                index * 105,
                1200 + index % 512,
                52 + index % 64,
                index % 97,
                (index + 1) % 97,
                (index + 2) % 97
            )
            .as_bytes(),
        );
        index += 1;
    }
    trace
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}
