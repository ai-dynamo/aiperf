// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Revision JSONL source calibration:
//! `cargo bench -p aiperf-workloads --bench dataset_huggingface_revision_source`.
//!
//! Measures the whole revision-pinned JSONL acquisition
//! (`load_revision_jsonl_source`) in one interval: resolve the split, download
//! every shard through `hf-hub`, and frame each shard's physical bytes. It
//! prints one JSON receipt per case: multi-shard and single-shard.
//!
//! The fixture is a synthetic Hub served by an in-process HTTP stub that holds
//! each shard body for [`SHARD_LATENCY`] and serves connections concurrently,
//! so the receipt's wall time is what a download worker pool can move. Every
//! iteration downloads into a fresh `HF_HOME`, so no iteration is served from
//! the cache. Allocation counts are the primary, machine-independent evidence
//! and are taken in a separate probe-enabled pass, because an active
//! process-global interval serializes every worker and would dominate the
//! elapsed measurement. The checksum is a stable fold over the framed source,
//! so any change in content is detectable independently of both counters.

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

use std::io::{BufRead, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_workloads::dataset::DatasetFetcher;
use aiperf_workloads::dataset::error::Result;
use aiperf_workloads::dataset::huggingface::jsonl_source::JsonlSource;
use aiperf_workloads::dataset::huggingface::load_revision_jsonl_source;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use async_trait::async_trait;
use bytes::Bytes;

const DATASET: &str = "acme/revision-source";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const ROWS_PER_SHARD: usize = 8;
const SHARD_LATENCY: Duration = Duration::from_millis(5);
const WARMUP_ITERATIONS: u64 = 2;
const TIMED_ITERATIONS: u64 = 10;
const ALLOC_ITERATIONS: u64 = 3;

/// One served shard.
struct Shard {
    path: String,
    body: Bytes,
}

/// A concurrent Hub stub that holds each shard body for a fixed latency.
struct StubHub {
    endpoint: String,
    shutdown: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl StubHub {
    fn serving(shards: Vec<Shard>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the stub Hub");
        listener
            .set_nonblocking(true)
            .expect("nonblocking stub Hub");
        let port = listener.local_addr().expect("stub Hub address").port();
        let shutdown = Arc::new(AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);
        let shards = Arc::new(shards);
        let join = std::thread::spawn(move || {
            while !thread_shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        // Serve each connection on its own thread so concurrent
                        // shard downloads actually overlap.
                        let shards = Arc::clone(&shards);
                        std::thread::spawn(move || serve_connection(stream, shards.as_slice()));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            endpoint: format!("http://127.0.0.1:{port}"),
            shutdown,
            join: Some(join),
        }
    }
}

impl Drop for StubHub {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(self.endpoint.strip_prefix("http://").unwrap());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn serve_connection(mut stream: std::net::TcpStream, shards: &[Shard]) {
    let mut reader = std::io::BufReader::new(match stream.try_clone() {
        Ok(clone) => clone,
        Err(_) => return,
    });
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return;
    }
    let mut range = String::new();
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                if line.trim().is_empty() {
                    break;
                }
                if let Some(value) = line
                    .strip_prefix("Range:")
                    .or_else(|| line.strip_prefix("range:"))
                {
                    range = value.trim().to_owned();
                }
            }
            Err(_) => break,
        }
    }
    let path = request_line.split_whitespace().nth(1).unwrap_or("");
    let (status, headers, payload): (&str, Vec<(&str, String)>, Vec<u8>) =
        if path.starts_with("/api/datasets/") {
            (
                "200 OK",
                vec![("Content-Type", "application/json".to_owned())],
                metadata_body(shards),
            )
        } else if let Some((_, tail)) = path.split_once(&format!("/resolve/{COMMIT}/")) {
            let tail = tail.split('?').next().unwrap_or(tail);
            match shards.iter().find(|shard| shard.path == tail) {
                Some(shard) if range == "bytes=0-0" => (
                    "206 Partial Content",
                    vec![
                        // The etag names the cache blob, so it must be unique
                        // per shard; a shared etag makes hf-hub serialize every
                        // shard on one blob lock.
                        ("etag", format!("\"etag-{}\"", shard.path.replace('/', "-"))),
                        ("x-repo-commit", COMMIT.to_owned()),
                        ("Content-Range", format!("bytes 0-0/{}", shard.body.len())),
                    ],
                    Vec::new(),
                ),
                Some(shard) => {
                    std::thread::sleep(SHARD_LATENCY);
                    ("200 OK", Vec::new(), shard.body.to_vec())
                }
                None => ("404 Not Found", Vec::new(), Vec::new()),
            }
        } else {
            ("404 Not Found", Vec::new(), Vec::new())
        };
    let mut response = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
        payload.len()
    );
    for (name, value) in headers {
        response.push_str(&format!("{name}: {value}\r\n"));
    }
    response.push_str("\r\n");
    if stream.write_all(response.as_bytes()).is_ok() {
        let _ = stream.write_all(&payload);
    }
    let _ = stream.flush();
}

fn metadata_body(shards: &[Shard]) -> Vec<u8> {
    let siblings: Vec<serde_json::Value> = shards
        .iter()
        .map(|shard| {
            serde_json::json!({
                "rfilename": shard.path,
                "size": shard.body.len(),
            })
        })
        .collect();
    serde_json::json!({"sha": COMMIT, "siblings": siblings})
        .to_string()
        .into_bytes()
}

/// The metadata fetcher. `allows_hf_hub_streaming` opts the shards into the
/// `hf-hub` download path the source actually uses; the metadata itself is
/// served from memory so the stub only has to carry shard bodies.
struct MetadataHub {
    metadata: Bytes,
}

#[async_trait]
impl DatasetFetcher for MetadataHub {
    async fn fetch(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        Ok(self.metadata.clone())
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }

    fn allows_hf_hub_streaming(&self) -> bool {
        true
    }
}

fn config(shards: &[Shard]) -> LoadConfig {
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: DATASET.to_owned(),
        config: "default".to_owned(),
        split: "train".to_owned(),
        max_rows: None,
        revision: Some(COMMIT.to_owned()),
    });
    config.fetcher = Arc::new(MetadataHub {
        metadata: Bytes::from(metadata_body(shards)),
    });
    config.bearer_token = None;
    config
}

fn shards(count: usize) -> Vec<Shard> {
    (0..count)
        .map(|index| {
            let mut body = String::new();
            for row in 0..ROWS_PER_SHARD {
                body.push_str(&format!("{{\"shard\":{index},\"row\":{row}}}\n"));
            }
            Shard {
                path: format!("data/train-{index:05}-of-{count:05}.jsonl"),
                body: Bytes::from(body),
            }
        })
        .collect()
}

/// Run `f` with a fresh `HF_HOME` pointed at `endpoint`, so every iteration
/// downloads instead of reading the previous iteration's cache.
fn with_fresh_cache<T>(endpoint: &str, f: impl FnOnce() -> T) -> T {
    let home = tempfile::tempdir().expect("create a fresh HF_HOME");
    // SAFETY: environment mutation happens before workers start and after
    // block_on joins the blocking task and its scoped threads. No other code
    // reads these variables concurrently with mutation.
    unsafe {
        std::env::set_var("HF_HOME", home.path());
        std::env::set_var("HF_ENDPOINT", endpoint);
    }
    let out = f();
    unsafe {
        std::env::remove_var("HF_HOME");
        std::env::remove_var("HF_ENDPOINT");
    }
    out
}

/// Order-sensitive fold over the framed source: labels, shard indices, and the
/// exact physical bytes of every batch.
fn source_checksum(source: &JsonlSource) -> u64 {
    fn feed(hash: &mut u64, bytes: &[u8]) {
        for byte in bytes {
            *hash ^= u64::from(*byte);
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for file in &source.files {
        feed(&mut hash, file.label.as_bytes());
        feed(&mut hash, &(file.shard_index as u64).to_le_bytes());
        for batch in &file.batches {
            feed(&mut hash, &batch.bytes);
            feed(&mut hash, b"\x1f");
        }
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
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the calibration runtime");

    for (name, shard_count) in [("multi-shard", 8usize), ("single-shard", 1)] {
        let shards = shards(shard_count);
        let stub = StubHub::serving(
            shards
                .iter()
                .map(|shard| Shard {
                    path: shard.path.clone(),
                    body: shard.body.clone(),
                })
                .collect(),
        );
        let endpoint = stub.endpoint.clone();
        let config = config(&shards);
        let load = || {
            with_fresh_cache(&endpoint, || {
                runtime
                    .block_on(load_revision_jsonl_source(&config))
                    .expect("load the calibration fixture")
                    .expect("the fixture must take the streaming path")
            })
        };
        for _ in 0..WARMUP_ITERATIONS {
            std::hint::black_box(load());
        }
        let source = load();
        assert_eq!(source.files.len(), shard_count);
        let checksum = source_checksum(&source);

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

        println!(
            "{{\"format\":\"huggingface-revision-source\",\"case\":\"{name}\",\
             \"shards\":{shard_count},\"rows_per_shard\":{ROWS_PER_SHARD},\
             \"timed_iterations\":{TIMED_ITERATIONS},\
             \"allocation_iterations\":{ALLOC_ITERATIONS},\
             \"allocation_count\":{},\"allocated_bytes\":{},\
             \"median_nanoseconds\":{median_nanoseconds},\"checksum\":{checksum},\
             \"counting_allocator\":\"bench-installed\"}}",
            sample.allocation_count, sample.allocated_bytes,
        );
    }
}
