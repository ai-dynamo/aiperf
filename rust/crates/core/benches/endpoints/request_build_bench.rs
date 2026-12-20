// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole request-construction cost for the native gRPC endpoints.
//!
//! Each sample is exactly one complete request build: `format_payload` (the
//! declarative body plan the dispatch path also asks for) followed by
//! `prepare_grpc_operation` (the provider protobuf the transport sends). Nothing
//! is measured per stage, so a saving that only moves work from one to the
//! other cannot register here.
//!
//! Raw capture is disabled, which is the default for a benchmark run.
//!
//! Every case also prints a digest of the encoded request bytes. The digest is
//! the wire-identity check: it must be identical before and after a change that
//! only removes work, otherwise the change altered what the server receives.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-core --features grpc-sglang,grpc-vllm --bench endpoints_request_build_bench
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

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use bytes::Bytes;
use serde_json::{Map, Value, json};
use uuid::Uuid;

/// Input token IDs per token-native request.
const INPUT_IDS: u32 = 1024;
/// Prompt bytes per text request.
const PROMPT_BYTES: usize = 4096;
/// Measured builds per case.
const ITERATIONS: usize = 200;
/// Discarded builds before measuring.
const WARMUP: usize = 8;

// ---------------------------------------------------------------------------
// Allocation accounting, scoped to the measuring thread.
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

impl CountingAlloc {
    #[inline]
    fn record(size: usize) {
        let _ = TRACK.try_with(|track| {
            if track.get() {
                let _ = ALLOCS.try_with(|count| count.set(count.get() + 1));
                let _ = BYTES.try_with(|bytes| bytes.set(bytes.get() + size as u64));
            }
        });
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct Sample {
    allocs: u64,
    bytes: u64,
    ns: u64,
}

fn measure(iterations: usize, mut operation: impl FnMut()) -> Vec<Sample> {
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        TRACK.with(|track| track.set(true));
        ALLOCS.with(|count| count.set(0));
        BYTES.with(|bytes| bytes.set(0));
        let started = Instant::now();
        operation();
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        TRACK.with(|track| track.set(false));
        samples.push(Sample {
            allocs: ALLOCS.with(Cell::get),
            bytes: BYTES.with(Cell::get),
            ns,
        });
    }
    samples
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn mean(values: &[u64]) -> u64 {
    values.iter().sum::<u64>() / u64::try_from(values.len()).unwrap_or(1)
}

/// FNV-1a over the encoded request bytes: a dependency-free wire identity.
fn digest(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn report(name: &str, samples: &[Sample], wire: &[u8]) {
    let mut allocs: Vec<u64> = samples.iter().map(|sample| sample.allocs).collect();
    let mut bytes: Vec<u64> = samples.iter().map(|sample| sample.bytes).collect();
    let mut ns: Vec<u64> = samples.iter().map(|sample| sample.ns).collect();
    println!(
        "{name:<34} allocs/op {:>8.1}  bytes/op {:>10.1}  median {:>9} ns  mean {:>9} ns  wire {} bytes  digest {:#018x}",
        mean(&allocs) as f64,
        mean(&bytes) as f64,
        median(&mut ns),
        mean(&ns),
        wire.len(),
        digest(wire),
    );
    black_box(median(&mut allocs));
    black_box(median(&mut bytes));
}

// ---------------------------------------------------------------------------
// Shared operation scaffolding.
// ---------------------------------------------------------------------------

fn prepared_endpoint(id: &str, extra: Map<String, Value>) -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .expect("built-in endpoint registry")
        .prepare(
            &EndpointId::new(id).expect("valid endpoint id"),
            RawEndpointConfig {
                streaming: true,
                extra: Some(extra),
                ..RawEndpointConfig::default()
            },
        )
        .expect("endpoint prepares")
}

fn prompt() -> String {
    "the quick brown fox jumps over the lazy dog ".repeat(PROMPT_BYTES / 44 + 1)[..PROMPT_BYTES]
        .to_owned()
}

fn token_turns() -> Vec<Turn> {
    vec![Turn {
        role: Some("user".into()),
        raw_token_ids: Some((0..INPUT_IDS).collect()),
        max_tokens: Some(128),
        ..Turn::default()
    }]
}

fn text_turns() -> Vec<Turn> {
    vec![Turn {
        role: Some("user".into()),
        texts: vec![Media::new(vec![prompt()])],
        max_tokens: Some(128),
        ..Turn::default()
    }]
}

/// One whole request build: the body plan the dispatch path asks for, then the
/// provider protobuf the transport sends.
fn build(endpoint: &dyn PreparedEndpoint, turns: &[Turn]) -> Bytes {
    let request = PreparedRequest::new(
        "bench-model",
        turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body plan");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            Uuid::from_u128(7),
            RawCapturePolicy::Disabled,
        )
        .expect("operation prepares");
    black_box(&body);
    operation.request().messages()[0].clone()
}

fn case(name: &str, endpoint: &dyn PreparedEndpoint, turns: &[Turn]) {
    for _ in 0..WARMUP {
        black_box(build(endpoint, turns));
    }
    let wire = build(endpoint, turns);
    let samples = measure(ITERATIONS, || {
        black_box(build(endpoint, turns));
    });
    report(name, &samples, &wire);
}

fn main() {
    let sglang_extra = Map::from_iter([
        ("stream_output_mode".into(), json!("cumulative")),
        (
            "sampling_params".into(),
            json!({"temperature": 0.25, "max_new_tokens": 128}),
        ),
    ]);
    let vllm_extra = Map::from_iter([(
        "sampling_params".into(),
        json!({"temperature": 0.25, "max_tokens": 128}),
    )]);
    let sglang = prepared_endpoint("sglang_runtime_v1_generate", sglang_extra.clone());
    let sglang_text = prepared_endpoint("sglang_runtime_v1_text_generate", sglang_extra);
    let vllm = prepared_endpoint("vllm_grpc_generate", vllm_extra);
    let token_turns = token_turns();
    let text_turns = text_turns();

    println!("\n=== whole request build (format_payload + prepare_grpc_operation) ===");
    case(
        "sglang generate  (1024 token ids)",
        sglang.as_ref(),
        &token_turns,
    );
    case(
        "sglang text      (4096-byte prompt)",
        sglang_text.as_ref(),
        &text_turns,
    );
    case(
        "vllm   text      (4096-byte prompt)",
        vllm.as_ref(),
        &text_turns,
    );
    case(
        "vllm   tokens    (1024 token ids)",
        vllm.as_ref(),
        &token_turns,
    );
}
