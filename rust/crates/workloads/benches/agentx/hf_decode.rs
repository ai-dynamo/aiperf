// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HuggingFace-hosted WEKA JSONL source-decode calibration:
//! `cargo bench -p aiperf-workloads --features bench-support --bench agentx_hf_decode`.
//!
//! Measures the physical JSONL source boundary every revision-pinned
//! HuggingFace-hosted WEKA corpus takes (`hf_dataset::prepare::decode`): frame
//! the physical bytes into rows, freeze the feature shape, validate every row
//! against it, project the row, and parse the typed [`WekaTrace`]. It prints one
//! JSON receipt line describing a single whole decode: the median allocation
//! count, allocated bytes and wall time, plus the trace count and a content
//! checksum.
//!
//! Allocation counts are the primary evidence: exact integers produced by the
//! counting allocator, so comparing two builds is not sensitive to machine
//! drift on a shared host. The process-global scope is required because the
//! typed parse fans out over rayon. The pool is pinned to a fixed worker count
//! (`AIPERF_HF_BENCH_THREADS`, default 8) and recorded in the receipt; the
//! allocator counts across threads, so a worker-count change could not hide
//! allocations. Timing is reported as a secondary signal. The checksum is a
//! stable fold over the decoded traces, so any change in loaded content is
//! detectable independently of both counters.
//!
//! The fixture is one physical batch of [`TRACES`] authored traces, each with
//! [`REQUESTS`] normal/streaming calls and a nested subagent. That is the
//! single-batch shape the frozen-shape path is optimised for, and it keeps the
//! receipt a pure function of the fixture.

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

use std::fmt::Write as _;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::process_global::AllocationProbe;
use aiperf_workloads::agentx::hf_dataset::bench_support::decode_jsonl_source;
use aiperf_workloads::agentx::trace::{WekaInnerRequest, WekaRequest, WekaTrace};
use aiperf_workloads::dataset::huggingface::jsonl_source::{
    JsonRepresentation, JsonlBatch, JsonlFile, JsonlSource,
};
use serde_json::json;

/// Authored traces in the fixture.
const TRACES: usize = 8;
/// Top-level requests per trace.
const REQUESTS: usize = 64;
/// Inner requests in each trace's nested subagent.
const INNER_REQUESTS: usize = 16;
/// KV-cache hash ids carried by each request.
const HASH_IDS: usize = 64;
/// Cache-block size, matching the published WEKA corpora.
const BLOCK_SIZE: i64 = 16;
/// Model name carried by every request.
const MODEL: &str = "claude-sonnet-4-5-20250929";
/// Source label recorded in loader diagnostics.
const SOURCE_NAME: &str = "hf-decode-bench";
const WARMUP_ITERATIONS: u64 = 3;
const MEASURED_ITERATIONS: u64 = 10;

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown calibration argument");
    }

    let warmup_iterations = env_usize("AIPERF_HF_BENCH_WARMUP", WARMUP_ITERATIONS as usize);
    let measured_iterations = env_usize("AIPERF_HF_BENCH_ITERATIONS", MEASURED_ITERATIONS as usize);
    let threads = env_usize("AIPERF_HF_BENCH_THREADS", 8);

    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("install the fixed rayon pool");

    let expected = Shape::of(&load());
    assert!(expected.traces > 0, "fixture decoded no traces");
    assert!(expected.requests > 0, "fixture decoded no requests");

    for _ in 0..warmup_iterations {
        assert_eq!(
            Shape::of(&load()),
            expected,
            "warmup must decode the fixture"
        );
    }

    let mut allocation_counts = Vec::with_capacity(measured_iterations);
    let mut allocated_bytes = Vec::with_capacity(measured_iterations);
    let mut elapsed_nanos = Vec::with_capacity(measured_iterations);

    // Elapsed pass: no allocation probe is active.
    for _ in 0..measured_iterations {
        let source = source();
        let start = Instant::now();
        let traces = decode(source);
        let elapsed = start.elapsed();
        assert_eq!(
            Shape::of(&traces),
            expected,
            "every iteration must decode the fixture"
        );
        elapsed_nanos.push(u64::try_from(elapsed.as_nanos()).expect("iteration fits u64"));
    }

    // Allocation pass: the same decode again, this time counted.
    for _ in 0..measured_iterations {
        let source = source();
        let probe = AllocationProbe::start();
        let traces = decode(source);
        let sample = probe.finish();
        assert_eq!(
            Shape::of(&traces),
            expected,
            "every counted iteration must decode the fixture"
        );
        allocation_counts.push(sample.allocation_count);
        allocated_bytes.push(sample.allocated_bytes);
    }

    // Outside the measured interval: the fold allocates, and it must not enter
    // the counters it is used to interpret.
    let traces = load();
    assert_eq!(
        Shape::of(&traces),
        expected,
        "checksum decode must be the whole fixture"
    );
    let checksum = checksum(&traces);

    println!(
        "{}",
        json!({
            "format": "hf_dataset",
            "iterations": measured_iterations,
            "threads": threads,
            "allocation_count": median(&mut allocation_counts),
            "allocated_bytes": median(&mut allocated_bytes),
            "nanoseconds": median(&mut elapsed_nanos),
            "traces": expected.traces,
            "requests": expected.requests,
            "checksum": checksum,
        })
    );
}

/// Override a bench loop bound or worker count.
fn env_usize(name: &str, default: usize) -> usize {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a positive integer")),
        Err(_) => default,
    }
}

/// Decode the fixture, panicking with the loader's own diagnostic on failure.
fn load() -> Vec<(String, WekaTrace)> {
    decode(source())
}

fn decode(source: JsonlSource) -> Vec<(String, WekaTrace)> {
    decode_jsonl_source(source, SOURCE_NAME).expect("the calibration fixture must decode")
}

/// One physical batch holding every authored trace, one document per line.
fn source() -> JsonlSource {
    let mut bytes = String::new();
    for trace in 0..TRACES {
        push_trace(&mut bytes, trace);
        bytes.push('\n');
    }
    let len = bytes.len() as u64;
    JsonlSource {
        files: vec![JsonlFile {
            label: SOURCE_NAME.to_owned(),
            shard_index: 0,
            batches: vec![JsonlBatch {
                bytes: bytes.into(),
                source_byte_range: 0..len,
                batch_index: 0,
                stripped_bom_bytes: 0,
                representation: JsonRepresentation::Lines,
            }],
        }],
        max_rows: None,
    }
}

/// Deterministic wide hash id above `i64::MAX` but inside `u64`, and a multiple
/// of 2048 so it is exactly representable as `f64`: the projection must leave
/// the lexeme unchanged rather than round it.
fn hash_id(trace: usize, request: usize, index: usize) -> i128 {
    10_000_000_000_000_000_000 + ((trace * 1_000_000 + request * 1_000 + index) as i128) * 4096
}

fn push_trace(out: &mut String, trace: usize) {
    write!(
        out,
        "{{\"id\":\"hf-decode-{trace:03}\",\"models\":[\"{MODEL}\"],\
         \"block_size\":{BLOCK_SIZE},\"hash_id_scope\":\"local\",\"tool_tokens\":0,\
         \"system_tokens\":0,\"requests\":["
    )
    .expect("write into a String");

    let mut first = true;
    for request in 0..REQUESTS {
        if !first {
            out.push(',');
        }
        first = false;
        let streaming = request % 4 == 0;
        let tag = if streaming { "s" } else { "n" };
        write!(
            out,
            "{{\"t\":{:.3},\"type\":\"{tag}\",\"model\":\"{MODEL}\",\"in\":{},\"out\":{},\
             \"hash_ids\":[",
            1.0 + 2.0 * request as f64,
            512 + request * 16,
            64 + request % 32,
        )
        .expect("write into a String");
        for index in 0..HASH_IDS {
            if index > 0 {
                out.push(',');
            }
            write!(out, "{}", hash_id(trace, request, index)).expect("write into a String");
        }
        out.push(']');
        if streaming {
            write!(out, ",\"ttft\":{:.3}", 0.05 + request as f64 * 0.001)
                .expect("write into a String");
        }
        out.push('}');
    }

    // Nested subagent: exercises the recursive shape inference and projection
    // over a second request list.
    out.push(',');
    write!(
        out,
        "{{\"t\":{:.3},\"type\":\"subagent\",\"agent_id\":\"agent-{trace:03}\",\
         \"subagent_type\":\"Explore\",\"duration_ms\":8400,\"total_tokens\":9000,\
         \"tool_use_count\":12,\"status\":\"completed\",\"models\":[\"{MODEL}\"],\
         \"tool_tokens\":0,\"system_tokens\":0,\"requests\":[",
        1.0 + REQUESTS as f64,
    )
    .expect("write into a String");
    for request in 0..INNER_REQUESTS {
        if request > 0 {
            out.push(',');
        }
        write!(
            out,
            "{{\"t\":{:.3},\"type\":\"n\",\"model\":\"{MODEL}\",\"in\":{},\"out\":{},\
             \"hash_ids\":[",
            2.0 + request as f64,
            256 + request * 8,
            32 + request % 16,
        )
        .expect("write into a String");
        for index in 0..HASH_IDS / 4 {
            if index > 0 {
                out.push(',');
            }
            write!(out, "{}", hash_id(trace, REQUESTS + request, index))
                .expect("write into a String");
        }
        out.push_str("]}");
    }
    // Close the subagent object, then the trace's own `requests` array and the
    // trace object.
    out.push_str("]}");
    out.push_str("]}");
}

/// What one whole decode produced, used to prove every iteration decoded the
/// same fixture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shape {
    traces: usize,
    requests: usize,
}

impl Shape {
    fn of(traces: &[(String, WekaTrace)]) -> Self {
        Self {
            traces: traces.len(),
            requests: traces
                .iter()
                .map(|(_, trace)| {
                    trace.requests.len()
                        + trace
                            .requests
                            .iter()
                            .filter_map(|request| match request {
                                WekaRequest::Subagent(entry) => Some(entry.requests.len()),
                                _ => None,
                            })
                            .sum::<usize>()
                })
                .sum(),
        }
    }
}

/// Stable fold over the decoded content: FNV-1a 64 over every trace id, every
/// request's timing and token geometry, and every hash id. Any content change
/// moves it.
fn checksum(traces: &[(String, WekaTrace)]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    hash = fold(hash, traces.len() as u64);
    for (key, trace) in traces {
        hash = fold_bytes(hash, key.as_bytes());
        hash = fold_bytes(hash, trace.id.as_bytes());
        hash = fold(hash, trace.requests.len() as u64);
        for request in &trace.requests {
            match request {
                WekaRequest::Normal(inner) => {
                    hash = fold(hash, 0);
                    fold_request(
                        &mut hash,
                        inner.t,
                        inner.input_length,
                        inner.output_length,
                        &inner.hash_ids,
                    );
                }
                WekaRequest::Streaming(inner) => {
                    hash = fold(hash, 1);
                    fold_request(
                        &mut hash,
                        inner.t,
                        inner.input_length,
                        inner.output_length,
                        &inner.hash_ids,
                    );
                }
                WekaRequest::Subagent(entry) => {
                    hash = fold(hash, 2);
                    hash = fold_bytes(hash, entry.agent_id.as_bytes());
                    hash = fold(hash, entry.requests.len() as u64);
                    for request in &entry.requests {
                        match request {
                            WekaInnerRequest::Normal(inner) => {
                                hash = fold(hash, 0);
                                fold_request(
                                    &mut hash,
                                    inner.t,
                                    inner.input_length,
                                    inner.output_length,
                                    &inner.hash_ids,
                                );
                            }
                            WekaInnerRequest::Streaming(inner) => {
                                hash = fold(hash, 1);
                                fold_request(
                                    &mut hash,
                                    inner.t,
                                    inner.input_length,
                                    inner.output_length,
                                    &inner.hash_ids,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    hash
}

fn fold_request(hash: &mut u64, t: f64, input: i64, output: i64, hash_ids: &[i128]) {
    *hash = fold(*hash, t.to_bits());
    *hash = fold(*hash, input as u64);
    *hash = fold(*hash, output as u64);
    *hash = fold(*hash, hash_ids.len() as u64);
    for id in hash_ids {
        *hash = fold(*hash, *id as u64);
        *hash = fold(*hash, (*id >> 64) as u64);
    }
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

/// Median of one measured quantity across the measured iterations.
fn median(values: &mut [u64]) -> u64 {
    assert!(!values.is_empty(), "at least one measured iteration");
    values.sort_unstable();
    values[values.len() / 2]
}
