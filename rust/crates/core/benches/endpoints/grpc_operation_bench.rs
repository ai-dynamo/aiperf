// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation cost of one native gRPC endpoint operation.
//!
//! Each sample is exactly one complete endpoint-side call: `prepare_grpc_operation`
//! for the request, `GrpcResponseSequence::decode` for every response frame in
//! order, then `finish` with the terminal transport status. Nothing is measured
//! per stage, so a saving that only moves work between prepare and decode cannot
//! register here.
//!
//! Raw capture is disabled, which is the default for a benchmark run: no
//! canonical request or response projection is retained, so any projection work
//! still performed is pure waste and shows up directly in the sample.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-core --features grpc-sglang,grpc-vllm,test-util --bench endpoints_grpc_operation_bench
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

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
};
use aiperf_core::grpc_protocols::sglang::{GenerateResponse, TextGenerateResponse};
use aiperf_core::grpc_protocols::vllm::{FinishInfo, GenerateResponse as VllmGenerateResponse};
use aiperf_core::grpc_protocols::vllm::{SequenceOutput, finish_info};
use aiperf_core::grpc_protocols::{GrpcResponseFrame, GrpcStatusFacts, GrpcTransportEnd};
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use bytes::Bytes;
use prost::Message;
use serde_json::{Map, Value, json};
use uuid::Uuid;

/// Response frames per streamed operation.
const FRAMES: usize = 128;
/// Measured operations per case.
const ITERATIONS: usize = 200;
/// Discarded operations before measuring.
const WARMUP: usize = 8;

// ---------------------------------------------------------------------------
// Allocation accounting, scoped to the measuring thread.
// ---------------------------------------------------------------------------

// The instrument lives in `aiperf_core::host_probe::test_util`: that
// module owns the audited `GlobalAlloc` implementation and the thread-local
// interval. Installing it here keeps receipts comparable with the other
// allocation benches and leaves no local `unsafe` impl to justify.
#[global_allocator]
static TEST_ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

struct Sample {
    allocs: u64,
    bytes: u64,
    ns: u64,
}

fn measure(iterations: usize, mut operation: impl FnMut()) -> Vec<Sample> {
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let probe = AllocationProbe::start();
        let started = Instant::now();
        operation();
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let sample = probe.finish();
        samples.push(Sample {
            allocs: sample.allocation_count,
            bytes: sample.allocated_bytes,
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

fn report(name: &str, samples: &[Sample]) {
    let mut allocs: Vec<u64> = samples.iter().map(|sample| sample.allocs).collect();
    let mut bytes: Vec<u64> = samples.iter().map(|sample| sample.bytes).collect();
    let mut ns: Vec<u64> = samples.iter().map(|sample| sample.ns).collect();
    println!(
        "{name:<28} allocs/op {:>8.1}  bytes/op {:>10.1}  median {:>9} ns  mean {:>9} ns",
        mean(&allocs) as f64,
        mean(&bytes) as f64,
        median(&mut ns),
        mean(&ns),
    );
    black_box(median(&mut allocs));
    black_box(median(&mut bytes));
}

// ---------------------------------------------------------------------------
// Shared operation scaffolding.
// ---------------------------------------------------------------------------

/// Build one prepared endpoint with the authored `endpoint.extra` its dialect
/// accepts. SGLang requires `stream_output_mode`; vLLM rejects any key other
/// than `sampling_params`.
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

fn terminal_end() -> GrpcTransportEnd {
    GrpcTransportEnd {
        status: GrpcStatusFacts {
            code: 0,
            message: String::new(),
            details: Bytes::new(),
            http_status: 200,
        },
        response_metadata: BTreeMap::new(),
        trailers: BTreeMap::new(),
    }
}

fn frame<M: Message>(message: &M) -> GrpcResponseFrame {
    GrpcResponseFrame::new(0, Bytes::from(message.encode_to_vec()))
}

// ---------------------------------------------------------------------------
// SGLang runtime.v1 GenerateStream.
// ---------------------------------------------------------------------------

fn sglang_turns() -> Vec<Turn> {
    vec![Turn {
        role: Some("user".into()),
        raw_token_ids: Some((0..64).collect()),
        max_tokens: Some(128),
        ..Turn::default()
    }]
}

fn sglang_frames() -> Vec<GrpcResponseFrame> {
    (0..FRAMES)
        .map(|index| {
            let finished = index + 1 == FRAMES;
            let mut meta_info = std::collections::HashMap::new();
            meta_info.insert("completion_tokens".to_string(), (index + 1).to_string());
            meta_info.insert("prompt_tokens".to_string(), "64".to_string());
            frame(&GenerateResponse {
                output_ids: (0..=index as i32).collect(),
                meta_info,
                finished,
                text: None,
            })
        })
        .collect()
}

fn run_sglang(endpoint: &dyn PreparedEndpoint, turns: &[Turn], frames: &[GrpcResponseFrame]) {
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
    black_box(operation.request());
    let (_, _, _, mut sequence) = operation.into_parts();
    for frame in frames {
        black_box(sequence.decode(frame).expect("frame decodes"));
    }
    black_box(sequence.finish(terminal_end()).expect("sequence commits"));
}

// ---------------------------------------------------------------------------
// SGLang runtime.v1 GenerateStream, text form (control for the same path).
// ---------------------------------------------------------------------------

fn sglang_text_turns() -> Vec<Turn> {
    vec![Turn {
        role: Some("user".into()),
        texts: vec![Media::new(vec!["bench prompt".into()])],
        max_tokens: Some(128),
        ..Turn::default()
    }]
}

fn sglang_text_frames() -> Vec<GrpcResponseFrame> {
    (0..FRAMES)
        .map(|index| {
            let finished = index + 1 == FRAMES;
            let mut meta_info = std::collections::HashMap::new();
            meta_info.insert("completion_tokens".to_string(), (index + 1).to_string());
            frame(&TextGenerateResponse {
                text: "x".repeat(index + 1),
                meta_info,
                finished,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// vLLM Inference/GenerateStream (token-native control).
// ---------------------------------------------------------------------------

fn vllm_turns() -> Vec<Turn> {
    vec![Turn {
        role: Some("user".into()),
        texts: vec![Media::new(vec!["bench prompt".into()])],
        max_tokens: Some(128),
        ..Turn::default()
    }]
}

fn vllm_frames() -> Vec<GrpcResponseFrame> {
    (0..FRAMES)
        .map(|index| {
            let finished = index + 1 == FRAMES;
            frame(&VllmGenerateResponse {
                outputs: Some(SequenceOutput {
                    index: 0,
                    text: "x".to_string(),
                    token_ids: vec![index as u32],
                    num_tokens: 1,
                    finish_info: finished.then(|| FinishInfo {
                        num_output_tokens: FRAMES as u32,
                        finish_reason: finish_info::FinishReason::Stop as i32,
                        ..FinishInfo::default()
                    }),
                    ..SequenceOutput::default()
                }),
                ..VllmGenerateResponse::default()
            })
        })
        .collect()
}

fn run_vllm(endpoint: &dyn PreparedEndpoint, turns: &[Turn], frames: &[GrpcResponseFrame]) {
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
            Uuid::from_u128(9),
            RawCapturePolicy::Disabled,
        )
        .expect("operation prepares");
    black_box(operation.request());
    let (_, _, _, mut sequence) = operation.into_parts();
    for frame in frames {
        black_box(sequence.decode(frame).expect("frame decodes"));
    }
    black_box(sequence.finish(terminal_end()).expect("sequence commits"));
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
    let sglang_turns = sglang_turns();
    let sglang_text_turns = sglang_text_turns();
    let vllm_turns = vllm_turns();
    let sglang_frames = sglang_frames();
    let sglang_text_frames = sglang_text_frames();
    let vllm_frames = vllm_frames();

    for _ in 0..WARMUP {
        run_sglang(sglang.as_ref(), &sglang_turns, &sglang_frames);
        run_sglang(
            sglang_text.as_ref(),
            &sglang_text_turns,
            &sglang_text_frames,
        );
        run_vllm(vllm.as_ref(), &vllm_turns, &vllm_frames);
    }

    report(
        "sglang_generate/tokens",
        &measure(ITERATIONS, || {
            run_sglang(sglang.as_ref(), &sglang_turns, &sglang_frames)
        }),
    );
    report(
        "sglang_text_generate/text",
        &measure(ITERATIONS, || {
            run_sglang(
                sglang_text.as_ref(),
                &sglang_text_turns,
                &sglang_text_frames,
            )
        }),
    );
    report(
        "vllm_grpc_generate/tokens",
        &measure(ITERATIONS, || {
            run_vllm(vllm.as_ref(), &vllm_turns, &vllm_frames)
        }),
    );
}
