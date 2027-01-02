// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory cost of typed chat capture over the shared 153-payload (advertised 150-frame) streamed response.
//!
//! The record loop is private to the runtime HTTP sink, so this bench measures
//! the capture's per-frame work where it is resolvable.
//! Both cases decode each of the same 153 raw SSE `data` payloads (shared fixture `tests/fixtures/chat_capture_153.ndjson`) to
//! [`ChatChunk`]. The `ChatMessage` case additionally checks data-only fields and
//! charges their retained capacities (the capture filter's per-frame work), pushes the already-decoded
//! chunk through [`ChatToolCallAssembler::push_chunk`], and finalizes a
//! validated message carrying four tool calls. The gate is that `ChatMessage`
//! costs at most 15 microseconds more than `Auto` per response, compared as the
//! median of three alternating per-run medians in one session.
//!
//! Run each case separately with:
//!
//! ```text
//! cargo bench -p aiperf-core --bench endpoints_chat_capture_bench -- chat_capture/Auto
//! cargo bench -p aiperf-core --bench endpoints_chat_capture_bench -- chat_capture/ChatMessage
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

use std::hint::black_box;
use std::num::NonZeroU32;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use aiperf_core::endpoints::chat_chunk::ChatChunk;
use aiperf_core::endpoints::openai::ChatToolCallAssembler;
use aiperf_core::model::exchange::measure::ChatCapture;
use aiperf_core::model::exchange::measure::SseField;
use aiperf_core::model::exchange::measure::SseFieldName;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::transport::ResponseCapture;

/// Data-bearing payloads in the shared fixture: 142 content frames, 8 tool
/// deltas (4 header/argument pairs assembling 4 calls), and 3 control frames
/// (role, finish, usage). This is the advertised 150-frame stream (150
/// content-or-tool frames plus 3 control frames), so the 15 microsecond bound
/// applies to 153 payloads, the stricter reading.
const PAYLOADS: usize = 153;
const TOOL_CALLS: usize = 4;
const RAW_ENVELOPE_BYTES: u32 = 1 << 20;
const RETAINED_ENVELOPE_BYTES: u32 = 1 << 20;

/// One raw `data` payload per line. The runtime bench serves these exact bytes
/// over loopback SSE, so both capture benches share one fixture.
const FIXTURE: &str = include_str!("../../tests/endpoints/fixtures/chat_capture_153.ndjson");

fn payloads() -> Vec<&'static str> {
    let out: Vec<&'static str> = FIXTURE.lines().collect();
    assert_eq!(
        out.len(),
        PAYLOADS,
        "fixture must carry exactly 153 payloads"
    );
    out
}

fn capture_limits() -> (NonZeroU32, NonZeroU32) {
    let retained = NonZeroU32::new(RETAINED_ENVELOPE_BYTES).expect("nonzero retained envelope");
    let raw = NonZeroU32::new(RAW_ENVELOPE_BYTES).expect("nonzero raw envelope");
    match ResponseCapture::chat_message(raw, retained, None) {
        ResponseCapture::ChatMessage {
            max_response_bytes,
            max_retained_bytes,
            ..
        } => (max_response_bytes, max_retained_bytes),
        other => panic!("chat_message capture policy must be ChatMessage, got {other:?}"),
    }
}

fn decode_only(payloads: &[&str]) -> usize {
    let mut decoded = 0;
    for data in payloads {
        let chunk: ChatChunk = serde_json::from_str(data).expect("bench payload decodes");
        black_box(&chunk);
        decoded += 1;
    }
    decoded
}

fn decode_and_capture(
    payloads: &[&str],
    messages: &[SseMessage],
    raw: NonZeroU32,
    retained: NonZeroU32,
) -> (usize, ChatCapture) {
    let mut assembler = ChatToolCallAssembler::for_capture(raw, retained, None, false);
    let mut bytes = 0_usize;
    for (data, message) in payloads.iter().zip(messages) {
        let chunk: ChatChunk = serde_json::from_str(data).expect("bench payload decodes");
        assert!(
            message
                .packets
                .iter()
                .all(|field| field.name == SseFieldName::Data)
        );
        let fields = message.packets.iter().fold(0_usize, |total, field| {
            total.saturating_add(field.value.as_ref().map_or(0, String::capacity))
        });
        let field_list = if message.packets.spilled() {
            message
                .packets
                .capacity()
                .saturating_mul(std::mem::size_of::<SseField>())
        } else {
            0
        };
        bytes = bytes.saturating_add(fields).saturating_add(field_list);
        assert!(bytes <= raw.get() as usize);
        let _ = assembler.push_chunk(&chunk);
    }
    (bytes, assembler.finish_capture())
}

/// Prove, outside any timed closure, that the capture case completes and
/// finalizes a valid four-call message, so it cannot time a failed fast path.
fn assert_capture_is_valid(
    payloads: &[&str],
    messages: &[SseMessage],
    raw: NonZeroU32,
    retained: NonZeroU32,
) {
    assert_eq!(messages.len(), payloads.len());
    let (bytes, capture) = decode_and_capture(payloads, messages, raw, retained);
    assert_eq!(bytes, payloads.iter().map(|data| data.len()).sum::<usize>());
    assert!(
        capture.failure.is_none(),
        "capture failed: {:?}",
        capture.failure
    );
    let message = capture.message.expect("capture finalizes a message");
    assert_eq!(message.tool_calls.len(), TOOL_CALLS);
    for (index, call) in message.tool_calls.iter().enumerate() {
        assert_eq!(call.id.as_str(), format!("call_{index}"));
        assert_eq!(call.function.name, "bash");
        assert_eq!(
            call.function.arguments,
            format!("{{\"command\":\"ls -la {index}\"}}")
        );
    }
    assert_eq!(decode_only(payloads), PAYLOADS);
}

fn bench_chat_capture(criterion: &mut Criterion) {
    let payloads = payloads();
    let messages: Vec<_> = payloads
        .iter()
        .map(|data| SseMessage::parse(&format!("data: {data}"), 0))
        .collect();
    let (raw, retained) = capture_limits();
    assert_capture_is_valid(&payloads, &messages, raw, retained);

    let mut group = criterion.benchmark_group("chat_capture");
    group.bench_function("Auto", |bencher| bencher.iter(|| decode_only(&payloads)));
    group.bench_function("ChatMessage", |bencher| {
        bencher.iter(|| decode_and_capture(&payloads, &messages, raw, retained))
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(100)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(10));
    targets = bench_chat_capture
}
criterion_main!(benches);
