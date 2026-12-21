// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-token cost of [`read_sse`] framing and decode, for both delimiter
//! styles and both chunking shapes.
//!
//! The existing `http_operation_bench` streams only LF-delimited frames, so
//! CRLF framing is not covered there. This bench drives the reader directly
//! with the same 153-frame stream in four shapes:
//!
//! * `lf_per_frame` / `crlf_per_frame` — one frame per network chunk.
//! * `lf_coalesced` / `crlf_coalesced` — the whole stream in one chunk, which
//!   is where a per-frame probe for the absent delimiter rescans the whole
//!   remaining buffer and makes framing quadratic.
//! * `crlf_multiline_per_frame` / `crlf_multiline_coalesced` — frames with an
//!   `event:` line before `data:`, so the parse takes the CR/LF normalization
//!   path instead of the single-line `data:` fast path.
//!
//! Every case must deliver the identical 153 messages with identical data, so
//! a faster shape that changes framing fails instead of reporting a number.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-core --bench transport_http_wire_sse_read_bench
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
use std::rc::Rc;
use std::time::Instant;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::sse::read_sse;
use bytes::Bytes;
use futures::stream;

/// Frames per stream, matching the 153-frame chat capture shape.
const FRAMES: usize = 153;
/// Measured passes per case.
const ITERATIONS: usize = 21;
/// Discarded passes before measuring.
const WARMUP: usize = 3;

// ---------------------------------------------------------------------------
// Allocation accounting, scoped to the measuring thread.
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

impl CountingAlloc {
    #[inline]
    fn record() {
        let _ = TRACK.try_with(|track| {
            if track.get() {
                let _ = ALLOCS.try_with(|count| count.set(count.get() + 1));
            }
        });
    }
}

// SAFETY: every operation delegates unchanged to `System` with its original
// pointer/layout contract. The counter only touches a thread-local cell and
// never allocates or unwinds.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::record();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::record();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::record();
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// One chat-shaped content frame with the given delimiter.
///
/// A `multiline` frame carries an `event:` line before the `data:` line, so the
/// message parse takes the CR/LF normalization path (the single-line `data:`
/// fast path skips it).
fn frame(index: usize, delimiter: &str, multiline: bool) -> String {
    let payload = format!("{{\"choices\":[{{\"delta\":{{\"content\":\"tok{index}\"}}}}]}}");
    if multiline {
        let line = if delimiter == "\r\n\r\n" {
            "\r\n"
        } else {
            "\n"
        };
        format!("event: message{line}data: {payload}{delimiter}")
    } else {
        format!("data: {payload}{delimiter}")
    }
}

/// The expected `data:` payload for frame `index`.
fn expected_data(index: usize) -> String {
    format!("{{\"choices\":[{{\"delta\":{{\"content\":\"tok{index}\"}}}}]}}")
}

/// Build the chunk stream for one case: `coalesced` puts all frames in one
/// chunk, otherwise each frame is its own chunk.
fn chunks(delimiter: &str, coalesced: bool, multiline: bool) -> Vec<Bytes> {
    if coalesced {
        let mut body = String::new();
        for index in 0..FRAMES {
            body.push_str(&frame(index, delimiter, multiline));
        }
        vec![Bytes::from(body)]
    } else {
        (0..FRAMES)
            .map(|index| Bytes::from(frame(index, delimiter, multiline)))
            .collect()
    }
}

/// Run one pass and assert the delivered content is unchanged.
fn run_once(
    runtime: &tokio::runtime::Runtime,
    local: &tokio::task::LocalSet,
    chunks: &[Bytes],
) -> usize {
    let clock: Rc<dyn Clock> = RealClock::new();
    let source = stream::iter(chunks.iter().cloned().map(Ok));
    let mut count = 0_usize;
    local.block_on(runtime, async {
        read_sse(
            source,
            clock,
            aiperf_core::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
            |message: SseMessage| {
                assert_eq!(
                    message.data().as_deref(),
                    Some(expected_data(count).as_str()),
                    "frame {count} content"
                );
                count += 1;
            },
        )
        .await
        .expect("reader completes");
    });
    count
}

struct Sample {
    allocs: u64,
    ns: u64,
}

fn measure(
    runtime: &tokio::runtime::Runtime,
    local: &tokio::task::LocalSet,
    chunks: &[Bytes],
    iterations: usize,
) -> Vec<Sample> {
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        TRACK.with(|track| track.set(true));
        ALLOCS.with(|count| count.set(0));
        let started = Instant::now();
        black_box(run_once(runtime, local, chunks));
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        TRACK.with(|track| track.set(false));
        samples.push(Sample {
            allocs: ALLOCS.with(Cell::get),
            ns,
        });
    }
    samples
}

fn percentile(sorted: &[u64], percentile: usize) -> u64 {
    let index = sorted.len().saturating_sub(1) * percentile / 100;
    sorted[index]
}

fn report(case: &str, samples: &[Sample]) {
    let mut allocs: Vec<u64> = samples.iter().map(|sample| sample.allocs).collect();
    let mut ns: Vec<u64> = samples.iter().map(|sample| sample.ns).collect();
    allocs.sort_unstable();
    ns.sort_unstable();
    let ns_median = percentile(&ns, 50);
    let allocs_median = percentile(&allocs, 50);
    println!(
        "{{\"case\":\"{case}\",\"frames\":{FRAMES},\"iterations\":{},\"ns_median\":{},\"ns_per_token\":{:.1},\"s_per_million\":{:.3},\"alloc_calls_median\":{},\"allocs_per_frame\":{:.3}}}",
        samples.len(),
        ns_median,
        ns_median as f64 / FRAMES as f64,
        ns_median as f64 / FRAMES as f64 * 1_000_000.0 / 1e9,
        allocs_median,
        allocs_median as f64 / FRAMES as f64,
    );
}

fn main() {
    let iterations = std::env::var("SSE_READ_BENCH_ITERATIONS").map_or(ITERATIONS, |raw| {
        raw.parse::<usize>().expect("positive integer iterations")
    });
    assert!(iterations > 0);

    // One runtime for the whole bench: building it per pass would charge its
    // setup to every frame and blur the per-token number.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let local = tokio::task::LocalSet::new();

    for (case, delimiter, coalesced, multiline) in [
        ("lf_per_frame", "\n\n", false, false),
        ("crlf_per_frame", "\r\n\r\n", false, false),
        ("lf_coalesced", "\n\n", true, false),
        ("crlf_coalesced", "\r\n\r\n", true, false),
        ("crlf_multiline_per_frame", "\r\n\r\n", false, true),
        ("crlf_multiline_coalesced", "\r\n\r\n", true, true),
    ] {
        let chunks = chunks(delimiter, coalesced, multiline);
        for _ in 0..WARMUP {
            assert_eq!(
                run_once(&runtime, &local, &chunks),
                FRAMES,
                "{case} warmup frame count"
            );
        }
        let samples = measure(&runtime, &local, &chunks, iterations);
        report(case, &samples);
    }
}
