// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request cost of the HTTP sink's `selected_url` memo.
//!
//! `TransportSink::turn_inference_dimensions` is the per-request call that
//! resolves the selected endpoint URL for report dimensions. It is pure, so it
//! memoizes; the question this bench answers is whether that memo *hits* when
//! the run has more than one endpoint.
//!
//! The measured case is a round-robin selector over [`ENDPOINTS`] endpoints:
//! `url_index` advances on every request, which is exactly the case a memo
//! keyed on the selected index misses on. Two calibration legs bracket it:
//!
//! - `hit`: one endpoint, one path — every call after the first is a hit.
//! - `miss`: one endpoint, two alternating paths — every call re-renders.
//!
//! The reported hit rate is derived from measured allocations per call:
//!
//! ```text
//! hit_rate = (miss_allocs - round_robin_allocs) / (miss_allocs - hit_allocs)
//! ```
//!
//! Both calibration legs include the same constant `model` clone that
//! `turn_inference_dimensions` performs, so it cancels out.
//!
//! The bench also asserts the resolved URL sequence is the configured
//! round-robin order, so a change that altered which endpoint a request goes to
//! cannot pass as a saving.
//!
//! Run with:
//!
//! ```text
//! cargo test --release -p aiperf-engine --bench transports_url_memo_bench \
//!     -- --include-ignored --nocapture --test-threads=1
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

use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::turn::{SampledSession, TurnToSend};
use aiperf_core::model::exchange::credit::{
    CreditPhase, PreparedEndpointReference, TurnAccounting, TurnDataPolicy, TurnEndpoint,
};
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::query::QueryParams;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::registry::EndpointId;
use aiperf_engine::transports::http::sink::TransportSink;
use aiperf_workloads::multiturn::AuthoredTurnBackend;
use uuid::Uuid;

/// Configured endpoints. More than one is the case that exercises the memo key.
const ENDPOINTS: usize = 4;
/// Measured calls per leg.
const REQUESTS: usize = 1_000_000;
/// Discarded calls before each measured pass.
const WARMUP: usize = 1_024;
const CHAT_PATH: &str = "/v1/chat/completions";
const ALTERNATE_PATH: &str = "/v1/completions";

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
static ALLOCATOR: CountingAlloc = CountingAlloc;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn endpoint_url(index: usize) -> String {
    format!("http://endpoint-{index}:8000")
}

fn sink() -> TransportSink {
    let clock = RealClock::new();
    let urls: Vec<String> = (0..ENDPOINTS).map(endpoint_url).collect();
    TransportSink::new_multi(clock, 0, &urls, "fixture-model", false)
        .expect("a non-empty endpoint list builds a sink")
}

fn bench_turn() -> TurnToSend {
    TurnToSend {
        credit_phase: CreditPhase::Profiling,
        uuid: Uuid::from_u128(1),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        cache_bust: None,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: HeaderList::new(),
        request_parameters: QueryParams::new(),
        endpoint_path: Some(CHAT_PATH.to_string()),
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
        }),
        streaming: true,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture: ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        current_turn_boundary: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        is_spawn: false,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
    }
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// One measured leg: elapsed nanoseconds and allocations per call.
#[derive(Clone, Copy)]
struct Leg {
    ns_per_call: f64,
    allocs_per_call: f64,
    bytes_per_call: f64,
}

/// Run `requests` calls, mutating the turn per iteration with `schedule`.
///
/// Elapsed and allocation passes are separate: the counting allocator updates
/// thread-local counters per allocation, which would otherwise be timed.
fn measure<F>(sink: &TransportSink, turn: &mut TurnToSend, mut schedule: F) -> Leg
where
    F: FnMut(usize, &mut TurnToSend),
{
    for index in 0..WARMUP {
        schedule(index, turn);
        black_box(sink.turn_inference_dimensions(turn));
    }

    let started = Instant::now();
    for index in 0..REQUESTS {
        schedule(index, turn);
        black_box(sink.turn_inference_dimensions(turn));
    }
    let elapsed = started.elapsed();

    ALLOCS.with(|count| count.set(0));
    BYTES.with(|bytes| bytes.set(0));
    TRACK.with(|track| track.set(true));
    for index in 0..REQUESTS {
        schedule(index, turn);
        black_box(sink.turn_inference_dimensions(turn));
    }
    TRACK.with(|track| track.set(false));
    let allocs = ALLOCS.with(Cell::get);
    let bytes = BYTES.with(Cell::get);

    let requests = REQUESTS as f64;
    Leg {
        ns_per_call: elapsed.as_nanos() as f64 / requests,
        allocs_per_call: allocs as f64 / requests,
        bytes_per_call: bytes as f64 / requests,
    }
}

fn print_leg(name: &str, leg: Leg) {
    println!(
        "{name:<12} {:>9.2} ns/call  {:>6.2} allocs/call  {:>7.1} bytes/call",
        leg.ns_per_call, leg.allocs_per_call, leg.bytes_per_call
    );
}

#[test]
#[ignore = "allocation receipt benchmark; run explicitly with --include-ignored"]
fn url_memo_multi_endpoint_receipt() {
    let sink = sink();

    // Round-robin over every endpoint with a fixed chat path: the production
    // shape when `--endpoint`/`--base-url` names more than one server.
    let mut round_robin_turn = bench_turn();
    let round_robin = measure(&sink, &mut round_robin_turn, |index, turn| {
        turn.url_index = Some((index % ENDPOINTS) as u32);
    });

    // One endpoint, one path: every call after the first is a memo hit.
    let mut hit_turn = bench_turn();
    let hit = measure(&sink, &mut hit_turn, |_, turn| {
        turn.url_index = Some(0);
    });

    // One endpoint, two alternating paths: every call re-renders. The path is
    // rewritten in place (`clear` + `push_str` reuse the existing capacity) so
    // the schedule itself does not allocate and pollute the receipt.
    let mut miss_turn = bench_turn();
    let miss = measure(&sink, &mut miss_turn, |index, turn| {
        turn.url_index = Some(0);
        let path = if index % 2 == 0 {
            CHAT_PATH
        } else {
            ALTERNATE_PATH
        };
        let slot = turn.endpoint_path.as_mut().expect("fixture path is set");
        slot.clear();
        slot.push_str(path);
    });

    let hit_rate = if miss.allocs_per_call > hit.allocs_per_call {
        ((miss.allocs_per_call - round_robin.allocs_per_call)
            / (miss.allocs_per_call - hit.allocs_per_call))
            .clamp(0.0, 1.0)
    } else {
        f64::NAN
    };

    println!("endpoints: {ENDPOINTS}  requests: {REQUESTS}");
    print_leg("round-robin", round_robin);
    print_leg("hit", hit);
    print_leg("miss", miss);
    println!("memo hit rate (derived from allocations): {:.4}", hit_rate);

    // Byte-identity and round-robin order: two full passes over the configured
    // endpoints must resolve to exactly the configured order, unchanged.
    let expected: Vec<String> = (0..ENDPOINTS)
        .map(|index| format!("{}{CHAT_PATH}", endpoint_url(index)))
        .collect();
    let mut observed = Vec::with_capacity(ENDPOINTS * 2);
    for index in 0..ENDPOINTS * 2 {
        round_robin_turn.url_index = Some((index % ENDPOINTS) as u32);
        observed.push(
            sink.turn_inference_dimensions(&round_robin_turn)
                .endpoint_url
                .expect("every configured index resolves a URL"),
        );
    }
    assert_eq!(&observed[..ENDPOINTS], &expected[..], "first pass order");
    assert_eq!(&observed[ENDPOINTS..], &expected[..], "second pass order");
    println!("resolved sequence: {observed:?}");
}
