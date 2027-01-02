// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation receipt for one complete listener replay cohort: heap
//! allocations, allocated bytes, and elapsed wall time.
//!
//! Each sample is exactly one full replay: open the plane over an endpoint
//! profile, replay `CALLS` captured model calls through the measured dispatch
//! path, then finalize the cohort. Nothing is measured per stage, so a saving
//! that only moves work between the per-call body and the finalize cannot
//! register here.
//!
//! The profile points at an unreachable address on purpose: a replayed call
//! carries its own captured response bytes, so no socket is ever opened. What
//! is measured is the host-side replay work, which is the whole cost of the
//! transparent-listener surface.
//!
//! Allocation counts are deterministic; elapsed time is not. A timing claim
//! needs repeated interleaved runs of the two variants on the same host, so
//! the reported `median_ns` is the median of `ITERATIONS` whole cohorts and
//! each variant is invoked repeatedly in alternation by the caller.
//!
//! Output is one JSON line on stderr, so the receipt survives a harness that
//! captures stdout.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-engine --bench phase_model_call_replay_alloc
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
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_engine::phase::agent::model_call_replay::{
    ModelCallReplay, ReplayTokenAccounting, ReplayedModelCall,
};
use aiperf_results::metrics::observer::NativeMetricsCollection;
use uuid::Uuid;

/// Replayed model calls per measured cohort.
const CALLS: usize = 2_000;
/// Measured cohorts.
const ITERATIONS: usize = 5;
/// Discarded cohorts before measuring (first-touch allocation of shared state).
const WARMUP: usize = 1;

// ---------------------------------------------------------------------------
// Allocation accounting (process-wide; each replay spawns a local task).
// ---------------------------------------------------------------------------

struct CountingAllocator;

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);

fn note_allocation(size: usize) {
    if ARMED.load(Ordering::Relaxed) {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(size as u64, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_allocation(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn reset_counters() {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
}

fn counters() -> (u64, u64) {
    (
        ALLOCATIONS.load(Ordering::Relaxed),
        ALLOCATED_BYTES.load(Ordering::Relaxed),
    )
}

// ---------------------------------------------------------------------------
// A captured call: a chat request head and its recorded response.
// ---------------------------------------------------------------------------

const REQUEST: &[u8] =
    br#"{"model":"fixture","messages":[{"role":"user","content":"input"}],"max_tokens":20}"#;

fn profile() -> PreparedEndpointProfile {
    PreparedEndpointProfile {
        profile: aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: aiperf_core::registry::EndpointId::new("chat")
                .expect("chat is a builtin id"),
            config: aiperf_core::endpoints::RawEndpointConfig {
                urls: vec!["http://127.0.0.1:1".into()],
                streaming: false,
                ..Default::default()
            },
            connection_reuse:
                aiperf_core::model::exchange::measure::ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        },
        model: "fixture".into(),
    }
}

fn record() -> RequestRecord {
    let body = serde_json::json!({
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    })
    .to_string();
    RequestRecord {
        end_ns: Some(30),
        recv_start_ns: Some(20),
        status: Some(200),
        responses: vec![aiperf_core::model::exchange::measure::Response::Text(
            aiperf_core::model::exchange::measure::TextResponse {
                perf_ns: 20,
                body: bytes::Bytes::from(body.clone()),
                text: body,
                content_type: Some("application/json".into()),
            },
        )],
        ..RequestRecord::started(10)
    }
}

// ---------------------------------------------------------------------------
// One whole replay cohort.
// ---------------------------------------------------------------------------

fn run_cohort(calls: usize, measured: bool) -> (NativeMetricsCollection, u64) {
    let clock = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    let captured: Rc<RefCell<Option<(NativeMetricsCollection, u64)>>> = Rc::new(RefCell::new(None));
    let slot = captured.clone();
    let body_clock = clock.clone();
    let _ = clock.drive(Box::pin(async move {
        // Armed inside the body so the driver's own setup is outside the
        // receipt: only the replay cohort is counted and timed.
        if measured {
            reset_counters();
            ARMED.store(true, Ordering::Relaxed);
        }
        let started = std::time::Instant::now();
        let replay = ModelCallReplay::open(
            &profile(),
            body_clock,
            0,
            ReplayTokenAccounting::ServerReported,
        )
        .expect("the replay plane opens");
        for _ in 0..calls {
            replay
                .replay(ReplayedModelCall {
                    uuid: Uuid::new_v4(),
                    correlation_id: None,
                    request_body: REQUEST,
                    request_path: "/v1/chat/completions",
                    record: record(),
                })
                .await
                .expect("the captured call replays");
        }
        let finished = replay.finish().await.expect("the cohort finalizes");
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if measured {
            ARMED.store(false, Ordering::Relaxed);
        }
        *slot.borrow_mut() = Some((finished, elapsed_ns));
    }));
    captured.borrow_mut().take().expect("the replay cohort ran")
}

fn measure() -> (u64, u64, u64) {
    for _ in 0..WARMUP {
        let (collection, _) = run_cohort(CALLS, false);
        assert_eq!(collection.records.len(), CALLS, "every call replays");
    }
    let mut allocations = Vec::with_capacity(ITERATIONS);
    let mut bytes = Vec::with_capacity(ITERATIONS);
    let mut elapsed = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let (collection, elapsed_ns) = run_cohort(CALLS, true);
        assert_eq!(collection.records.len(), CALLS, "every call replays");
        let (allocs, allocated) = counters();
        allocations.push(allocs);
        bytes.push(allocated);
        elapsed.push(elapsed_ns);
    }
    (
        median(&mut allocations),
        median(&mut bytes),
        median(&mut elapsed),
    )
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    let (allocs, bytes, elapsed_ns) = measure();
    eprintln!(
        "{{\"scenario\":\"listener_replay\",\"calls\":{CALLS},\"iterations\":{ITERATIONS},\
         \"allocations\":{allocs},\"bytes\":{bytes},\"median_ns\":{elapsed_ns},\
         \"allocations_per_call\":{:.3},\"bytes_per_call\":{:.1},\"ns_per_call\":{:.1}}}",
        allocs as f64 / CALLS as f64,
        bytes as f64 / CALLS as f64,
        elapsed_ns as f64 / CALLS as f64,
    );
}
