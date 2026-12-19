// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation receipt for a complete adaptive assessment run.
//!
//! Measures one full run of tumbling windows — sample every returned request,
//! then assess each window — and reports the median of repeated interleaved
//! iterations. Both instruments are reported together: elapsed wall-clock
//! nanoseconds and heap allocation count/bytes. A content checksum over every
//! published window is asserted identical across iterations, so a faster run
//! cannot be a different run. Output is one JSON line on stderr.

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
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_workloads::adaptive::controller::RampUntilFailController;
use aiperf_workloads::adaptive::live::LiveWindows;
use aiperf_workloads::adaptive::runtime::{
    AdaptiveScale, AdaptiveScaleOptions, SharedArtifactSink,
};
use aiperf_workloads::adaptive::sla::{DefaultSlaEvaluator, SlaFilter, SlaOp, SlaStat};
use aiperf_workloads::adaptive::step::SlaMarginStep;
use aiperf_workloads::adaptive::window::{RequestSample, TumblingWindowSampler};
use aiperf_workloads::adaptive::{
    AdaptiveArtifactSink, AdaptiveError, AdaptiveEvent, AdaptiveSummary, ControlActuator,
    ControlSnapshot, CorrelationContext, RampUntilFailOptions, SharedWindowSampler,
};

/// Counts allocation calls and requested bytes while armed.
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

const WINDOWS: usize = 40;
const REQUESTS_PER_WINDOW: usize = 2_000;
const ITERATIONS: usize = 7;

/// One measured iteration of a whole adaptive assessment run.
#[derive(Clone, Copy)]
struct Sample {
    elapsed_ns: u128,
    allocations: u64,
    bytes: u64,
    checksum: u64,
}

/// Scalar actuator: the control value is the only state, so the receipt measures
/// the assessment path rather than an admission primitive.
struct ScalarActuator(Cell<f64>);

impl ControlActuator for ScalarActuator {
    fn variable(&self) -> &'static str {
        "concurrency"
    }
    fn minimum(&self) -> f64 {
        1.0
    }
    fn maximum(&self) -> f64 {
        1.0e9
    }
    fn current(&self) -> f64 {
        self.0.get()
    }
    fn set(&self, value: f64) -> Result<f64, AdaptiveError> {
        let value = value.clamp(self.minimum(), self.maximum());
        self.0.set(value);
        Ok(value)
    }
    fn snapshot(&self) -> ControlSnapshot {
        ControlSnapshot {
            target_value: self.current(),
            actual_value: self.current(),
            active_users: None,
            retiring_users: None,
            cancelled: None,
        }
    }
}

struct NullSink;

impl AdaptiveArtifactSink for NullSink {
    fn emit_event(&mut self, _event: &AdaptiveEvent) -> Result<(), AdaptiveError> {
        Ok(())
    }
    fn write_summary(&mut self, _summary: &AdaptiveSummary) -> Result<(), AdaptiveError> {
        Ok(())
    }
}

fn run_once() -> Sample {
    let clock = Rc::new(SimClock::new());
    let sampler: SharedWindowSampler =
        Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
    let filters = vec![
        SlaFilter::new("request_latency", SlaStat::P95, SlaOp::Le, 100.0).unwrap(),
        SlaFilter::new("time_to_first_token", SlaStat::P95, SlaOp::Le, 50.0).unwrap(),
        SlaFilter::new("inter_token_latency", SlaStat::P95, SlaOp::Le, 20.0).unwrap(),
    ];
    let controller = RampUntilFailController::new(
        Rc::new(ScalarActuator(Cell::new(1.0))),
        Box::new(DefaultSlaEvaluator),
        Box::new(SlaMarginStep::new(1, 1).unwrap()),
        filters,
        RampUntilFailOptions {
            min_completed_requests: 1,
            sustain_duration_ns: i64::MAX,
        },
    )
    .unwrap();
    let sink: SharedArtifactSink = Rc::new(RefCell::new(Box::new(NullSink)));
    let runtime = AdaptiveScale::new(
        clock.clone(),
        sampler.clone(),
        Box::new(controller),
        sink,
        AdaptiveScaleOptions {
            assessment_period_ns: 1_000_000_000,
            sustain_duration_ns: 1_000_000_000,
            correlation: CorrelationContext {
                phase_id: "profiling".to_owned(),
                ..Default::default()
            },
        },
    )
    .unwrap();
    let checksum = Rc::new(Cell::new(0u64));
    let mixed = checksum.clone();
    runtime.set_live_windows(LiveWindows {
        sink: Rc::new(move |window| {
            let mut value = mixed.get().wrapping_mul(1_000_003);
            value = value.wrapping_add(window.completed);
            value = value.wrapping_add(window.control_value.to_bits());
            value = value.wrapping_add(window.latency_p95_ms.unwrap_or(0.0).to_bits());
            mixed.set(value);
        }),
        control_variable: "concurrency",
        sla_filters: vec![
            SlaFilter::new("request_latency", SlaStat::P95, SlaOp::Le, 100.0).unwrap(),
        ],
    });
    runtime.start().unwrap();

    ALLOCATIONS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    let started = Instant::now();
    ARMED.store(true, Ordering::Relaxed);
    for window in 0..WINDOWS {
        for request in 0..REQUESTS_PER_WINDOW {
            let started_ns = window as i64 * 1_000_000_000 + request as i64;
            sampler.borrow_mut().on_sample(
                started_ns,
                ReplayTerminalStatus::Completed,
                Some(RequestSample {
                    request_latency_ns: 20_000_000 + (request as i64 % 7),
                    ttft_ns: Some(3_000_000 + (request as i64 % 5)),
                    inter_token_latency_ns: Some(1_000_000.0 + (request as f64 % 3.0)),
                    output_sequence_length: Some(16),
                }),
            );
        }
        clock.advance_to((window as i64 + 1) * 1_000_000_000);
        runtime.assess_once().unwrap();
    }
    let elapsed_ns = started.elapsed().as_nanos();
    ARMED.store(false, Ordering::Relaxed);
    Sample {
        elapsed_ns,
        allocations: ALLOCATIONS.load(Ordering::Relaxed),
        bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
        checksum: checksum.get(),
    }
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    let samples: Vec<Sample> = (0..ITERATIONS).map(|_| run_once()).collect();
    let checksum = samples[0].checksum;
    assert!(
        samples.iter().all(|sample| sample.checksum == checksum),
        "iterations must assess the same windows"
    );
    let elapsed = median(samples.iter().map(|sample| sample.elapsed_ns).collect());
    let allocations = median(samples.iter().map(|s| s.allocations as u128).collect());
    let bytes = median(samples.iter().map(|s| s.bytes as u128).collect());
    eprintln!(
        "{{\"scenario\":\"adaptive_assessment\",\"windows\":{WINDOWS},\
         \"requests_per_window\":{REQUESTS_PER_WINDOW},\"iterations\":{ITERATIONS},\
         \"elapsed_ns_median\":{elapsed},\"allocations_median\":{allocations},\
         \"bytes_median\":{bytes},\"checksum\":\"{checksum:016x}\"}}"
    );
}
