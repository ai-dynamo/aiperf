// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation receipt for a complete scheduling run.
//!
//! Measures one full `register -> cap -> fire -> drain` operation end to end and
//! reports the median of repeated interleaved iterations, so a change is judged
//! on the whole run rather than on a sub-stage, and so machine drift inside a
//! single process cannot masquerade as a result. Two scenarios are measured:
//!
//! - `grouped`: replay-style timers tagged with a root group and the shared
//!   system group, followed by one watchdog cap pass over every root.
//! - `plain`: ungrouped absolute timers, the scheduled request-rate shape.
//!
//! Both instruments are reported together: elapsed wall-clock nanoseconds and
//! heap allocation count/bytes. A content checksum over every fired instant is
//! asserted identical across iterations, so a faster run cannot be a different
//! run. Output is one JSON line per scenario on stderr.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_workloads::timing::scheduler::{ClockTaskScheduler, LocalTask, LocalTaskScheduler};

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

const TURNS: usize = 8_000;
const ROOTS: usize = 600;
const ITERATIONS: usize = 5;
const SYSTEM_GROUP: &str = "system";

/// One measured iteration of a whole scheduling run.
#[derive(Clone, Copy)]
struct Sample {
    elapsed_ns: u128,
    allocations: u64,
    bytes: u64,
    checksum: u64,
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn report(scenario: &str, samples: &[Sample]) {
    let checksum = samples[0].checksum;
    assert!(
        samples.iter().all(|sample| sample.checksum == checksum),
        "{scenario}: iterations must run the same schedule"
    );
    let elapsed = median(samples.iter().map(|sample| sample.elapsed_ns).collect());
    let allocations = median(samples.iter().map(|s| s.allocations as u128).collect());
    let bytes = median(samples.iter().map(|s| s.bytes as u128).collect());
    eprintln!(
        "{{\"scenario\":\"{scenario}\",\"turns\":{TURNS},\"iterations\":{ITERATIONS},\
         \"elapsed_ns_median\":{elapsed},\"allocations_median\":{allocations},\
         \"bytes_median\":{bytes},\"checksum\":\"{checksum:016x}\"}}"
    );
}

fn main() {
    for argument in std::env::args().skip(1) {
        assert_eq!(argument, "--bench", "unknown experiment argument");
    }
    let mut grouped = Vec::with_capacity(ITERATIONS);
    let mut plain = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        // Interleave the scenarios so a slow phase of the machine cannot land
        // entirely on one of them.
        grouped.push(grouped_run());
        plain.push(plain_run());
    }
    report("grouped", &grouped);
    report("plain", &plain);
}

/// Replay shape: every turn is tagged with its conversation root and the shared
/// system group, then one watchdog pass caps every root's pending delay.
fn grouped_run() -> Sample {
    let clock = std::rc::Rc::new(SimClock::new());
    let body_clock = clock.clone();
    let roots: Vec<String> = (0..ROOTS).map(|index| format!("root-{index:04}")).collect();
    let fired = std::rc::Rc::new(Cell::new(0u64));
    let checksum = std::rc::Rc::new(Cell::new(0u64));
    let observed = fired.clone();
    let mixed = checksum.clone();
    let sample = std::rc::Rc::new(std::cell::RefCell::new(None));
    let captured = sample.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let scheduler = ClockTaskScheduler::new(body_clock);
        ALLOCATIONS.store(0, Ordering::Relaxed);
        ALLOCATED_BYTES.store(0, Ordering::Relaxed);
        let started = Instant::now();
        ARMED.store(true, Ordering::Relaxed);
        for turn in 0..TURNS {
            let groups = [roots[turn % ROOTS].clone(), SYSTEM_GROUP.to_owned()];
            let fired = observed.clone();
            let mixed = mixed.clone();
            // Waves of 64 turns one millisecond apart.
            let target_ns = (turn / 64) as i64 * 1_000_000;
            scheduler.schedule_grouped_at_ns(
                target_ns,
                &groups,
                Box::pin(async move {
                    fired.set(fired.get() + 1);
                    mixed.set(
                        mixed
                            .get()
                            .wrapping_mul(1_000_003)
                            .wrapping_add(target_ns as u64),
                    );
                }) as LocalTask,
            );
        }
        // Watchdog pass: force a real shift for every root so the cap path runs.
        for root in &roots {
            scheduler.cap_pending_delay_for_group(root, 0);
        }
        scheduler.wait_idle().await;
        let elapsed_ns = started.elapsed().as_nanos();
        ARMED.store(false, Ordering::Relaxed);
        assert_eq!(observed.get(), TURNS as u64);
        *captured.borrow_mut() = Some(Sample {
            elapsed_ns,
            allocations: ALLOCATIONS.load(Ordering::Relaxed),
            bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
            checksum: mixed.get(),
        });
    });
    assert!(!outcome.deadlocked);
    sample.borrow().expect("grouped run produced a sample")
}

/// Scheduled shape: ungrouped absolute timers, no grouping or cap pass.
fn plain_run() -> Sample {
    let clock = std::rc::Rc::new(SimClock::new());
    let body_clock = clock.clone();
    let fired = std::rc::Rc::new(Cell::new(0u64));
    let checksum = std::rc::Rc::new(Cell::new(0u64));
    let observed = fired.clone();
    let mixed = checksum.clone();
    let sample = std::rc::Rc::new(std::cell::RefCell::new(None));
    let captured = sample.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let scheduler = ClockTaskScheduler::new(body_clock);
        ALLOCATIONS.store(0, Ordering::Relaxed);
        ALLOCATED_BYTES.store(0, Ordering::Relaxed);
        let started = Instant::now();
        ARMED.store(true, Ordering::Relaxed);
        for turn in 0..TURNS {
            let fired = observed.clone();
            let mixed = mixed.clone();
            let target_ns = (turn / 64) as i64 * 1_000_000;
            scheduler.schedule_at_ns(
                target_ns,
                Box::pin(async move {
                    fired.set(fired.get() + 1);
                    mixed.set(
                        mixed
                            .get()
                            .wrapping_mul(1_000_003)
                            .wrapping_add(target_ns as u64),
                    );
                }) as LocalTask,
            );
        }
        scheduler.wait_idle().await;
        let elapsed_ns = started.elapsed().as_nanos();
        ARMED.store(false, Ordering::Relaxed);
        assert_eq!(observed.get(), TURNS as u64);
        *captured.borrow_mut() = Some(Sample {
            elapsed_ns,
            allocations: ALLOCATIONS.load(Ordering::Relaxed),
            bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
            checksum: mixed.get(),
        });
    });
    assert!(!outcome.deadlocked);
    sample.borrow().expect("plain run produced a sample")
}
