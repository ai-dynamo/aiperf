// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Self-contained process-global counting allocator for the CLI-boundary
//! dataset-load receipt.
//!
//! Installed as this benchmark executable's `#[global_allocator]`, it reports
//! every successful allocation made by any thread in the process. Counters are
//! monotonic from process start, so the benchmark takes a reading before and
//! after each phase and reports the delta; that lets several phases be measured
//! inside one interval without resetting a shared global.
//!
//! This module deliberately does not depend on a repository probe helper. The
//! benchmark must compile and run unchanged against both the branch under test
//! and the `origin/main` baseline, so the instrument is owned by the benchmark
//! rather than by either source tree.
//!
//! This file is attached by more than one bench target, and each target uses a
//! different subset of the helpers — `compose_breakdown` reads cumulative
//! counters without resetting them, so it never calls `start` or `delta`. The
//! module is compiled separately into every target, so an unused helper is dead
//! code in the targets that skip it and fails the warnings-denied build there.
#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATION_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// System allocator that records each successful allocation while counting is
/// active.
pub struct CountingAllocator;

// SAFETY: every method delegates to `System`, which upholds the `GlobalAlloc`
// contract for each of them. This impl adds no pointer arithmetic, no ownership
// transfer, and no lifetime change: the `Layout` (and `new_size` on `realloc`)
// is passed through unchanged and the returned pointer is returned untouched.
// The only added work is two relaxed atomic updates, which cannot allocate,
// unwind, or re-enter the allocator.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, new_size) };
        if !replacement.is_null() {
            record(new_size);
        }
        replacement
    }
}

fn record(bytes: usize) {
    if ACTIVE.load(Ordering::Relaxed) {
        ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// One cumulative allocation reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationReading {
    /// Successful allocations since counting began.
    pub allocation_count: u64,
    /// Bytes requested by those allocations.
    pub allocated_bytes: u64,
}

/// Start counting allocations on every thread for the rest of the process.
pub fn start() {
    ALLOCATION_COUNT.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::Relaxed);
}

/// Read the cumulative counters.
#[must_use]
pub fn read() -> AllocationReading {
    AllocationReading {
        allocation_count: ALLOCATION_COUNT.load(Ordering::Relaxed),
        allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
    }
}

/// The allocation delta between two cumulative readings.
#[must_use]
pub fn delta(before: AllocationReading, after: AllocationReading) -> AllocationReading {
    AllocationReading {
        allocation_count: after.allocation_count - before.allocation_count,
        allocated_bytes: after.allocated_bytes - before.allocated_bytes,
    }
}
