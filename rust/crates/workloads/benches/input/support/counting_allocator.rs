// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Self-contained process-global counting allocator for the end-to-end
//! dataset-load receipt.
//!
//! The allocator is installed as this benchmark executable's
//! `#[global_allocator]` and reports every successful allocation made by any
//! thread in the process. A process-global scope (rather than the thread-local
//! probe used by unit tests) is required because trace composition fans prompt
//! generation out over the rayon pool: a thread-local interval would count only
//! the calling thread and silently miss every worker allocation.
//!
//! This module deliberately does not depend on a repository probe helper. The
//! instrument is owned by the benchmark rather than by either source tree.
//!
//! # Counting is opt-in; elapsed measurement is probe-free
//!
//! The allocator stays installed for the whole executable, but it does no
//! counting work until [`AllocationProbe::start`] opens an interval: the
//! allocator's `record` helper returns on one relaxed load while no interval is
//! active. Do not measure elapsed time inside an active interval — the two
//! shared counter updates per allocation serialize across every rayon worker, so
//! a parallel load measured inside the interval reports contention rather than
//! work. Measure elapsed with no probe active (or with
//! [`AllocationProbe::disabled`]), then take the allocation receipt in a
//! separate probe-enabled pass.
//!
//! `AIPERF_BENCH_DISABLE_ALLOC_PROBE=1` (also `true`, `yes`, `on`) turns every
//! probe into a no-op for the life of the process.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATION_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether `AIPERF_BENCH_DISABLE_ALLOC_PROBE` asks every probe to be a no-op.
fn disabled_by_environment() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(
        || match std::env::var_os("AIPERF_BENCH_DISABLE_ALLOC_PROBE") {
            Some(value) => {
                let value = value.as_encoded_bytes();
                let value = value.trim_ascii();
                value.eq_ignore_ascii_case(b"1")
                    || value.eq_ignore_ascii_case(b"true")
                    || value.eq_ignore_ascii_case(b"yes")
                    || value.eq_ignore_ascii_case(b"on")
            }
            None => false,
        },
    )
}

/// System allocator that records each successful allocation while an interval
/// is active.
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

/// One completed allocation interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationSample {
    /// Successful allocations observed in the interval.
    pub allocation_count: u64,
    /// Bytes requested by those allocations.
    pub allocated_bytes: u64,
}

/// Begin a process-global allocation interval.
pub struct AllocationProbe {
    is_active: bool,
}

impl AllocationProbe {
    /// Start counting allocations on every thread.
    ///
    /// This is the explicit opt-in for allocation counting. Do not keep an
    /// interval open while measuring elapsed time. Returns
    /// [`disabled`](Self::disabled) when `AIPERF_BENCH_DISABLE_ALLOC_PROBE` is
    /// set.
    pub fn start() -> Self {
        if disabled_by_environment() {
            return Self::disabled();
        }
        ALLOCATION_COUNT.store(0, Ordering::Relaxed);
        ALLOCATED_BYTES.store(0, Ordering::Relaxed);
        ACTIVE.store(true, Ordering::Relaxed);
        Self { is_active: true }
    }

    /// A probe that counts nothing.
    ///
    /// Use this for a region whose measurement is elapsed time: the allocator
    /// stays installed, but no counter is touched, so the probe cannot distort
    /// wall-clock. [`finish`](Self::finish) returns a zero sample.
    pub fn disabled() -> Self {
        Self { is_active: false }
    }

    /// Close the interval and return its totals.
    pub fn finish(mut self) -> AllocationSample {
        if !self.is_active {
            return AllocationSample {
                allocation_count: 0,
                allocated_bytes: 0,
            };
        }
        self.is_active = false;
        ACTIVE.store(false, Ordering::Relaxed);
        AllocationSample {
            allocation_count: ALLOCATION_COUNT.load(Ordering::Relaxed),
            allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
        }
    }
}

impl Drop for AllocationProbe {
    fn drop(&mut self) {
        if self.is_active {
            ACTIVE.store(false, Ordering::Relaxed);
        }
    }
}
