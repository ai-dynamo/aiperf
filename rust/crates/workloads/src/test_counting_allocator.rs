// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one counting global allocator of each `aiperf-workloads` test binary.
//!
//! A binary may define exactly one `#[global_allocator]`. The lib unit-test
//! binary (`src/lib.rs`), the shared integration binary
//! (`tests/integration.rs`) and the routing allocation probe
//! (`tests/routing/allocation_probe.rs`) each attach this module once, so
//! every allocation-receipt test reads the same thread-local
//! `allocation_probe` counter. Allocations are served by mimalloc, the
//! allocator the shipped binary links; on Windows, where AIPerf does not link
//! mimalloc, by the system allocator. Counting is opt-in: with no
//! `AllocationProbe` interval open the recorder does one relaxed load per
//! allocation, so tests that take no receipt are unaffected.

use std::alloc::{GlobalAlloc, Layout};

#[cfg(not(windows))]
use mimalloc::MiMalloc as Backend;
#[cfg(windows)]
use std::alloc::System as Backend;

use aiperf_core::host_probe::allocation_probe;

/// Forwards to the backend allocator and records each successful allocation.
struct CountingTestAllocator;

// SAFETY: every method forwards to the backend unchanged and only records the
// size of a successful allocation; `record_allocation` neither allocates nor
// unwinds, as the allocator contract requires.
unsafe impl GlobalAlloc for CountingTestAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { Backend.alloc(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { Backend.alloc_zeroed(layout) };
        if !pointer.is_null() {
            allocation_probe::record_allocation(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { Backend.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { Backend.realloc(pointer, layout, new_size) };
        if !replacement.is_null() {
            allocation_probe::record_allocation(new_size);
        }
        replacement
    }
}

#[global_allocator]
static TEST_ALLOCATOR: CountingTestAllocator = CountingTestAllocator;
