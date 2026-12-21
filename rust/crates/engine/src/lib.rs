// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live workload execution, in one process or across many.

// The crate's one lib-test allocator: mimalloc behind the
// `aiperf_core::host_probe::allocation_probe` counter. A library has at most
// one `#[global_allocator]`, so every module's allocation-receipt tests (the
// request and kernel halves alike) count through this one.
#[cfg(all(test, not(windows)))]
use std::alloc::{GlobalAlloc, Layout};

#[cfg(all(test, not(windows)))]
use aiperf_core::host_probe::test_util::{AllocationRecorder, ThreadAndProcess};

#[cfg(all(test, not(windows)))]
struct CountingMiMalloc;

#[cfg(all(test, not(windows)))]
unsafe impl GlobalAlloc for CountingMiMalloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { mimalloc::MiMalloc.alloc(layout) };
        if !pointer.is_null() {
            <ThreadAndProcess as AllocationRecorder>::record(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) };
        if !pointer.is_null() {
            <ThreadAndProcess as AllocationRecorder>::record(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // Feed the process-global outstanding total too, so a probe can report
        // live memory (and its peak) instead of only cumulative churn. mimalloc
        // retains freed pages in its arenas, so a resident-set bound cannot
        // measure a stream's live set in this binary.
        <ThreadAndProcess as AllocationRecorder>::record_deallocation(layout.size());
        unsafe { mimalloc::MiMalloc.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { mimalloc::MiMalloc.realloc(pointer, layout, new_size) };
        if !replacement.is_null() {
            <ThreadAndProcess as AllocationRecorder>::record_reallocation(layout.size(), new_size);
        }
        replacement
    }
}

#[cfg(all(test, not(windows)))]
#[global_allocator]
static TEST_ALLOCATOR: CountingMiMalloc = CountingMiMalloc;

pub mod capture;
pub mod content_server;
pub mod distributed;
pub mod endpoint_control;
pub mod graph;
#[cfg(feature = "grpc")]
pub mod grpc_wire;
pub mod kernel;
pub mod phase;
pub mod readiness;
pub mod request;
pub mod runtime;
pub mod transport;
pub mod transports;
