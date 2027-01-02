// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared counting global allocator for allocation-receipt benchmarks.
//!
//! A benchmark installs [`CountingAllocator`] as its `#[global_allocator]` and
//! brackets one measured region with an allocation probe. The allocator reports
//! every successful `alloc`/`alloc_zeroed`/`realloc` to the recorder it is
//! parameterized by; the recorder decides which allocations an interval sees.
//!
//! The probes themselves live in [`crate::host_probe::allocation_probe`], which
//! owns both scopes:
//!
//! - [`ThreadLocal`] delegates to the thread-local probe. Use it when the
//!   measured region is pinned to one thread (a one-worker rayon pool or a
//!   current-thread runtime). It shares the interval, nesting rules, and
//!   `AllocationSample` type with the unit-test probes.
//! - [`ProcessGlobal`] delegates to the process-global probe. Use it when the
//!   measured region fans out to a rayon pool: a thread-local interval would
//!   count only the calling thread and silently miss nearly every worker
//!   allocation.
//!
//! Both scopes report the same `AllocationSample` shape, so counts are
//! comparable across crates that choose the same scope. They are not
//! interchangeable: a thread-local receipt and a process-global receipt of the
//! same work answer different questions.
//!
//! # Counting is opt-in; elapsed measurement is probe-free
//!
//! The allocator stays installed for the whole benchmark executable, but it
//! does no counting work until a probe is started: the probe modules gate the
//! allocator's hot path on the number of open intervals, which is zero by
//! default. That is what makes elapsed measurement safe — a region measured
//! with no probe active (or with `AllocationProbe::disabled()`) pays no counter
//! updates at all.
//!
//! Do not measure elapsed time inside an active interval. The process-global
//! probe updates two shared counters per allocation, and those
//! read-modify-write operations serialize across every worker in a rayon pool,
//! so a parallel load measured inside the interval reports contention rather
//! than work. Take elapsed and allocations in separate passes:
//!
//! ```ignore
//! // Elapsed: no probe active.
//! let started = Instant::now();
//! let dataset = load();
//! let elapsed = started.elapsed();
//!
//! // Allocation receipt: the same work, counted.
//! let probe = process_global::AllocationProbe::start();
//! let dataset = load();
//! let sample = probe.finish();
//! ```
//!
//! `AIPERF_BENCH_DISABLE_ALLOC_PROBE=1` (also `true`, `yes`, `on`) turns every
//! probe into a no-op for the life of the process, so a counting pass can be
//! suppressed without rebuilding the benchmark.

use std::alloc::{GlobalAlloc, Layout, System};
use std::marker::PhantomData;

/// A source of allocation accounting for [`CountingAllocator`].
///
/// Implementers are zero-sized markers. The allocator calls [`record`] once per
/// successful allocation, from inside the allocator, so an implementation must
/// not allocate or unwind.
///
/// The trait is sealed to the recorders defined in this module. A
/// `GlobalAlloc` implementation must not unwind into the allocator, so a
/// downstream implementation could violate the allocator's safety contract by
/// panicking; sealing keeps that obligation with the audited recorders instead
/// of every implementer.
///
/// [`record`]: AllocationRecorder::record
#[allow(private_bounds)] // The private supertrait is the seal.
pub trait AllocationRecorder: sealed::Sealed {
    /// Record one allocation of `bytes` if an interval is active.
    fn record(bytes: usize);

    /// Record one deallocation of `bytes` if an interval is active.
    ///
    /// Defaults to a no-op for a scope with no peak consumer. The process-global
    /// scope implements it, because
    /// `crate::host_probe::allocation_probe::process_global::outstanding_peak_bytes`
    /// can only report memory usage rather than a cumulative sum if frees are
    /// subtracted from the outstanding total.
    fn record_deallocation(_bytes: usize) {}

    /// Record one `realloc` from `old_size` to `new_size` if an interval is
    /// active.
    ///
    /// Cumulative count and bytes record one event requesting the whole
    /// `new_size` (unchanged meaning); a scope that also tracks a peak moves
    /// its outstanding total by the delta only. A caller must use this instead
    /// of [`record`](Self::record) for a reallocation, not in addition to it.
    fn record_reallocation(_old_size: usize, _new_size: usize) {}
}

/// Seals [`AllocationRecorder`] to the recorders audited for the allocator's
/// no-unwind and no-reentrancy requirements.
mod sealed {
    /// Private supertrait: only this module can name it, so only the recorders
    /// below can implement [`super::AllocationRecorder`].
    pub trait Sealed {}

    impl Sealed for super::ThreadLocal {}
    impl Sealed for super::ProcessGlobal {}
    impl Sealed for super::ThreadAndProcess {}
}

/// Counts allocations made on the measuring thread.
pub struct ThreadLocal;

impl AllocationRecorder for ThreadLocal {
    fn record(bytes: usize) {
        crate::host_probe::allocation_probe::record_allocation(bytes);
    }

    fn record_reallocation(_old_size: usize, new_size: usize) {
        // The thread-local scope keeps no outstanding total, so a reallocation
        // is simply another allocation event for its cumulative counters.
        crate::host_probe::allocation_probe::record_allocation(new_size);
    }
}

/// Counts allocations made by every thread in the process.
///
/// Use this for a measured region that runs on a rayon pool.
pub struct ProcessGlobal;

impl AllocationRecorder for ProcessGlobal {
    fn record(bytes: usize) {
        crate::host_probe::allocation_probe::process_global::record_allocation(bytes);
    }

    fn record_deallocation(bytes: usize) {
        crate::host_probe::allocation_probe::process_global::record_deallocation(bytes);
    }

    fn record_reallocation(old_size: usize, new_size: usize) {
        crate::host_probe::allocation_probe::process_global::record_reallocation(
            old_size, new_size,
        );
    }
}

/// Counts allocations in both scopes.
///
/// A binary declares one `#[global_allocator]`, so a bench that takes a
/// thread-local receipt and a process-global receipt installs this recorder to
/// feed both. The scopes stay independent: each interval still counts only the
/// allocations its own scope would have seen.
pub struct ThreadAndProcess;

impl AllocationRecorder for ThreadAndProcess {
    fn record(bytes: usize) {
        crate::host_probe::allocation_probe::record_allocation(bytes);
        crate::host_probe::allocation_probe::process_global::record_allocation(bytes);
    }

    fn record_deallocation(bytes: usize) {
        // The thread-local scope keeps no peak counter, so there is nothing to
        // subtract there; only the process-global scope can report a peak.
        crate::host_probe::allocation_probe::process_global::record_deallocation(bytes);
    }

    fn record_reallocation(old_size: usize, new_size: usize) {
        crate::host_probe::allocation_probe::record_allocation(new_size);
        crate::host_probe::allocation_probe::process_global::record_reallocation(
            old_size, new_size,
        );
    }
}

/// A system allocator that reports each successful allocation to `R`.
///
/// Install it once per benchmark binary:
///
/// ```ignore
/// #[global_allocator]
/// static TEST_ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();
/// ```
pub struct CountingAllocator<R> {
    // `fn() -> R` keeps the allocator `Send + Sync` for any recorder, which a
    // `#[global_allocator]` static requires.
    _recorder: PhantomData<fn() -> R>,
}

impl<R> CountingAllocator<R> {
    /// Create the allocator. Intended for a `#[global_allocator]` static.
    pub const fn new() -> Self {
        Self {
            _recorder: PhantomData,
        }
    }
}

impl<R> Default for CountingAllocator<R> {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: every method delegates to `System`, which upholds the `GlobalAlloc`
// contract for each of them. This impl adds no pointer arithmetic, no ownership
// transfer, and no lifetime change: the `Layout` (and the `new_size` on
// `realloc`) is passed through unchanged, and the pointer returned by `System`
// is returned to the caller untouched. The only added work is `R::record`,
// `R::record_deallocation` and `R::record_reallocation`.
// `AllocationRecorder` is sealed to the recorders in this module, and each of
// them only updates thread-local counters or relaxed atomics, so the call
// cannot allocate, unwind, or re-enter the allocator. `GlobalAlloc`'s no-unwind
// requirement is therefore established by construction rather than promised by
// an arbitrary implementer.
unsafe impl<R: AllocationRecorder> GlobalAlloc for CountingAllocator<R> {
    // SAFETY: `layout` is forwarded unchanged to `System.alloc`, which is
    // responsible for its validity; the returned pointer is returned as-is.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            R::record(layout.size());
        }
        pointer
    }

    // SAFETY: `layout` is forwarded unchanged to `System.alloc_zeroed`, which
    // owns the zeroing guarantee and the layout validity check; the returned
    // pointer is returned as-is.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            R::record(layout.size());
        }
        pointer
    }

    // SAFETY: `pointer` and `layout` are forwarded unchanged to
    // `System.dealloc`, which is the allocator that produced `pointer`; this
    // impl never dereferences or reinterprets either.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        R::record_deallocation(layout.size());
        unsafe { System.dealloc(pointer, layout) }
    }

    // SAFETY: `pointer`, `layout`, and `new_size` are forwarded unchanged to
    // `System.realloc`, which is the allocator that produced `pointer` and
    // owns the validity requirements for all three; the replacement pointer is
    // returned as-is.
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let replacement = unsafe { System.realloc(pointer, layout, new_size) };
        if !replacement.is_null() {
            R::record_reallocation(layout.size(), new_size);
        }
        replacement
    }
}

/// Allocator counting on the measuring thread only.
pub type ThreadLocalCountingAllocator = CountingAllocator<ThreadLocal>;

/// Allocator counting on every thread in the process.
pub type ProcessGlobalCountingAllocator = CountingAllocator<ProcessGlobal>;
