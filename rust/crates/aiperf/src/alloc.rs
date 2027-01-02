// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Global allocator: mimalloc linked statically into this binary.
//!
//! Keep mimalloc's normal purge policy so freed preparation memory can return
//! to the OS. Explicit `MIMALLOC_*` environment settings remain authoritative.

use std::alloc::{GlobalAlloc, Layout};

// mimalloc guarantees `MI_MAX_ALIGN_SIZE` == 16-byte alignment on all platforms
// for the basic (non-aligned) allocation path (`mi_malloc` / `mi_zalloc` /
// `mi_realloc`). Use the aligned variants only for stricter requirements: they
// take a slower path.
const BASIC_ALIGN: usize = 16;

/// Direct-link mimalloc global allocator.
pub struct MiMalloc;

// SAFETY: every method calls a matching `mi_*` function from the statically
// linked mimalloc. mimalloc's contract matches the `GlobalAlloc` contract:
//
// - alloc/alloc_zeroed: returns a suitably aligned pointer, or null on
//   allocation failure.
// - dealloc: `mi_free` accepts null (no-op) and handles any `mi_malloc`
//   pointer.
// - realloc: `mi_realloc(null, n) == mi_malloc(n)`; returns null on failure
//   without freeing the original pointer. The layout size is the previous
//   allocation size, which mimalloc ignores in favour of its own tracking.
unsafe impl GlobalAlloc for MiMalloc {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= BASIC_ALIGN {
            unsafe { libmimalloc_sys::mi_malloc(layout.size()) as *mut u8 }
        } else {
            unsafe { libmimalloc_sys::mi_malloc_aligned(layout.size(), layout.align()) as *mut u8 }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.align() <= BASIC_ALIGN {
            unsafe { libmimalloc_sys::mi_zalloc(layout.size()) as *mut u8 }
        } else {
            unsafe { libmimalloc_sys::mi_zalloc_aligned(layout.size(), layout.align()) as *mut u8 }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        unsafe { libmimalloc_sys::mi_free(ptr as *mut _) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.align() <= BASIC_ALIGN {
            unsafe { libmimalloc_sys::mi_realloc(ptr as *mut _, new_size) as *mut u8 }
        } else {
            unsafe {
                libmimalloc_sys::mi_realloc_aligned(ptr as *mut _, new_size, layout.align())
                    as *mut u8
            }
        }
    }
}

/// mimalloc plus opt-in allocation counting, for a measured build.
///
/// Installed only under the `alloc-probe` build feature. Every allocation is
/// forwarded to
/// [`aiperf_core::host_probe::allocation_probe::process_global::record_allocation`],
/// which returns after one relaxed load while no probe interval is active, so
/// an ordinary run pays essentially nothing. An active interval counts; see
/// that module for why elapsed time and allocation counting must not share a
/// region.
///
/// # Why the process-global scope
///
/// `aiperf_core::host_probe::allocation_probe` owns two independent scopes: the
/// thread-local [`record_allocation`](aiperf_core::host_probe::allocation_probe::record_allocation)
/// and the [`process_global`](aiperf_core::host_probe::allocation_probe::process_global)
/// module. A count is only observable if the allocator feeds the same scope the
/// reader opened, and the product reader
/// (`aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder`) opens a
/// `process_global::AllocationProbe` and reads `process_global::snapshot` and
/// `probe.finish`: a dataset load fans out over a thread pool, so a
/// thread-local interval would miss worker allocations. This allocator
/// therefore feeds the process-global scope only, mirroring the `ProcessGlobal`
/// recorder in `aiperf_core::host_probe::test_util`. Feeding the
/// thread-local scope as well would update counters no consumer in this binary
/// reads and would add a thread-local lookup to every allocation made inside
/// the measured region; the two scopes keep separate counters, so calling both
/// cannot double count, but the second call is work for nothing.
///
/// # Safety
///
/// Each method calls the same `mi_*` function as [`MiMalloc`] and records the
/// request size only when the call returned a non-null pointer, so the
/// `GlobalAlloc` contract is unchanged.
#[cfg(feature = "alloc-probe")]
pub struct CountingAllocator;

// SAFETY: identical forwarding to `MiMalloc`, plus a counter update that
// touches no memory the allocator owns.
#[cfg(feature = "alloc-probe")]
unsafe impl GlobalAlloc for CountingAllocator {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { MiMalloc.alloc(layout) };
        if !pointer.is_null() {
            aiperf_core::host_probe::allocation_probe::process_global::record_allocation(
                layout.size(),
            );
        }
        pointer
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { MiMalloc.alloc_zeroed(layout) };
        if !pointer.is_null() {
            aiperf_core::host_probe::allocation_probe::process_global::record_allocation(
                layout.size(),
            );
        }
        pointer
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // Report the free before releasing it: the process-global interval
        // subtracts these bytes from its outstanding total so the peak it
        // reports is memory usage, not a cumulative sum that can only grow.
        // The call is one relaxed load while no interval is open.
        aiperf_core::host_probe::allocation_probe::process_global::record_deallocation(
            layout.size(),
        );
        unsafe { MiMalloc.dealloc(ptr, layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let pointer = unsafe { MiMalloc.realloc(ptr, layout, new_size) };
        if !pointer.is_null() {
            // One event: cumulative count/bytes record the whole replacement
            // size (unchanged meaning), while the outstanding total moves by
            // the delta only. Recording an allocation here as well as the
            // reallocation would add the replacement size to the outstanding
            // total twice.
            aiperf_core::host_probe::allocation_probe::process_global::record_reallocation(
                layout.size(),
                new_size,
            );
        }
        pointer
    }
}

/// Environment variable that opts this build into a whole-process receipt.
#[cfg(feature = "alloc-probe")]
const RECEIPT_DIR_ENV: &str = "AIPERF_ALLOC_RECEIPT_DIR";

/// Why the two allocation instruments cannot run in one process, when both are
/// requested.
///
/// `AIPERF_ALLOC_RECEIPT_DIR` opens one process-global interval for the whole
/// process. `AIPERF_DATASET_ALLOCATIONS` opens another around dataset
/// preparation (`aiperf_workloads::dataset::dataset_timing`). Both go through
/// `process_global::AllocationProbe::start`, which refuses to nest, so setting
/// both would panic inside dataset preparation with a message that names
/// neither variable. Refuse here instead, before any work runs, and name both.
///
/// Silently dropping one is not an option: the operator asked for two scopes
/// and would receive a receipt whose coverage they did not choose, with nothing
/// in the artifact saying so.
#[cfg(feature = "alloc-probe")]
fn conflicting_instruments(
    receipt_dir: Option<&std::ffi::OsStr>,
    dataset_allocations: Option<&std::ffi::OsStr>,
) -> Option<String> {
    let (Some(_), Some(_)) = (receipt_dir, dataset_allocations) else {
        return None;
    };
    Some(format!(
        "{receipt_env} and {dataset_env} both request a process-global allocation \
         interval, and allocation probes may not nest. Set exactly one: {receipt_env} \
         for a whole-process receipt, or {dataset_env} for per-phase dataset-load \
         accounting.",
        receipt_env = RECEIPT_DIR_ENV,
        dataset_env = aiperf_workloads::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV,
    ))
}

/// Whole-process allocation receipt for a measured `alloc-probe` build.
///
/// `AIPERF_ALLOC_RECEIPT_DIR` opts in: one process-global interval stays open
/// for the whole process lifetime, and an `atexit` hook writes the cumulative
/// allocation count and requested bytes to `<dir>/alloc-<pid>.txt`. A file,
/// not stderr, because the profile parent truncates its engine child's stderr
/// at 1 MiB, and `atexit` (not a guard's `Drop`) because the CLI exits through
/// `std::process::exit` on several paths, which skips destructors.
///
/// This is a measurement-only instrument. Keeping the interval open for the
/// whole run serializes two relaxed counter updates per allocation across every
/// worker, so a measured run is slower than the default build; use it to count
/// allocations, never to time a run.
///
/// # Panics
///
/// When `AIPERF_DATASET_ALLOCATIONS` is also set. The two instruments both open
/// the one process-global interval that may not nest, so the run is refused
/// before it starts rather than panicking later inside dataset preparation. See
/// [`conflicting_instruments`].
#[cfg(feature = "alloc-probe")]
#[expect(
    clippy::panic,
    reason = "panic-lint ratchet: conflicting instruments are a startup configuration error"
)]
pub fn install_receipt() {
    use aiperf_core::host_probe::allocation_probe::process_global;

    let receipt_dir = std::env::var_os(RECEIPT_DIR_ENV);
    if receipt_dir.is_none() {
        return;
    }
    let dataset_allocations =
        std::env::var_os(aiperf_workloads::dataset::dataset_timing::DATASET_ALLOCATIONS_ENV);
    if let Some(conflict) =
        conflicting_instruments(receipt_dir.as_deref(), dataset_allocations.as_deref())
    {
        panic!("{conflict}");
    }
    // The interval must outlive `main`; leaking the guard keeps it open and is
    // what the `atexit` hook below reads through `snapshot`.
    std::mem::forget(process_global::AllocationProbe::start());

    extern "C" fn write_receipt() {
        // Read the totals before this handler allocates anything: `var_os`,
        // `Path::join`, `format!` and `fs::write` below all allocate through the
        // counting allocator, and the receipt is meant to exclude its own cost.
        // `snapshot` only loads atomics, so it is safe to call first.
        let total = process_global::snapshot();
        let Some(dir) = std::env::var_os(RECEIPT_DIR_ENV) else {
            return;
        };
        let path = std::path::Path::new(&dir).join(format!("alloc-{}.txt", std::process::id()));
        // A suppressed interval counts nothing, so its counters are a zero that
        // is not a measurement. Say which file this is: `status=disabled` can
        // never be read as "this run allocated nothing".
        let receipt = if aiperf_core::host_probe::allocation_probe::disabled_by_environment() {
            format!(
                "pid={} status=disabled reason=AIPERF_BENCH_DISABLE_ALLOC_PROBE\n",
                std::process::id()
            )
        } else {
            format!(
                "pid={} status=measured count={} bytes={}\n",
                std::process::id(),
                total.allocation_count,
                total.allocated_bytes
            )
        };
        let _ = std::fs::write(path, receipt);
    }
    // SAFETY: `write_receipt` is a plain `extern "C"` function registered
    // exactly once per process. It is not allocation-free — `var_os`,
    // `Path::join`, `format!` and `fs::write` all allocate through the counting
    // allocator — and that is safe: `atexit` handlers run before the allocator
    // and its counters are torn down, and the totals are read from `snapshot`
    // before any of those allocations, so the receipt excludes its own cost.
    let registered = unsafe { libc::atexit(write_receipt) };
    // `atexit` returns nonzero when it cannot register (the table is full).
    // Nothing can recover at that point, but a measured run that silently
    // produced no receipt would look like a run that was never instrumented.
    if registered != 0 {
        eprintln!(
            "aiperf: {} is set but libc::atexit could not register the receipt writer \
             (returned {}); no allocation receipt will be written",
            RECEIPT_DIR_ENV, registered
        );
    }
}

#[cfg(all(test, feature = "alloc-probe"))]
mod tests {
    use super::conflicting_instruments;
    use std::ffi::OsStr;

    fn os(value: &str) -> Option<&OsStr> {
        Some(OsStr::new(value))
    }

    #[test]
    fn both_allocation_instruments_are_refused_by_name() {
        let conflict = conflicting_instruments(os("/tmp/receipts"), os("1"))
            .expect("both instruments set must be refused");
        assert!(
            conflict.contains("AIPERF_ALLOC_RECEIPT_DIR"),
            "the message must name the receipt variable: {conflict}"
        );
        assert!(
            conflict.contains("AIPERF_DATASET_ALLOCATIONS"),
            "the message must name the dataset variable: {conflict}"
        );
        assert!(
            conflict.contains("may not nest"),
            "the message must say why: {conflict}"
        );
    }

    #[test]
    fn one_allocation_instrument_is_accepted() {
        assert!(conflicting_instruments(os("/tmp/receipts"), None).is_none());
        assert!(conflicting_instruments(None, os("1")).is_none());
        assert!(conflicting_instruments(None, None).is_none());
    }
}
