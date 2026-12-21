// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation accounting for deterministic unit-test and benchmark probes.
//!
//! Two scopes exist because a count is only meaningful against the scope it was
//! taken in:
//!
//! - [`AllocationProbe`] and [`record_allocation`] count allocations made on the
//!   calling thread. Use them when the measured region is pinned to one thread.
//! - [`process_global`] counts allocations made by every thread. Use it when the
//!   measured region fans out to a thread pool, where a thread-local interval
//!   would silently miss worker allocations.
//!
//! # Counting is opt-in, and elapsed measurement must not count
//!
//! A counting allocator stays installed for the whole benchmark executable, but
//! counting itself is opt-in: the process-wide interval count stays at zero
//! until a probe is started, and [`record_allocation`] returns on one relaxed
//! load while it is zero. That makes the installed allocator free of counting
//! work for a region that only measures elapsed time.
//!
//! The two measurements must not share a region. An active process-global
//! interval updates two shared counters per allocation, and those
//! read-modify-write operations serialize across every worker in the pool: a
//! parallel load measured inside the interval reports a wall-clock number
//! dominated by counter contention rather than by the work. Measure elapsed
//! with no probe active (or with [`AllocationProbe::disabled`]), then take the
//! allocation receipt in a separate probe-enabled pass.
//! [`AllocationProbe::start`] is the explicit opt-in for allocation counting.
//!
//! `AIPERF_BENCH_DISABLE_ALLOC_PROBE=1` (also `true`, `yes`, `on`) turns every
//! probe into a no-op for the life of the process, so a counting pass can be
//! suppressed without rebuilding the benchmark.
//!
//! # Cumulative bytes are not memory usage
//!
//! [`AllocationSample::allocated_bytes`] is cumulative: a region that allocates
//! and frees 2 GB in a loop reports 2 GB while resident usage never leaves a few
//! megabytes. [`process_global::outstanding_peak_bytes`] reports the separate
//! high-water mark of *net outstanding* bytes the interval observed, which is
//! what a reader means by memory usage. It is exact for the allocator's own
//! view and O(1) per allocation (two relaxed atomics while an interval is
//! open), but it cannot see `mmap`, thread stacks, or memory allocated before
//! the interval opened. An allocator cannot observe those; a whole-process
//! kernel watermark can, at the cost of attribution.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    static IS_MEASURING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATION_COUNT: Cell<u64> = const { Cell::new(0) };
    static ALLOCATED_BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Number of allocation intervals currently open in this process.
///
/// This is the allocator's fast path. It stays at zero unless a probe is
/// started, so the installed allocator does no counting work for an
/// elapsed-only region. The load is relaxed and the value does not change
/// during a measured region, so it does not contend across workers; the counter
/// updates made while an interval is active are what serialize.
static ACTIVE_INTERVALS: AtomicUsize = AtomicUsize::new(0);

/// Whether the binary that linked this crate installs the counting global
/// allocator.
///
/// Counting is opt-in per interval regardless; this says only whether an
/// interval can observe anything at all. A receipt must state it, because a
/// zero allocation count from a build without the allocator is "not measured",
/// not "measured zero".
pub const COUNTING_ALLOCATOR_INSTALLED: bool = cfg!(feature = "counting-allocator");

/// The build feature that installs [`COUNTING_ALLOCATOR_INSTALLED`], or `none`.
///
/// Emitted in a receipt so allocation provenance names an observed build fact
/// rather than a documented one.
pub const COUNTING_ALLOCATOR_BUILD_FEATURE: &str = if cfg!(feature = "counting-allocator") {
    "counting-allocator"
} else {
    "none"
};

/// Whether `AIPERF_BENCH_DISABLE_ALLOC_PROBE` asks every probe to be a no-op.
///
/// Read once per process: the environment is fixed for a benchmark run, and
/// re-reading it on every probe start would allocate inside another thread's
/// active interval.
///
/// Public so a receipt writer can say whether its numbers were suppressed. A
/// zero from a disabled run is "not measured", never "measured zero".
#[must_use]
pub fn disabled_by_environment() -> bool {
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

/// One completed allocation interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationSample {
    pub allocation_count: u64,
    pub allocated_bytes: u64,
}

/// Failure-safe allocation interval on the current test thread.
pub struct AllocationProbe {
    is_active: bool,
}

impl AllocationProbe {
    /// Begin an allocation interval on the current test thread.
    ///
    /// This is the explicit opt-in for allocation counting. Do not keep an
    /// interval open while measuring elapsed time: see the module documentation.
    /// Returns [`disabled`](Self::disabled) when
    /// `AIPERF_BENCH_DISABLE_ALLOC_PROBE` is set.
    pub fn start() -> Self {
        if disabled_by_environment() {
            return Self::disabled();
        }
        IS_MEASURING.with(|flag| {
            assert!(!flag.replace(true), "allocation probes may not nest");
        });
        ACTIVE_INTERVALS.fetch_add(1, Ordering::Relaxed);
        ALLOCATION_COUNT.set(0);
        ALLOCATED_BYTES.set(0);
        Self { is_active: true }
    }

    /// A probe that counts nothing.
    ///
    /// Use this for a region whose measurement is elapsed time: the counting
    /// allocator stays installed, but no counter is touched, so the probe
    /// cannot distort wall-clock. [`finish`](Self::finish) returns a zero
    /// sample.
    pub fn disabled() -> Self {
        Self { is_active: false }
    }

    /// Stop accounting and return the interval snapshot.
    pub fn finish(mut self) -> AllocationSample {
        if !self.is_active {
            return AllocationSample {
                allocation_count: 0,
                allocated_bytes: 0,
            };
        }
        self.disable();
        AllocationSample {
            allocation_count: ALLOCATION_COUNT.get(),
            allocated_bytes: ALLOCATED_BYTES.get(),
        }
    }

    fn disable(&mut self) {
        if self.is_active {
            IS_MEASURING.with(|flag| {
                assert!(flag.replace(false), "allocation probe was not active");
            });
            ACTIVE_INTERVALS.fetch_sub(1, Ordering::Relaxed);
            self.is_active = false;
        }
    }
}

impl Drop for AllocationProbe {
    fn drop(&mut self) {
        self.disable();
    }
}

/// Record one allocation of `bytes` if a probe is currently active on this thread.
pub fn record_allocation(bytes: usize) {
    if ACTIVE_INTERVALS.load(Ordering::Relaxed) == 0 {
        return;
    }
    // `try_with`: a thread whose accounting locals have already been destroyed
    // allocates unrecorded rather than panicking inside the allocator.
    let _ = IS_MEASURING.try_with(|flag| {
        if flag.get() {
            let _ = ALLOCATION_COUNT.try_with(|count| count.set(count.get().saturating_add(1)));
            let _ = ALLOCATED_BYTES.try_with(|total| {
                total.set(total.get().saturating_add(bytes as u64));
            });
        }
    });
}

/// Process-global allocation interval.
///
/// The counters are process-wide atomics, so allocations made by worker threads
/// are included. Use this for a measured region that runs on a thread pool.
pub mod process_global {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use super::AllocationSample;

    static IS_MEASURING: AtomicBool = AtomicBool::new(false);
    static ALLOCATION_COUNT: AtomicU64 = AtomicU64::new(0);
    static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);
    /// Net bytes allocated minus bytes freed since the interval opened.
    ///
    /// Saturating: freeing a block that was allocated before the interval
    /// opened subtracts from a counter that never saw its allocation, so the
    /// subtraction floors at zero instead of wrapping. The peak is therefore a
    /// lower bound that only ever under-reports, never over-reports.
    static OUTSTANDING_BYTES: AtomicU64 = AtomicU64::new(0);
    /// High-water mark of [`OUTSTANDING_BYTES`].
    static OUTSTANDING_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);

    /// Failure-safe allocation interval over the whole process.
    pub struct AllocationProbe {
        is_active: bool,
    }

    impl AllocationProbe {
        /// Begin an allocation interval.
        ///
        /// This is the explicit opt-in for allocation counting. Do not keep an
        /// interval open while measuring elapsed time: the two shared counter
        /// updates per allocation serialize across every worker. Returns
        /// [`disabled`](Self::disabled) when `AIPERF_BENCH_DISABLE_ALLOC_PROBE`
        /// is set.
        pub fn start() -> Self {
            if super::disabled_by_environment() {
                return Self::disabled();
            }
            assert!(
                !IS_MEASURING.swap(true, Ordering::SeqCst),
                "allocation probes may not nest"
            );
            super::ACTIVE_INTERVALS.fetch_add(1, Ordering::Relaxed);
            ALLOCATION_COUNT.store(0, Ordering::SeqCst);
            ALLOCATED_BYTES.store(0, Ordering::SeqCst);
            OUTSTANDING_BYTES.store(0, Ordering::SeqCst);
            OUTSTANDING_PEAK_BYTES.store(0, Ordering::SeqCst);
            Self { is_active: true }
        }

        /// A probe that counts nothing.
        ///
        /// Use this for a region whose measurement is elapsed time: the
        /// counting allocator stays installed, but no counter is touched, so
        /// the probe cannot distort wall-clock. [`finish`](Self::finish)
        /// returns a zero sample.
        pub fn disabled() -> Self {
            Self { is_active: false }
        }

        /// Stop accounting and return the interval snapshot.
        pub fn finish(mut self) -> AllocationSample {
            if !self.is_active {
                return AllocationSample {
                    allocation_count: 0,
                    allocated_bytes: 0,
                };
            }
            self.disable();
            AllocationSample {
                allocation_count: ALLOCATION_COUNT.load(Ordering::SeqCst),
                allocated_bytes: ALLOCATED_BYTES.load(Ordering::SeqCst),
            }
        }

        fn disable(&mut self) {
            if self.is_active {
                assert!(
                    IS_MEASURING.swap(false, Ordering::SeqCst),
                    "allocation probe was not active"
                );
                super::ACTIVE_INTERVALS.fetch_sub(1, Ordering::Relaxed);
                self.is_active = false;
            }
        }
    }

    /// Cumulative counters of the active interval, without ending it.
    ///
    /// A phase timeline reads this at each boundary and differences consecutive
    /// readings, so one interval can attribute allocations to nested phases
    /// without ever nesting probes (which [`AllocationProbe::start`] refuses).
    /// Returns zeros when no interval is active.
    #[must_use]
    pub fn snapshot() -> AllocationSample {
        if super::ACTIVE_INTERVALS.load(Ordering::Relaxed) == 0 {
            return AllocationSample {
                allocation_count: 0,
                allocated_bytes: 0,
            };
        }
        AllocationSample {
            allocation_count: ALLOCATION_COUNT.load(Ordering::Relaxed),
            allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
        }
    }

    impl Drop for AllocationProbe {
        fn drop(&mut self) {
            self.disable();
        }
    }

    /// High-water mark of net outstanding bytes over the active interval.
    ///
    /// This is memory usage as the allocator sees it, not
    /// [`AllocationSample::allocated_bytes`], which is cumulative: a region that
    /// allocates and frees the same 2 GB repeatedly reports 2 GB cumulatively
    /// while this peak stays at whatever was live at once.
    ///
    /// Returns `None` when no interval is active. An absent reading is never a
    /// measured zero; callers that serialise it must keep "not collected"
    /// distinct from "collected and small".
    ///
    /// Scope: only memory this interval allocated and had not yet freed. A free
    /// of memory allocated before the interval opened floors the running total
    /// at zero rather than going negative, so the peak can under-report by at
    /// most the pre-interval memory freed inside the region; it never
    /// over-reports. `mmap`, thread stacks and allocator arena overhead are
    /// invisible here.
    #[must_use]
    pub fn outstanding_peak_bytes() -> Option<u64> {
        if super::ACTIVE_INTERVALS.load(Ordering::Relaxed) == 0 {
            return None;
        }
        if !IS_MEASURING.load(Ordering::Relaxed) {
            return None;
        }
        Some(OUTSTANDING_PEAK_BYTES.load(Ordering::Relaxed))
    }

    /// Add `bytes` to the outstanding total and advance the high-water mark.
    ///
    /// Two relaxed read-modify-writes per allocation, only while an interval is
    /// active. Allocation mode already serialises on the counters above, so this
    /// adds no new contention class; it never runs in elapsed-only mode.
    fn grow_outstanding(bytes: u64) {
        if bytes == 0 {
            return;
        }
        let outstanding = OUTSTANDING_BYTES
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        OUTSTANDING_PEAK_BYTES.fetch_max(outstanding, Ordering::Relaxed);
    }

    /// Remove `bytes` from the outstanding total, flooring at zero.
    fn shrink_outstanding(bytes: u64) {
        if bytes == 0 {
            return;
        }
        // A compare-exchange loop rather than `fetch_update`: the saturating
        // floor cannot be expressed as a plain subtraction, and the loop keeps
        // the method name stable across toolchains instead of tracking the
        // rename of `fetch_update`.
        let mut current = OUTSTANDING_BYTES.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_sub(bytes);
            match OUTSTANDING_BYTES.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    /// Add one allocation event's cumulative count and bytes.
    ///
    /// Kept separate from the outstanding total so a `realloc` can record the
    /// whole replacement size cumulatively (its existing meaning) while moving
    /// the outstanding total by the delta only.
    fn record_cumulative(bytes: u64) {
        ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Record one allocation of `bytes` if a probe is currently active.
    ///
    /// Counting uses atomics only, so it never re-enters the allocator. The
    /// first check is the process-wide interval gate, which is zero whenever no
    /// probe is active.
    pub fn record_allocation(bytes: usize) {
        if super::ACTIVE_INTERVALS.load(Ordering::Relaxed) == 0 {
            return;
        }
        if IS_MEASURING.load(Ordering::Relaxed) {
            record_cumulative(bytes as u64);
            grow_outstanding(bytes as u64);
        }
    }

    /// Record one deallocation of `bytes` if a probe is currently active.
    ///
    /// Without this, the outstanding total could only grow and would equal the
    /// cumulative figure, which is the false signal
    /// [`outstanding_peak_bytes`] exists to avoid. The first check is the same
    /// one relaxed load [`record_allocation`] does, so a build that never opens
    /// an interval pays one load per free and nothing else.
    pub fn record_deallocation(bytes: usize) {
        if super::ACTIVE_INTERVALS.load(Ordering::Relaxed) == 0 {
            return;
        }
        if IS_MEASURING.load(Ordering::Relaxed) {
            shrink_outstanding(bytes as u64);
        }
    }

    /// Record one `realloc` from `old_size` to `new_size` if a probe is active.
    ///
    /// Cumulative count and bytes keep their existing meaning: one allocation
    /// event that requested the whole `new_size`. The outstanding total moves by
    /// the size delta instead, because the already-live `old_size` bytes never
    /// stopped being live. A caller must record a reallocation through this
    /// function only, not also through [`record_allocation`], or the
    /// replacement size would be added twice.
    pub fn record_reallocation(old_size: usize, new_size: usize) {
        if super::ACTIVE_INTERVALS.load(Ordering::Relaxed) == 0 {
            return;
        }
        if IS_MEASURING.load(Ordering::Relaxed) {
            record_cumulative(new_size as u64);
            if new_size >= old_size {
                grow_outstanding((new_size - old_size) as u64);
            } else {
                shrink_outstanding((old_size - new_size) as u64);
            }
        }
    }
}

#[test]
fn dropping_probe_disables_the_thread_local_interval() {
    {
        let _probe = AllocationProbe::start();
        record_allocation(7);
    }

    let probe = AllocationProbe::start();
    record_allocation(11);
    assert_eq!(
        probe.finish(),
        AllocationSample {
            allocation_count: 1,
            allocated_bytes: 11,
        }
    );
}

#[test]
fn disabled_probe_counts_nothing() {
    let probe = AllocationProbe::disabled();
    record_allocation(13);
    assert_eq!(
        probe.finish(),
        AllocationSample {
            allocation_count: 0,
            allocated_bytes: 0,
        }
    );
}

#[test]
fn recording_outside_an_interval_is_not_counted() {
    let probe = AllocationProbe::start();
    record_allocation(5);
    assert_eq!(probe.finish().allocation_count, 1);

    // No interval is open now, so this allocation is not counted and does not
    // leak into the next interval.
    record_allocation(5);
    let next = AllocationProbe::start();
    record_allocation(3);
    assert_eq!(next.finish().allocation_count, 1);
}

#[test]
fn process_global_probe_counts_worker_thread_allocations() {
    let probe = process_global::AllocationProbe::start();
    process_global::record_allocation(11);
    std::thread::spawn(|| process_global::record_allocation(7))
        .join()
        .expect("worker thread joins");
    let sample = probe.finish();
    // The interval is process-wide, so other threads may add allocations; the
    // two recorded here must both be present.
    assert!(sample.allocation_count >= 2);
    assert!(sample.allocated_bytes >= 18);
}

/// Set in the re-executed child so the assertions below run exactly once with
/// no other test sharing the process-global interval.
#[cfg(test)]
const OUTSTANDING_PEAK_CHILD_ENV: &str = "AIPERF_HOST_PROBE_OUTSTANDING_PEAK_CHILD";

/// Peak outstanding bytes are memory usage; cumulative bytes are not.
///
/// A region that allocates and frees the same buffer ten times requests ten
/// times its peak. The process-global interval may only be open once per
/// process and the harness runs tests in parallel, so the body re-executes this
/// test binary in a child instead of racing the interval test above.
#[test]
fn outstanding_peak_is_below_cumulative_allocated_bytes() {
    if std::env::var_os(OUTSTANDING_PEAK_CHILD_ENV).is_none() {
        let executable = std::env::current_exe().expect("test executable path");
        let status = std::process::Command::new(executable)
            .args([
                "--test-threads=1",
                "outstanding_peak_is_below_cumulative_allocated_bytes",
            ])
            .env(OUTSTANDING_PEAK_CHILD_ENV, "1")
            .status()
            .expect("child assertion process runs");
        assert!(status.success(), "the child assertion process failed");
        return;
    }

    assert_eq!(
        process_global::outstanding_peak_bytes(),
        None,
        "with no interval open a peak reading must be absent, never a measured zero"
    );

    let probe = process_global::AllocationProbe::start();
    for _ in 0..10 {
        process_global::record_allocation(1_000);
        process_global::record_deallocation(1_000);
    }
    // A growing reallocation contributes only its delta to the live total.
    process_global::record_allocation(1_000);
    process_global::record_reallocation(1_000, 1_500);
    process_global::record_deallocation(1_500);

    let peak = process_global::outstanding_peak_bytes().expect("an interval is open");
    let sample = probe.finish();
    assert_eq!(
        peak, 1_500,
        "the high-water mark is the largest live total, not a cumulative sum"
    );
    assert!(
        peak < sample.allocated_bytes,
        "peak {peak} must be below cumulative {}: cumulative bytes are not memory usage",
        sample.allocated_bytes
    );
    assert_eq!(
        process_global::outstanding_peak_bytes(),
        None,
        "the peak reading disappears with the interval rather than lingering"
    );
}
