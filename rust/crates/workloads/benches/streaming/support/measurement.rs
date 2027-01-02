// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measurement receipts shared by the frontier benchmark and its tests.
//!
//! Two receipt kinds are taken over the same deterministic workload. Elapsed
//! samples are wall-clock and are taken with no allocation-counting interval
//! open; allocation samples are cumulative and are taken with one open. The
//! allocation figures are sums over every measured pass, so a per-action or
//! per-cycle reading normalizes by the units in all of those passes, not by one
//! pass's units.
//!
//! Allocation figures carry their provenance: a count no allocator observed, or
//! one `AIPERF_BENCH_DISABLE_ALLOC_PROBE` suppressed, is "not measured" and is
//! rendered as JSON `null` rather than as a zero.

use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;

/// Which receipt a measured pass is taking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    /// Wall-clock only; no allocation interval is open.
    Elapsed,
    /// Allocation counters only; no elapsed sample is taken.
    Allocation,
}

/// Cumulative allocation counters over every measured allocation pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationTotals {
    /// Allocations summed across every measured pass.
    pub allocation_count: u64,
    /// Allocated bytes summed across every measured pass.
    pub allocated_bytes: u64,
    /// Whether `AIPERF_BENCH_DISABLE_ALLOC_PROBE` made every interval a no-op.
    ///
    /// Read by [`measure_passes`] rather than by each receipt writer, so a
    /// receipt cannot forget to say the counters above are "not measured"
    /// rather than "measured zero".
    pub probe_suppressed: bool,
}

/// Instrument name for an executable that installs no counting allocator.
///
/// A build without one observes no allocations at all, so every count it would
/// report is "not measured".
pub const NO_ALLOCATION_INSTRUMENT: &str = "none";

/// Provenance of the allocation figures a receipt carries.
///
/// A zero count is a measurement only when a counting allocator observed it
/// *and* no environment opt-out suppressed the probe; the owning probe module
/// requires every receipt to state which case it is in, because the two are not
/// interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationProvenance {
    /// The counting allocator this executable installed, or
    /// [`NO_ALLOCATION_INSTRUMENT`].
    pub instrument: &'static str,
    /// Whether `AIPERF_BENCH_DISABLE_ALLOC_PROBE` suppressed every interval.
    pub suppressed_by_environment: bool,
}

impl Default for AllocationProvenance {
    /// An executable that counts nothing: no instrument, not suppressed.
    ///
    /// The safe default, because a receipt built without stating its
    /// provenance must not read as measured.
    fn default() -> Self {
        Self {
            instrument: NO_ALLOCATION_INSTRUMENT,
            suppressed_by_environment: false,
        }
    }
}

impl AllocationProvenance {
    /// Whether the allocation figures this receipt carries were measured.
    #[must_use]
    pub fn is_measured(self) -> bool {
        self.instrument != NO_ALLOCATION_INSTRUMENT && !self.suppressed_by_environment
    }

    /// Render one allocation figure for a receipt line.
    ///
    /// JSON `null` when [`is_measured`](Self::is_measured) is false, so a
    /// suppressed or allocator-less run cannot print a zero that a reader would
    /// take for a measured zero.
    #[must_use]
    pub fn figure(self, value: impl std::fmt::Display) -> String {
        if self.is_measured() {
            value.to_string()
        } else {
            String::from("null")
        }
    }
}

/// One case's raw receipts: cumulative allocation totals over every measured
/// pass plus one wall-clock sample per measured pass.
#[derive(Clone, Debug, Default)]
pub struct CaseReceipt {
    /// Measured passes.
    pub iterations: usize,
    /// Actions or cycles completed in one pass.
    pub units_per_pass: usize,
    /// Whether the allocation figures below were measured, and by what.
    pub allocation: AllocationProvenance,
    /// Allocation count summed across every measured pass.
    pub allocation_count: u64,
    /// Allocated bytes summed across every measured pass.
    pub allocated_bytes: u64,
    /// One wall-clock sample per measured pass, in pass order.
    pub elapsed_ns: Vec<u64>,
}

impl CaseReceipt {
    /// Allocation count per action (or cycle) over every measured pass.
    #[must_use]
    pub fn allocs_per_unit(&self) -> f64 {
        per_unit(self.allocation_count, self.units_per_pass, self.iterations)
    }

    /// Allocated bytes per action (or cycle) over every measured pass.
    #[must_use]
    pub fn bytes_per_unit(&self) -> f64 {
        per_unit(self.allocated_bytes, self.units_per_pass, self.iterations)
    }

    /// Median and mean wall-clock nanoseconds of one pass.
    #[must_use]
    pub fn elapsed(&self) -> ElapsedSummary {
        let mut sorted = self.elapsed_ns.clone();
        sorted.sort_unstable();
        let median_ns = sorted.get(sorted.len() / 2).copied().unwrap_or(0);
        let mean_ns = if sorted.is_empty() {
            0
        } else {
            sorted.iter().sum::<u64>() / sorted.len() as u64
        };
        ElapsedSummary { median_ns, mean_ns }
    }
}

/// Median and mean wall-clock nanoseconds of one pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElapsedSummary {
    /// Median sample, which is what a speed claim is read from.
    pub median_ns: u64,
    /// Mean sample.
    pub mean_ns: u64,
}

/// Per-unit figure from a total summed over `iterations` measured passes.
///
/// The allocation receipts are cumulative over every measured pass, so a
/// per-unit figure must divide by the units in all of them. Dividing by one
/// pass's units would overstate the reading by the pass count.
#[must_use]
pub fn per_unit(total: u64, units_per_pass: usize, iterations: usize) -> f64 {
    let units = units_per_pass as f64 * iterations as f64;
    if units == 0.0 {
        0.0
    } else {
        total as f64 / units
    }
}

/// Take one elapsed receipt and one allocation receipt in separate passes.
///
/// [`AllocationProbe`] owns the rule that elapsed measurement must not run
/// inside an allocation-counting interval: while an interval is open, every
/// allocation traverses the thread-local accounting path and updates its
/// counters, which contaminates the wall-clock. The two receipts are therefore
/// taken in separate passes over the same workload. Elapsed passes run with no
/// interval open and record no allocation counters; allocation passes open the
/// probe and record no elapsed sample.
///
/// `run` executes the complete deterministic workload and returns its
/// `(checksum, actions)`. Both passes assert the checksum and action count
/// against the expected values, so a pass that silently measured different work
/// fails instead of reporting a receipt.
///
/// The returned totals record whether `AIPERF_BENCH_DISABLE_ALLOC_PROBE`
/// suppressed the counting interval, so a receipt can state that its counters
/// are "not measured" instead of printing them as a measured zero.
#[must_use]
pub fn measure_passes<F>(
    iterations: usize,
    expected_checksum: u64,
    expected_actions: usize,
    mut run: F,
) -> (Vec<u64>, AllocationTotals)
where
    F: FnMut(PassKind) -> (u64, usize),
{
    let mut elapsed_ns = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        let (checksum, actions) = run(PassKind::Elapsed);
        elapsed_ns.push(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX));
        assert_eq!(checksum, expected_checksum, "elapsed pass checksum drifted");
        assert_eq!(actions, expected_actions, "elapsed pass action count");
    }

    let mut totals = AllocationTotals {
        allocation_count: 0,
        allocated_bytes: 0,
        probe_suppressed: aiperf_core::host_probe::allocation_probe::disabled_by_environment(),
    };
    for _ in 0..iterations {
        let probe = AllocationProbe::start();
        let (checksum, actions) = run(PassKind::Allocation);
        let sample = probe.finish();
        assert_eq!(
            checksum, expected_checksum,
            "allocation pass checksum drifted"
        );
        assert_eq!(actions, expected_actions, "allocation pass action count");
        totals.allocation_count += sample.allocation_count;
        totals.allocated_bytes += sample.allocated_bytes;
    }
    (elapsed_ns, totals)
}
