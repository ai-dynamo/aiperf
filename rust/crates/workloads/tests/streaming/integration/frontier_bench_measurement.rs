// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Benchmark receipt normalization without invoking any measurement.
//!
//! The allocation counters are cumulative over every measured pass, so a
//! per-action or per-cycle reading must divide by the units in all of them.
//! Elapsed and allocation receipts are also taken in separate passes, because
//! the allocation probe forbids an open counting interval while elapsed time is
//! measured. These controls use synthetic totals and hand-recorded allocation
//! events, so they hold whether or not the benchmark can run.

#[path = "../../../benches/streaming/support/measurement.rs"]
mod measurement;

use std::cell::Cell;

use measurement::{
    AllocationProvenance, CaseReceipt, NO_ALLOCATION_INSTRUMENT, PassKind, measure_passes, per_unit,
};

#[test]
fn per_unit_readings_normalize_by_every_measured_pass() {
    // 31 measured passes of 4 actions, 7 allocations and 13 bytes per action.
    // The receipt holds the sum over all passes, so the per-action reading is
    // unchanged; a divisor of one pass's units would report 31 times as much.
    let receipt = CaseReceipt {
        iterations: 31,
        units_per_pass: 4,
        allocation: AllocationProvenance::default(),
        allocation_count: 31 * 4 * 7,
        allocated_bytes: 31 * 4 * 13,
        elapsed_ns: Vec::new(),
    };
    assert_eq!(receipt.allocs_per_unit(), 7.0);
    assert_eq!(receipt.bytes_per_unit(), 13.0);
    assert_ne!(receipt.allocs_per_unit(), (31 * 4 * 7) as f64 / 4.0);
    assert_ne!(receipt.bytes_per_unit(), (31 * 4 * 13) as f64 / 4.0);
    // These totals are authored, so nothing observed them: the unstated
    // provenance must stay unmeasured rather than claim a measured zero.
    assert!(!receipt.allocation.is_measured());

    // A pass count that is not the shipped 31 proves the divisor is the
    // measured pass count rather than a constant.
    let non_default = CaseReceipt {
        iterations: 7,
        units_per_pass: 3,
        allocation: AllocationProvenance::default(),
        allocation_count: 7 * 3 * 5,
        allocated_bytes: 7 * 3 * 2,
        elapsed_ns: Vec::new(),
    };
    assert_eq!(non_default.allocs_per_unit(), 5.0);
    assert_eq!(non_default.bytes_per_unit(), 2.0);

    // One pass keeps the familiar per-unit reading.
    let single = CaseReceipt {
        iterations: 1,
        units_per_pass: 4,
        allocation: AllocationProvenance::default(),
        allocation_count: 4 * 9,
        allocated_bytes: 4 * 6,
        elapsed_ns: Vec::new(),
    };
    assert_eq!(single.allocs_per_unit(), 9.0);
    assert_eq!(single.bytes_per_unit(), 6.0);

    // The free helper carries the same contract the receipt methods use.
    assert_eq!(per_unit(31 * 4 * 7, 4, 31), 7.0);
    assert_eq!(per_unit(7 * 3 * 5, 3, 7), 5.0);
    assert_eq!(per_unit(4 * 9, 4, 1), 9.0);
}

#[test]
fn elapsed_summary_reports_the_median_and_mean_of_one_pass() {
    let receipt = CaseReceipt {
        iterations: 5,
        units_per_pass: 2,
        allocation: AllocationProvenance::default(),
        allocation_count: 0,
        allocated_bytes: 0,
        // Deliberately unsorted, with one outlier that must move the mean and
        // leave the median alone.
        elapsed_ns: vec![500, 100, 300, 200, 9_000],
    };
    let elapsed = receipt.elapsed();
    assert_eq!(elapsed.median_ns, 300);
    assert_eq!(elapsed.mean_ns, 2_020);
}

#[test]
fn elapsed_and_allocation_receipts_are_taken_in_separate_passes() {
    const ITERATIONS: usize = 5;
    const CHECKSUM: u64 = 0x5eed;
    const ACTIONS: usize = 3;
    let calls = Cell::new(0_usize);
    let (elapsed_ns, totals) = measure_passes(ITERATIONS, CHECKSUM, ACTIONS, |_kind| {
        calls.set(calls.get() + 1);
        // Recorded by hand so the expected count is exact. Only the allocation
        // pass has a counting interval open, so the elapsed pass must not
        // contribute; an overlap would double both totals.
        aiperf_core::host_probe::allocation_probe::record_allocation(64);
        (CHECKSUM, ACTIONS)
    });
    assert_eq!(
        calls.get(),
        ITERATIONS * 2,
        "each receipt covers every pass"
    );
    assert_eq!(elapsed_ns.len(), ITERATIONS, "one elapsed sample per pass");
    if totals.probe_suppressed {
        // `AIPERF_BENCH_DISABLE_ALLOC_PROBE` is a documented opt-out: every
        // interval is a no-op, so there is no count to assert. The pass split
        // is still covered by the call and sample assertions above.
        assert_eq!(
            totals.allocation_count, 0,
            "a suppressed probe counts nothing"
        );
        assert_eq!(
            totals.allocated_bytes, 0,
            "a suppressed probe counts nothing"
        );
        return;
    }
    assert!(!totals.probe_suppressed, "an unsuppressed run says so");
    assert_eq!(totals.allocation_count, ITERATIONS as u64);
    assert_eq!(totals.allocated_bytes, ITERATIONS as u64 * 64);
}

#[test]
fn allocation_figures_are_null_when_no_probe_observed_them() {
    // "Not measured" must not render as "measured zero": both unmeasured cases
    // print `null` for every figure, whatever the carried totals say.
    let suppressed = AllocationProvenance {
        instrument: "aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator",
        suppressed_by_environment: true,
    };
    assert!(!suppressed.is_measured());
    assert_eq!(suppressed.figure(0_u64), "null");
    assert_eq!(suppressed.figure(format_args!("{:.3}", 0.0)), "null");

    let uninstalled = AllocationProvenance {
        instrument: NO_ALLOCATION_INSTRUMENT,
        suppressed_by_environment: false,
    };
    assert!(!uninstalled.is_measured());
    assert_eq!(uninstalled.figure(0_u64), "null");
    assert_eq!(uninstalled.figure(7_u64), "null");

    // A receipt that states no provenance is the unmeasured default, so a
    // writer that forgets cannot publish a measured-looking zero.
    assert!(!AllocationProvenance::default().is_measured());
    assert_eq!(AllocationProvenance::default().figure(0_u64), "null");

    // A measured zero is a real measurement and must stay distinguishable.
    let measured = AllocationProvenance {
        instrument: "aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator",
        suppressed_by_environment: false,
    };
    assert!(measured.is_measured());
    assert_eq!(measured.figure(0_u64), "0");
    assert_eq!(measured.figure(7_u64), "7");
    assert_eq!(measured.figure(format_args!("{:.3}", 1.5)), "1.500");
}

#[test]
fn each_receipt_verifies_the_workload_it_measured() {
    let elapsed_rejects = std::panic::catch_unwind(|| {
        measure_passes(2, 9, 4, |kind| match kind {
            PassKind::Elapsed => (9, 3),
            PassKind::Allocation => (9, 4),
        })
    });
    assert!(
        elapsed_rejects.is_err(),
        "the elapsed receipt must verify its action count"
    );

    let allocation_rejects = std::panic::catch_unwind(|| {
        measure_passes(2, 9, 4, |kind| match kind {
            PassKind::Elapsed => (9, 4),
            PassKind::Allocation => (8, 4),
        })
    });
    assert!(
        allocation_rejects.is_err(),
        "the allocation receipt must verify its checksum"
    );

    let accepted = std::panic::catch_unwind(|| measure_passes(2, 9, 4, |_kind| (9, 4)));
    let (elapsed_ns, _) = accepted.expect("an identical workload is accepted");
    assert_eq!(elapsed_ns.len(), 2);
}
