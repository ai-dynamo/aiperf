// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation allocation receipts for the captured-record reduction.
//!
//! Both the graph and request-replay tails derive the run span, warmup
//! presence, and successful-endpoint set from the *whole* captured-record
//! population. The instrument is the allocation count of that whole operation,
//! not wall clock: the operation is a single ordered pass, so a per-record
//! allocation shows up as a count that scales with the record population.
//!
//! Two operations are measured, each on its own interval:
//!
//! - `scan` is the request-replay operation: derive run facts from an
//!   already-owned record slice without consuming it.
//! - `reduce_retain` is the graph retain-path operation: derive the same facts
//!   while moving every record into the retained set.
//!
//! The reduction clones an endpoint URL only the first time it is observed, so
//! a run against `URLS` endpoints allocates a bounded number of strings
//! regardless of how many records it reduced. The `checksum` is a digest of
//! every derived fact, so a change that alters any run-level value is visible
//! as a different checksum even when the allocation count is unchanged.

use super::*;
use aiperf_core::host_probe::allocation_probe::{AllocationProbe, AllocationSample};
use uuid::Uuid;

/// Records reduced by each measured operation.
const RECORDS: usize = 4096;
/// Distinct endpoint URLs the fixture records cycle through.
const URLS: [&str; 2] = ["http://endpoint-a.invalid", "http://endpoint-b.invalid"];

fn captured_records(count: usize) -> Vec<CapturedRecord> {
    (0..count)
        .map(|index| {
            let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(
                index as i64,
                index as i64 + 1,
                MetricsPhase::Profiling,
            );
            ingest.request_index = Some(index);
            ingest.dimensions.endpoint_url = Some(URLS[index % URLS.len()].to_owned());
            CapturedRecord {
                uuid: Uuid::from_u128(index as u128),
                x_correlation_id: format!("corr-{index}"),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            }
        })
        .collect()
}

/// Digest of every run-level fact the reduction derives.
fn scan_checksum(scan: &CapturedRecordScan) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[u8::from(scan.has_warmup)]);
    for value in [
        scan.profiling_start,
        scan.profiling_end,
        scan.run_start,
        scan.run_end,
    ] {
        hasher.update(&value.unwrap_or(i64::MIN).to_le_bytes());
    }
    for url in &scan.endpoints_successful {
        hasher.update(url.as_bytes());
        hasher.update(&[0]);
    }
    hasher.finalize().to_hex().to_string()
}

fn report(operation: &str, iterations: u64, sample: AllocationSample, checksum: &str) {
    println!(
        "AIPERF_ALLOCATION_SAMPLE {}",
        serde_json::json!({
            "operation": operation,
            "records": iterations,
            "allocation_count": sample.allocation_count,
            "allocated_bytes": sample.allocated_bytes,
            "allocation_count_per_record":
                sample.allocation_count as f64 / iterations as f64,
            "allocated_bytes_per_record":
                sample.allocated_bytes as f64 / iterations as f64,
            "checksum": checksum,
        })
    );
}

#[test]
fn whole_record_population_reduces_without_a_per_record_allocation() {
    let records = captured_records(RECORDS);
    // Warm the set's first insertion and any lazy allocator state outside the
    // measured interval, so the sample is the steady-state pass.
    let warm = scan_captured_records(&records);
    assert_eq!(
        scan_checksum(&warm),
        scan_checksum(&scan_captured_records(&records))
    );

    let probe = AllocationProbe::start();
    let scan = scan_captured_records(&records);
    let sample = probe.finish();
    let checksum = scan_checksum(&scan);
    report("scan", RECORDS as u64, sample, &checksum);

    assert!(!scan.has_warmup);
    assert_eq!(scan.run_start, Some(0));
    assert_eq!(scan.run_end, Some(RECORDS as i64));
    assert_eq!(scan.profiling_start, Some(0));
    assert_eq!(scan.profiling_end, Some(RECORDS as i64));
    assert_eq!(scan.endpoints_successful.len(), URLS.len());
    assert_eq!(
        checksum, "8c00652e0b80e4d8f3d1bf4f473ce182ef1c2a2bae7b8268922318d5bc239cde",
        "derived run facts changed"
    );
    // One clone per distinct URL plus the set's own growth; never one per record.
    assert!(
        sample.allocation_count <= URLS.len() as u64 + 4,
        "the scan allocated {} times for {} records over {} URLs",
        sample.allocation_count,
        RECORDS,
        URLS.len()
    );
}

#[test]
fn whole_record_population_retains_without_a_per_record_allocation() {
    let records = captured_records(RECORDS);
    let (warm, warm_scan) = reduce_captured_records(records.clone(), false, |_| Ok(())).unwrap();
    assert_eq!(warm.len(), RECORDS);

    let probe = AllocationProbe::start();
    let (retained, scan) = reduce_captured_records(records, false, |_| Ok(())).unwrap();
    let sample = probe.finish();
    let checksum = scan_checksum(&scan);
    report("reduce_retain", RECORDS as u64, sample, &checksum);

    assert_eq!(retained.len(), RECORDS);
    assert_eq!(scan_checksum(&warm_scan), checksum);
    assert!(
        sample.allocation_count <= URLS.len() as u64 + 4,
        "the retain reduction allocated {} times for {} records over {} URLs",
        sample.allocation_count,
        RECORDS,
        URLS.len()
    );
}

#[test]
fn endpoint_diagnostics_exclude_failed_cancelled_and_unresolved_records() {
    let mut records = captured_records(5);
    records[0].ingest.dimensions.endpoint_url = Some("http://host/v1/models/alpha".to_owned());
    records[1].ingest.dimensions.endpoint_url = Some("http://host/v1/models/beta".to_owned());
    records[2].ingest.errored = true;
    records[2].ingest.dimensions.endpoint_url = Some("http://provisional-failed".to_owned());
    records[3].ingest.canceled = true;
    records[3].ingest.dimensions.endpoint_url = Some("http://provisional-cancelled".to_owned());
    records[4].ingest.dimensions.endpoint_url = None;
    let expected = BTreeSet::from([
        "http://host/v1/models/alpha".to_owned(),
        "http://host/v1/models/beta".to_owned(),
    ]);
    assert_eq!(
        scan_captured_records(&records).endpoints_successful,
        expected
    );
    for fold in [false, true] {
        let (_, scan) = reduce_captured_records(records.clone(), fold, |_| Ok(())).unwrap();
        assert_eq!(scan.endpoints_successful, expected);
    }
}

#[test]
fn fold_reduction_retains_only_errored_records() {
    let mut records = captured_records(64);
    for index in [3_usize, 17, 41] {
        records[index].ingest.errored = true;
    }
    let (retained, scan) = reduce_captured_records(records, true, |_| Ok(())).unwrap();
    assert_eq!(retained.len(), 3);
    assert_eq!(scan.endpoints_successful.len(), URLS.len());
}

// ---------------------------------------------------------------------------
// Interleaved wall-clock comparison
// ---------------------------------------------------------------------------

/// The pre-optimization scan, reproduced verbatim so both legs of the
/// wall-clock comparison run in the SAME test binary. This is the exact loop
/// the change replaced: an unconditional per-record URL clone.
fn observe_baseline(
    scan: &mut CapturedRecordScan,
    ingest: &aiperf_core::model::metrics::RecordIngest,
) {
    if ingest.phase == MetricsPhase::Warmup {
        scan.has_warmup = true;
    }
    scan.run_start = Some(
        scan.run_start
            .map_or(ingest.start_ns, |value| value.min(ingest.start_ns)),
    );
    scan.run_end = Some(
        scan.run_end
            .map_or(ingest.end_ns, |value| value.max(ingest.end_ns)),
    );
    if ingest.phase == MetricsPhase::Profiling {
        scan.profiling_start = Some(
            scan.profiling_start
                .map_or(ingest.start_ns, |value| value.min(ingest.start_ns)),
        );
        scan.profiling_end = Some(
            scan.profiling_end
                .map_or(ingest.end_ns, |value| value.max(ingest.end_ns)),
        );
        if !(ingest.errored || ingest.canceled)
            && let Some(url) = ingest.dimensions.endpoint_url.clone()
        {
            scan.endpoints_successful.insert(url);
        }
    }
}

/// The pre-optimization whole-population scan (unconditional clone).
fn scan_captured_records_baseline(records: &[CapturedRecord]) -> CapturedRecordScan {
    let mut scan = CapturedRecordScan::default();
    for record in records {
        observe_baseline(&mut scan, &record.ingest);
    }
    scan
}

/// The pre-optimization reduction: unconditional clone plus an unsized retain
/// `Vec` that grows from empty.
fn reduce_captured_records_baseline(
    records: Vec<CapturedRecord>,
    graph_fold: bool,
    mut on_record: impl FnMut(&CapturedRecord) -> Result<()>,
) -> Result<(Vec<CapturedRecord>, CapturedRecordScan)> {
    let mut scan = CapturedRecordScan::default();
    let mut retained = Vec::new();
    for record in records {
        on_record(&record)?;
        observe_baseline(&mut scan, &record.ingest);
        let is_error = record.ingest.errored || record.ingest.canceled;
        if !graph_fold || is_error {
            retained.push(record);
        }
    }
    Ok((retained, scan))
}

/// Median of a sample set. `ITERATIONS` is odd, so this is one observed sample.
fn median_ns(samples: &mut [i64]) -> i64 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn min_ns(samples: &[i64]) -> i64 {
    *samples.iter().min().expect("samples are non-empty")
}

fn max_ns(samples: &[i64]) -> i64 {
    *samples.iter().max().expect("samples are non-empty")
}

fn pct(baseline: i64, optimized: i64) -> f64 {
    (optimized - baseline) as f64 / baseline as f64 * 100.0
}

/// Interleaved wall-clock receipt for the whole record-reduction operation.
///
/// Both legs run in this one binary, alternating order every iteration so a
/// monotonic machine drift affects baseline and optimized equally. The
/// baseline is a verbatim copy of the pre-change loop; the optimized leg calls
/// the production functions. `RealClockAnchor` is the repo's monotonic
/// stopwatch (the repository policy gates `Instant::now` in test-gated items).
///
/// This is the record-reduction operation, NOT a whole run: a full run is
/// dominated by dispatch, so the end-to-end share is small and this receipt
/// must not be read as an end-to-end speedup.
#[test]
#[ignore = "wall-clock receipt; run explicitly with --include-ignored"]
fn interleaved_wall_clock_median_of_the_whole_reduction() {
    use aiperf_core::clock::RealClockAnchor;

    const ITERATIONS: usize = 21;
    let records = captured_records(RECORDS);

    // Warm both legs so allocator and cache state are comparable.
    for _ in 0..3 {
        std::hint::black_box(scan_captured_records_baseline(&records));
        std::hint::black_box(scan_captured_records(&records));
        std::hint::black_box(
            reduce_captured_records_baseline(records.clone(), false, |_| Ok(())).unwrap(),
        );
        std::hint::black_box(reduce_captured_records(records.clone(), false, |_| Ok(())).unwrap());
    }

    let mut scan_base = Vec::with_capacity(ITERATIONS);
    let mut scan_opt = Vec::with_capacity(ITERATIONS);
    let mut reduce_base = Vec::with_capacity(ITERATIONS);
    let mut reduce_opt = Vec::with_capacity(ITERATIONS);

    let run_scan = |baseline: bool| {
        let anchor = RealClockAnchor::now();
        let scan = if baseline {
            scan_captured_records_baseline(&records)
        } else {
            scan_captured_records(&records)
        };
        let elapsed = anchor.now_ns();
        std::hint::black_box(&scan);
        elapsed
    };
    let run_reduce = |baseline: bool| {
        // The input clone is prepared BEFORE the timer: it is fixture setup,
        // not part of the measured reduction.
        let input = records.clone();
        let anchor = RealClockAnchor::now();
        let result = if baseline {
            reduce_captured_records_baseline(input, false, |_| Ok(())).unwrap()
        } else {
            reduce_captured_records(input, false, |_| Ok(())).unwrap()
        };
        let elapsed = anchor.now_ns();
        std::hint::black_box(&result);
        elapsed
    };

    for iteration in 0..ITERATIONS {
        if iteration % 2 == 0 {
            scan_base.push(run_scan(true));
            scan_opt.push(run_scan(false));
            reduce_base.push(run_reduce(true));
            reduce_opt.push(run_reduce(false));
        } else {
            scan_opt.push(run_scan(false));
            scan_base.push(run_scan(true));
            reduce_opt.push(run_reduce(false));
            reduce_base.push(run_reduce(true));
        }
    }

    let scan_base_median = median_ns(&mut scan_base);
    let scan_opt_median = median_ns(&mut scan_opt);
    let reduce_base_median = median_ns(&mut reduce_base);
    let reduce_opt_median = median_ns(&mut reduce_opt);

    // Behaviour identity: both legs derive the same facts.
    let base_scan = scan_captured_records_baseline(&records);
    let opt_scan = scan_captured_records(&records);
    let checksum = scan_checksum(&opt_scan);
    assert_eq!(scan_checksum(&base_scan), checksum);
    assert!(scan_base_median > 0 && scan_opt_median > 0);
    assert!(reduce_base_median > 0 && reduce_opt_median > 0);

    println!(
        "AIPERF_WALL_CLOCK {}",
        serde_json::json!({
            "iterations": ITERATIONS,
            "records": RECORDS,
            "scan": {
                "baseline_median_ns": scan_base_median,
                "optimized_median_ns": scan_opt_median,
                "pct": pct(scan_base_median, scan_opt_median),
                "baseline_min_ns": min_ns(&scan_base),
                "baseline_max_ns": max_ns(&scan_base),
                "optimized_min_ns": min_ns(&scan_opt),
                "optimized_max_ns": max_ns(&scan_opt),
            },
            "reduce_retain": {
                "baseline_median_ns": reduce_base_median,
                "optimized_median_ns": reduce_opt_median,
                "pct": pct(reduce_base_median, reduce_opt_median),
                "baseline_min_ns": min_ns(&reduce_base),
                "baseline_max_ns": max_ns(&reduce_base),
                "optimized_min_ns": min_ns(&reduce_opt),
                "optimized_max_ns": max_ns(&reduce_opt),
            },
            "checksum": checksum,
        })
    );
}
