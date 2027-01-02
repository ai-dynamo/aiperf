// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller's sketch-store merge (`merge_store_partitions`) across worker
//! orders and shard topologies.
//!
//! The contract these controls pin is deliberately narrower than associativity:
//!
//! - **Exact:** record count, minimum and maximum agree across every arrival
//!   order, worker-ID assignment and shard topology.
//! - **Deterministic only for fixed worker IDs:** `merge_store_partitions` folds
//!   in ascending worker-group id, so arrival order cannot change a result, but
//!   reassigning which shard holds which id may.
//! - **Approximate across assignments and topologies:** t-digest percentiles
//!   stay within `DIGEST_QUANTILE_REL_EPSILON` of each other. The spread is
//!   expected to be NONZERO — these tests assert that it is, so they cannot pass
//!   by accident on a merge that quietly stopped exercising the digest, and so
//!   no one reads them as a bit-parity or universal-associativity claim.

use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_core::model::metrics::window::Phase;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::sketch::DEFAULT_COMPRESSION;
use aiperf_engine::distributed::shard::{ColumnStorePartition, merge_store_partitions};
use aiperf_results::metrics::fold::DIGEST_QUANTILE_REL_EPSILON;
use aiperf_results::metrics::store::ColumnStore;

const TAG: MetricTagId = MetricTagId::InterChunkLatency;
const QUANTILES: [f64; 9] = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99];

fn config() -> MetricsConfig {
    MetricsConfig {
        storage_mode: MetricsStorageMode::Sketch {
            compression: DEFAULT_COMPRESSION,
        },
        ..MetricsConfig::default()
    }
}

/// Deterministic LCG so the measured spread is reproducible run to run.
fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Heavy-tailed, latency-shaped samples (log-uniform over four decades), the
/// distribution that stresses the digest's tail clustering hardest.
fn population(seed: u64, count: usize) -> Vec<f64> {
    let mut state = seed;
    (0..count)
        .map(|_| 10f64.powf(1.0 + 4.0 * lcg(&mut state)))
        .collect()
}

/// One worker group's folded sketch store, shipped as the controller receives it.
fn partition(worker_group_id: u32, values: &[f64]) -> ColumnStorePartition {
    let mut store = ColumnStore::with_storage_mode(MetricsStorageMode::Sketch {
        compression: DEFAULT_COMPRESSION,
    });
    for &value in values {
        let row = store.push_record(&RecordIngest::minimal(0, 1, Phase::Profiling));
        store.set_metric_f64(row, TAG, value);
        store.harvest_row_to_sketch(row, Phase::Profiling, Some(0));
        store.clear_rows();
    }
    ColumnStorePartition::from_store(worker_group_id, store)
}

/// What the merged report is built from: exact aggregates plus percentiles.
#[derive(Debug, Clone, PartialEq)]
struct Merged {
    count: u64,
    min: f64,
    max: f64,
    percentiles: Vec<Option<f64>>,
}

fn merge(partitions: Vec<ColumnStorePartition>) -> Merged {
    let merged = merge_store_partitions(config(), partitions).expect("sketch partitions merge");
    let sketch = merged
        .column_store()
        .sketch()
        .expect("merged store keeps sketch storage")
        .tag(Phase::Profiling, TAG)
        .expect("merged sketch carries the tag");
    Merged {
        count: sketch.count(),
        min: sketch.min(),
        max: sketch.max(),
        percentiles: sketch.quantiles(&QUANTILES),
    }
}

fn relative_spread(a: &Merged, b: &Merged) -> f64 {
    a.percentiles
        .iter()
        .zip(&b.percentiles)
        .map(|(a, b)| {
            let (a, b) = (a.expect("percentile"), b.expect("percentile"));
            let scale = a.abs().max(b.abs());
            if scale == 0.0 {
                0.0
            } else {
                (a - b).abs() / scale
            }
        })
        .fold(0.0, f64::max)
}

/// All permutations of `items` (Heap's algorithm), so no arrival order is skipped.
fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    fn heap<T: Clone>(k: usize, items: &mut Vec<T>, out: &mut Vec<Vec<T>>) {
        if k <= 1 {
            out.push(items.clone());
            return;
        }
        heap(k - 1, items, out);
        for i in 0..k - 1 {
            if k.is_multiple_of(2) {
                items.swap(i, k - 1);
            } else {
                items.swap(0, k - 1);
            }
            heap(k - 1, items, out);
        }
    }
    let mut out = Vec::new();
    heap(items.len(), &mut items.to_vec(), &mut out);
    out
}

/// Four shards of different sizes over distinct seeds, so K1 cluster boundaries
/// depend on merge order (equal shards would hide the effect).
fn shards() -> Vec<Vec<f64>> {
    [
        (0x5EED_1234u64, 500usize),
        (0xDEAD_BEEF, 1000),
        (0x0BAD_F00D, 251),
        (0xC0FF_EE00, 1700),
    ]
    .iter()
    .map(|&(seed, count)| population(seed, count))
    .collect()
}

#[test]
fn arrival_order_never_changes_a_merge_with_fixed_worker_ids() {
    let shards = shards();
    let ids: Vec<u32> = (0..shards.len() as u32).collect();
    let reference = merge(
        ids.iter()
            .map(|&id| partition(id, &shards[id as usize]))
            .collect(),
    );
    let orders = permutations(&ids);
    assert_eq!(orders.len(), 24, "every arrival order of four groups");
    for order in orders {
        let arrived = merge(
            order
                .iter()
                .map(|&id| partition(id, &shards[id as usize]))
                .collect(),
        );
        assert_eq!(
            arrived, reference,
            "merge_store_partitions sorts by worker-group id, so arrival order {order:?} \
             must reproduce the reference bit for bit"
        );
    }
}

#[test]
fn reassigning_worker_ids_keeps_count_and_extrema_exact_and_percentiles_within_tolerance() {
    let shards = shards();
    let ids: Vec<u32> = (0..shards.len() as u32).collect();
    let reference = merge(
        ids.iter()
            .map(|&id| partition(id, &shards[id as usize]))
            .collect(),
    );
    let mut worst = 0.0f64;
    for assignment in permutations(&ids) {
        // Shard `i` ships under id `assignment[i]`: the same data folds in a
        // different ascending-id order.
        let merged = merge(
            assignment
                .iter()
                .enumerate()
                .map(|(shard, &id)| partition(id, &shards[shard]))
                .collect(),
        );
        assert_eq!(
            merged.count, reference.count,
            "count is exact: {assignment:?}"
        );
        assert_eq!(merged.min, reference.min, "min is exact: {assignment:?}");
        assert_eq!(merged.max, reference.max, "max is exact: {assignment:?}");
        let spread = relative_spread(&merged, &reference);
        assert!(
            spread <= DIGEST_QUANTILE_REL_EPSILON,
            "assignment {assignment:?} moved a percentile by {spread:e}, beyond the declared \
             tolerance {DIGEST_QUANTILE_REL_EPSILON:e}"
        );
        worst = worst.max(spread);
    }
    assert!(
        worst > 0.0,
        "worker-ID reassignment is documented as approximately (not exactly) associative; a \
         zero spread across all 24 assignments means this control no longer exercises the \
         order-dependent digest merge"
    );
}

#[test]
fn alternate_shard_topologies_keep_count_and_extrema_exact_and_percentiles_within_tolerance() {
    let all: Vec<f64> = shards().into_iter().flatten().collect();
    // One group ingesting everything is the single-digest reference.
    let reference = merge(vec![partition(0, &all)]);
    assert_eq!(reference.count, all.len() as u64);

    let mut worst = 0.0f64;
    for groups in [2usize, 3, 5, 8] {
        for layout in ["round_robin", "contiguous_uneven"] {
            let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); groups];
            match layout {
                "round_robin" => {
                    for (index, &value) in all.iter().enumerate() {
                        buckets[index % groups].push(value);
                    }
                }
                _ => {
                    // Triangular block sizes: group g gets g + 1 parts.
                    let parts = groups * (groups + 1) / 2;
                    let mut next = 0usize;
                    for (group, bucket) in buckets.iter_mut().enumerate() {
                        let end = if group + 1 == groups {
                            all.len()
                        } else {
                            next + all.len() * (group + 1) / parts
                        };
                        bucket.extend_from_slice(&all[next..end]);
                        next = end;
                    }
                }
            }
            let merged = merge(
                buckets
                    .iter()
                    .enumerate()
                    .map(|(id, values)| partition(id as u32, values))
                    .collect(),
            );
            assert_eq!(
                merged.count, reference.count,
                "count is exact: {groups} groups, {layout}"
            );
            assert_eq!(
                merged.min, reference.min,
                "min is exact: {groups} groups, {layout}"
            );
            assert_eq!(
                merged.max, reference.max,
                "max is exact: {groups} groups, {layout}"
            );
            let spread = relative_spread(&merged, &reference);
            assert!(
                spread <= DIGEST_QUANTILE_REL_EPSILON,
                "{groups} groups ({layout}) moved a percentile by {spread:e} against the \
                 single-digest reference, beyond the declared tolerance \
                 {DIGEST_QUANTILE_REL_EPSILON:e}"
            );
            worst = worst.max(spread);
        }
    }
    assert!(
        worst > 0.0,
        "different shard topologies are documented as approximately (not bit-identically) \
         equal; zero spread across every topology means this control no longer exercises the \
         digest merge"
    );
}
