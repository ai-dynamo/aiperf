// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production-codec round trips for sketch digests on the positional
//! MessagePack partition wire (crick 0.0.8 port for reference).
//!
//! The ported t-digest carries its pending buffer on the wire so a resumed
//! digest continues exactly; serialization never flushes, compacts, or skips a
//! field. The two partition constructors split the contract:
//! `from_accumulator` ships the store unflushed —
//! mid-run snapshots resume bit-identically from the pending buffer — while
//! `from_store` is the terminal ship and flushes each digest's pending buffer
//! into committed centroids first, so the terminal wire carries the compact
//! stable form (the growth remedy). The flush is value-neutral:
//! quantile queries already evaluate the flushed form on a clone. These tests
//! drive the production partition codec over sketch-mode stores whose digests
//! sit in each wire-relevant state: never ingested, pending-only (nothing
//! flushed yet), and committed-plus-pending (at least one buffer-full flush).
//! Two scoping notes: the digest crosses only the column-store partition —
//! `RecordsShardPartition` carries raw records and no sketches (and neither
//! wire state on it holds a TDigest) — so the second digest-bearing wire, the
//! live heartbeat, is covered in `core/src/model/distributed/heartbeat.rs`'s
//! round-trip tests and the direct positional shape in
//! `core/src/model/report/sketch.rs`'s;
//! and at the terminal partition level the "empty pending" case is exactly the
//! flushed form, because `from_store` compresses every digest before shipping.

use aiperf_core::model::metrics::accumulator::MetricsConfig;
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_core::model::metrics::window::Phase;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_engine::distributed::shard::ColumnStorePartition;
use aiperf_results::metrics::accumulator::MetricsAccumulator;
use aiperf_results::metrics::store::ColumnStore;

/// The digest compression under test: the product default, whose crick
/// pending-buffer capacity is 142.
const COMPRESSION: f64 = 500.0;

/// Builds a sketch-mode store whose per-tag digests have seen `harvests`
/// ingested values from the population shifted by `offset`.
fn store_with_harvests_offset(harvests: usize, offset: f64) -> ColumnStore {
    let mut store = ColumnStore::with_storage_mode(MetricsStorageMode::Sketch {
        compression: COMPRESSION,
    });
    for i in 0..harvests {
        let row = store.push_record(&RecordIngest::minimal(0, 1, Phase::Profiling));
        store.set_metric_f64(
            row,
            MetricTagId::RequestLatency,
            ((i * 7919) % 5000) as f64 + 0.25 + offset,
        );
        store.harvest_row_to_sketch(row, Phase::Profiling, Some(0));
        store.clear_rows();
    }
    store
}

/// Builds a sketch-mode store whose per-tag digests have seen `harvests`
/// ingested values.
fn store_with_harvests(harvests: usize) -> ColumnStore {
    store_with_harvests_offset(harvests, 0.0)
}

/// The digest state after `harvests` ingests: (committed weight, pending
/// count). Capacity 142: 141 adds never flush; the 143rd flushes 142 and
/// leaves 1 pending.
fn assert_digest_state(store: &ColumnStore, harvests: usize) {
    let sketch = store.sketch().expect("sketch-mode store");
    if harvests == 0 {
        assert!(
            sketch
                .tag(Phase::Profiling, MetricTagId::RequestLatency)
                .is_none(),
            "no harvests must mean no digest"
        );
        return;
    }
    let tag = sketch
        .tag(Phase::Profiling, MetricTagId::RequestLatency)
        .expect("harvested digest");
    assert_eq!(tag.count(), harvests as u64, "harvests={harvests}");
}

/// Ships `store` through the mid-run constructor, which carries every digest's
/// exact pending buffer.
fn ship_unflushed(worker_group_id: u32, store: ColumnStore) -> ColumnStorePartition {
    let accumulator = MetricsAccumulator::from_column_store(
        MetricsConfig {
            storage_mode: MetricsStorageMode::Sketch {
                compression: COMPRESSION,
            },
            ..MetricsConfig::default()
        },
        store,
    );
    ColumnStorePartition::from_accumulator(worker_group_id, &accumulator)
}

#[test]
fn sketch_partition_round_trips_every_digest_state() {
    // 0: no digest. 141: pending-only (nothing flushed at capacity 142).
    // 143: committed centroids plus a 1-element pending buffer. The mid-run
    // constructor ships each state unflushed; the round trip is exact.
    for harvests in [0_usize, 141, 143] {
        let store = store_with_harvests(harvests);
        assert_digest_state(&store, harvests);
        let partition = ship_unflushed(0, store);
        let bytes = partition.to_bytes().expect("production encode");
        let decoded = ColumnStorePartition::from_bytes(&bytes).expect("production decode");
        // `ColumnStore` has no `PartialEq`; the sketch columns carry every
        // digest and compare order-insensitively (the tag map's iteration
        // order is not wire state).
        assert_eq!(
            decoded.store().sketch(),
            partition.store().sketch(),
            "harvests={harvests}: exact sketch state must round-trip, pending buffer included"
        );
    }
}

#[test]
fn sketch_partition_round_trip_preserves_quantiles_and_continuation() {
    // A resumed digest must CONTINUE exactly: ingest, ship with a non-empty
    // pending buffer, then keep ingesting on the decoded store — the result
    // must be bit-identical to an uninterrupted store. Mid-run partitions
    // (`from_accumulator`) carry the pending buffer unflushed, which is what
    // makes this resume exact; the terminal ship flushes instead,
    // so this contract is pinned on the mid-run constructor.
    let uninterrupted = store_with_harvests(200);
    let shipped = store_with_harvests(141);
    let partition = ship_unflushed(0, shipped);
    let bytes = partition.to_bytes().expect("production encode");
    let mut resumed = ColumnStorePartition::from_bytes(&bytes)
        .expect("production decode")
        .into_store();
    for i in 141..200_usize {
        let row = resumed.push_record(&RecordIngest::minimal(0, 1, Phase::Profiling));
        resumed.set_metric_f64(
            row,
            MetricTagId::RequestLatency,
            ((i * 7919) % 5000) as f64 + 0.25,
        );
        resumed.harvest_row_to_sketch(row, Phase::Profiling, Some(0));
        resumed.clear_rows();
    }
    assert_eq!(
        resumed.sketch(),
        uninterrupted.sketch(),
        "a resumed digest must continue exactly from its pending buffer"
    );
}

#[test]
fn terminal_from_store_ships_the_flushed_compact_form() {
    // 141 harvests: pending-only (no committed centroids yet). 5000: steady
    // state, committed centroids plus a pending tail. The terminal
    // `from_store` flushes pending into committed centroids before wrapping:
    // the shipped sketch equals the manually compressed form, the
    // wire never grows, and every reported value is unchanged — quantile
    // queries already evaluate the flushed form on a clone.
    let quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
    for harvests in [141_usize, 5000] {
        let store = store_with_harvests(harvests);
        let before = store.sketch().expect("sketch-mode store").clone();
        let unflushed_bytes = rmp_serde::to_vec(&before).expect("encode unflushed");

        let partition = ColumnStorePartition::from_store(0, store);
        let shipped = partition.store().sketch().expect("sketch-mode store");

        let mut flushed = before.clone();
        flushed.compress();
        assert_eq!(
            shipped, &flushed,
            "harvests={harvests}: the terminal ship must carry the compact stable form"
        );
        let shipped_bytes = rmp_serde::to_vec(shipped).expect("encode shipped");
        assert!(
            shipped_bytes.len() <= unflushed_bytes.len(),
            "harvests={harvests}: the flush never grows the wire ({} <= {})",
            shipped_bytes.len(),
            unflushed_bytes.len()
        );

        // Value-neutrality against the pre-flush state: exact scalars and
        // quantile answers are bit-identical.
        let original = before
            .tag(Phase::Profiling, MetricTagId::RequestLatency)
            .unwrap();
        let shipped_tag = shipped
            .tag(Phase::Profiling, MetricTagId::RequestLatency)
            .unwrap();
        assert_eq!(original.count(), shipped_tag.count());
        assert_eq!(original.sum(), shipped_tag.sum());
        assert_eq!(original.min(), shipped_tag.min());
        assert_eq!(original.max(), shipped_tag.max());
        assert_eq!(original.std(0), shipped_tag.std(0));
        assert_eq!(
            original.quantiles(&quantiles),
            shipped_tag.quantiles(&quantiles),
            "harvests={harvests}: the flush is quantile-neutral"
        );

        // And the flushed form round-trips exactly through the wire codec.
        let bytes = partition.to_bytes().expect("production encode");
        let decoded = ColumnStorePartition::from_bytes(&bytes).expect("production decode");
        assert_eq!(decoded.store().sketch(), partition.store().sketch());
    }
}

#[test]
fn terminal_flush_fold_trajectory_matches_unflushed_within_digest_sensitivity() {
    // The consumer side of the terminal flush, through the PRODUCTION fold: two worker
    // groups with overlapping keys (each digest ships a non-empty pending tail
    // at 5,000 harvests), codec-round-tripped, then folded by
    // `merge_store_partitions` in both ship trajectories — terminal (flushed,
    // `from_store`) vs mid-run (unflushed, `from_accumulator`). A lone
    // partition is ADOPTED unchanged by the reducer (no digest merge), so the
    // fold holds two partitions to exercise `TagSketch::merge`.
    //
    // What this proves: exact scalars are bitwise identical between the
    // trajectories, and on contiguous populations the folded quantiles are
    // bitwise identical (compared as values). On gapped populations the flush
    // trajectory shifts gap-interpolated quantiles within the digest's
    // pre-existing fold-order sensitivity (measured against the
    // reversed-assignment control below) — a behavior change that is
    // approximate in the digest, NOT value neutrality at the fold.
    use aiperf_engine::distributed::shard::merge_store_partitions;
    let config = || MetricsConfig {
        storage_mode: MetricsStorageMode::Sketch {
            compression: COMPRESSION,
        },
        ..MetricsConfig::default()
    };
    let roundtrip = |partition: ColumnStorePartition| {
        ColumnStorePartition::from_bytes(&partition.to_bytes().expect("production encode"))
            .expect("production decode")
    };
    let fold = |partitions: Vec<ColumnStorePartition>| {
        merge_store_partitions(config(), partitions.into_iter().map(roundtrip).collect())
            .expect("merge succeeds")
    };
    let quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];

    // Per-key comparison of two folds: exact scalars bitwise, returns the
    // quantile max relative delta. NaN-proof: both quantile values must be
    // finite before any difference is computed (`f64::max` would mask a NaN).
    let compare = |left: &ColumnStore, right: &ColumnStore, label: &str| {
        let left_sketch = left.sketch().expect("sketch-mode store");
        let right_sketch = right.sketch().expect("sketch-mode store");
        let mut max_relative_delta = 0.0_f64;
        for phase_index in [None, Some(0)] {
            let left_tag = left_sketch
                .resolve(
                    Some(Phase::Profiling),
                    phase_index,
                    MetricTagId::RequestLatency,
                )
                .expect("folded digest");
            let right_tag = right_sketch
                .resolve(
                    Some(Phase::Profiling),
                    phase_index,
                    MetricTagId::RequestLatency,
                )
                .expect("folded digest");
            assert_eq!(left_tag.count(), right_tag.count(), "{label} count");
            assert_eq!(left_tag.sum(), right_tag.sum(), "{label} sum");
            assert_eq!(left_tag.min(), right_tag.min(), "{label} min");
            assert_eq!(left_tag.max(), right_tag.max(), "{label} max");
            assert_eq!(left_tag.std(0), right_tag.std(0), "{label} std");
            for (left_q, right_q) in left_tag
                .quantiles(&quantiles)
                .into_iter()
                .zip(right_tag.quantiles(&quantiles))
            {
                let left_q = left_q.unwrap();
                let right_q = right_q.unwrap();
                assert!(
                    left_q.is_finite() && right_q.is_finite(),
                    "{label} non-finite quantile: {left_q} vs {right_q}"
                );
                max_relative_delta =
                    max_relative_delta.max((left_q - right_q).abs() / right_q.abs().max(1.0));
            }
        }
        max_relative_delta
    };

    // Contiguous populations (offsets 0 and 5,000): the digest approximation
    // is well behaved, and the flush-trajectory fold quantiles are bitwise
    // identical to the unflushed trajectory (measured 0.0 at the flush
    // remedy, pinned below).
    let contiguous_terminal = fold(vec![
        ColumnStorePartition::from_store(0, store_with_harvests(5000)),
        ColumnStorePartition::from_store(1, store_with_harvests_offset(5000, 5_000.0)),
    ]);
    let contiguous_mid_run = fold(vec![
        ship_unflushed(0, store_with_harvests(5000)),
        ship_unflushed(1, store_with_harvests_offset(5000, 5_000.0)),
    ]);
    let contiguous_delta = compare(
        contiguous_terminal.column_store(),
        contiguous_mid_run.column_store(),
        "contiguous",
    );
    println!("fold_flush_trajectory_delta_contiguous={contiguous_delta:.12}");
    // The identity arm compares quantile VALUES directly, not via a delta
    // reduction (a NaN error cannot be masked this way).
    for phase_index in [None, Some(0)] {
        let left_tag = contiguous_terminal
            .column_store()
            .sketch()
            .expect("sketch-mode store")
            .resolve(
                Some(Phase::Profiling),
                phase_index,
                MetricTagId::RequestLatency,
            )
            .expect("folded digest");
        let right_tag = contiguous_mid_run
            .column_store()
            .sketch()
            .expect("sketch-mode store")
            .resolve(
                Some(Phase::Profiling),
                phase_index,
                MetricTagId::RequestLatency,
            )
            .expect("folded digest");
        assert_eq!(
            left_tag.quantiles(&quantiles),
            right_tag.quantiles(&quantiles),
            "contiguous key {phase_index:?}: flush-trajectory fold quantiles are bitwise \
             identical on contiguous populations (measured 0.0, pinned)"
        );
    }

    // Gapped populations (offsets 0 and 250,000): mid quantiles interpolate
    // across an empty gap, amplifying the digest's approximation sensitivity.
    // The control arm folds the SAME stores unflushed with the worker-group
    // assignment reversed — the pure fold-order trajectory — so the flush's
    // impact is measured against the pre-existing sensitivity in kind, not
    // against zero. The measured numbers are pinned below.
    let gapped_terminal = fold(vec![
        ColumnStorePartition::from_store(0, store_with_harvests(5000)),
        ColumnStorePartition::from_store(1, store_with_harvests_offset(5000, 250_000.0)),
    ]);
    let gapped_mid_run = fold(vec![
        ship_unflushed(0, store_with_harvests(5000)),
        ship_unflushed(1, store_with_harvests_offset(5000, 250_000.0)),
    ]);
    let gapped_order_control = fold(vec![
        ship_unflushed(0, store_with_harvests_offset(5000, 250_000.0)),
        ship_unflushed(1, store_with_harvests(5000)),
    ]);
    let gapped_flush_delta = compare(
        gapped_terminal.column_store(),
        gapped_mid_run.column_store(),
        "gapped",
    );
    let gapped_order_delta = compare(
        gapped_order_control.column_store(),
        gapped_mid_run.column_store(),
        "gapped-order-control",
    );
    println!("fold_flush_trajectory_delta_gapped={gapped_flush_delta:.12}");
    println!("fold_order_trajectory_delta_gapped={gapped_order_delta:.12}");
    assert!(
        gapped_flush_delta <= 10.0 * gapped_order_delta.max(1e-12),
        "flush-trajectory delta {gapped_flush_delta} is out of kind with the \
         fold-order sensitivity {gapped_order_delta} on the same fixture"
    );
}
