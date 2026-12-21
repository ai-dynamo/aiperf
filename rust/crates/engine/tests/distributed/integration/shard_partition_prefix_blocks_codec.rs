// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production-codec round trips for prefix-cache block totals on the
//! positional MessagePack partition wire.
//!
//! The worker-group partitions encode positionally (`rmp_serde::to_vec` /
//! `from_slice`), so every field on the carried structs must always encode:
//! a skipped earlier field shifts later fields onto earlier positions, which
//! loses the whole partition (type mismatch) or silently misattributes phases.
//! These tests drive the production codec with blocks-carrying supplements —
//! the shapes the graph executor emits once a trace replay carries loader
//! prefix-cache metadata.

use std::collections::BTreeSet;

use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_engine::distributed::shard::{ColumnStorePartition, RecordsShardPartition};
use aiperf_results::metrics::store::ColumnStore;
use aiperf_workloads::graph::supplement::{
    GraphWorkerGroupSupplement, PlannedReplayTraceInstance, PrefixCacheBlocks,
    PrefixCachePhaseBlocks, TraceTerminalSupplement,
};

/// A recorded-replay terminal fact as `graph_execution.rs` builds it: planned
/// identity set, no terminal outputs, no dynamic-control receipts.
fn trace(blocks: Option<PrefixCacheBlocks>) -> TraceTerminalSupplement {
    let trace = TraceTerminalSupplement::new(
        "run".into(),
        "trajectory".into(),
        "trace".into(),
        0,
        "recorded_replay",
    )
    .with_planned_identity(PlannedReplayTraceInstance::new(0, "trajectory", "trace"));
    match blocks {
        Some(blocks) => trace.with_prefix_cache_blocks(blocks),
        None => trace,
    }
}

fn supplement(blocks: Option<PrefixCacheBlocks>) -> GraphWorkerGroupSupplement {
    GraphWorkerGroupSupplement::new(0, vec![trace(blocks)], BTreeSet::new())
}

fn received_blocks(
    partition_graph_supplement: Option<&GraphWorkerGroupSupplement>,
) -> Option<PrefixCacheBlocks> {
    partition_graph_supplement.map(|supplement| supplement.traces[0].prefix_cache_blocks)?
}

#[test]
fn records_partition_without_prefix_blocks_round_trips() {
    let sent = supplement(None);
    let partition = RecordsShardPartition::new(0, Vec::new()).with_graph_supplement(sent.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(decoded.graph_supplement(), Some(&sent));
}

#[test]
fn records_partition_with_profiling_prefix_blocks_round_trips() {
    let blocks = PrefixCacheBlocks::new().with_profiling(PrefixCachePhaseBlocks::new(9, 17));
    let partition =
        RecordsShardPartition::new(0, Vec::new()).with_graph_supplement(supplement(Some(blocks)));
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(
        received_blocks(decoded.graph_supplement()),
        Some(blocks),
        "profiling blocks must decode as profiling, not shift into warmup"
    );
}

#[test]
fn records_partition_with_warmup_only_prefix_blocks_round_trips() {
    let blocks = PrefixCacheBlocks::new().with_warmup(PrefixCachePhaseBlocks::new(1, 10));
    let partition =
        RecordsShardPartition::new(0, Vec::new()).with_graph_supplement(supplement(Some(blocks)));
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(received_blocks(decoded.graph_supplement()), Some(blocks));
}

#[test]
fn records_partition_with_both_phase_prefix_blocks_round_trips() {
    let blocks = PrefixCacheBlocks::new()
        .with_warmup(PrefixCachePhaseBlocks::new(1, 10))
        .with_profiling(PrefixCachePhaseBlocks::new(9, 17));
    let partition =
        RecordsShardPartition::new(0, Vec::new()).with_graph_supplement(supplement(Some(blocks)));
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = RecordsShardPartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(received_blocks(decoded.graph_supplement()), Some(blocks));
}

#[test]
fn column_store_partition_with_prefix_blocks_round_trips() {
    let blocks = PrefixCacheBlocks::new()
        .with_warmup(PrefixCachePhaseBlocks::new(1, 10))
        .with_profiling(PrefixCachePhaseBlocks::new(9, 17));
    let partition = ColumnStorePartition::from_store(
        0,
        ColumnStore::with_storage_mode(MetricsStorageMode::Exact),
    )
    .with_graph_supplement(supplement(Some(blocks)));
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = ColumnStorePartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(received_blocks(decoded.graph_supplement()), Some(blocks));
}

#[test]
fn column_store_partition_without_prefix_blocks_round_trips() {
    let sent = supplement(None);
    let partition = ColumnStorePartition::from_store(
        0,
        ColumnStore::with_storage_mode(MetricsStorageMode::Exact),
    )
    .with_graph_supplement(sent.clone());
    let bytes = partition.to_bytes().expect("production encode");
    let decoded = ColumnStorePartition::from_bytes(&bytes).expect("production decode");
    assert_eq!(decoded.graph_supplement(), Some(&sent));
}

#[test]
fn prefix_cache_blocks_profiling_only_positional_round_trip() {
    // With `warmup` absent, `profiling` must still encode in its own slot
    // rather than shifting into warmup's and decoding as
    // warmup=Some(9/17), profiling=None.
    let blocks = PrefixCacheBlocks::new().with_profiling(PrefixCachePhaseBlocks::new(9, 17));
    let bytes = rmp_serde::to_vec(&blocks).expect("positional encode");
    let decoded: PrefixCacheBlocks = rmp_serde::from_slice(&bytes).expect("positional decode");
    assert_eq!(decoded, blocks);
}

#[test]
fn prefix_cache_blocks_warmup_only_positional_round_trip() {
    let blocks = PrefixCacheBlocks::new().with_warmup(PrefixCachePhaseBlocks::new(1, 10));
    let bytes = rmp_serde::to_vec(&blocks).expect("positional encode");
    let decoded: PrefixCacheBlocks = rmp_serde::from_slice(&bytes).expect("positional decode");
    assert_eq!(decoded, blocks);
}
