// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Coordinated positional terminal custody across both retention shapes.

use aiperf_core::model::metrics::accuracy::AccuracyPartition;
use aiperf_engine::distributed::{ColumnStorePartition, RecordsShardPartition};
use aiperf_results::metrics::accumulator::MetricsAccumulator;
use aiperf_workloads::graph::placement::PreparedGraphAllocation;

fn accuracy() -> AccuracyPartition {
    serde_json::from_value(serde_json::json!({
        "records": [], "export_records": null, "tasks": [], "run_origin_utc_ns": null,
        "evaluator": {
            "protocol": 1, "worker_version": "test", "python_version": "test",
            "python_executable": "python", "packages": {}, "worker_source_sha256": "test",
            "dependency_lock_sha256": null, "container_digest": null,
            "benchmark": "fixture", "grader": "fixture", "dataset": {"provider": "fixture"}
        }
    }))
    .unwrap()
}

#[test]
fn records_and_store_allocation_survive_positional_roundtrip_with_accuracy() {
    for allocation in [None, Some(PreparedGraphAllocation::new(2).unwrap())] {
        for graded in [false, true] {
            let records = RecordsShardPartition::new(7, vec![])
                .with_graph_allocation(allocation)
                .with_accuracy(graded.then(accuracy));
            let bytes = rmp_serde::to_vec(&records).unwrap();
            let records: RecordsShardPartition = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(records.worker_group_id(), 7);
            assert_eq!(records.graph_allocation(), allocation);
            assert_eq!(records.accuracy().is_some(), graded);
            let store = ColumnStorePartition::from_accumulator(7, &MetricsAccumulator::new())
                .with_graph_allocation(allocation)
                .with_accuracy(graded.then(accuracy));
            let bytes = rmp_serde::to_vec(&store).unwrap();
            let store: ColumnStorePartition = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(store.worker_group_id(), 7);
            assert_eq!(store.graph_allocation(), allocation);
            assert_eq!(store.accuracy().is_some(), graded);
        }
    }
}

#[test]
fn malformed_graph_allocation_fails_decode_in_both_terminal_arms() {
    for (allocation, expected) in [
        (serde_json::json!(2), Some(Some(2_u32))),
        (serde_json::json!(null), Some(None)),
        (serde_json::json!(0), None),
        (serde_json::json!(-1), None),
        (serde_json::json!(4294967296_u64), None),
        (serde_json::json!("2"), None),
    ] {
        let mut records = serde_json::to_value(RecordsShardPartition::new(0, vec![])).unwrap();
        records["graph_allocation"] = allocation.clone();
        let records =
            rmp_serde::from_slice::<RecordsShardPartition>(&rmp_serde::to_vec(&records).unwrap());
        if let Some(expected) = expected {
            assert_eq!(
                records
                    .expect("known-good records allocation map")
                    .graph_allocation()
                    .map(|allocation| allocation.width()),
                expected
            );
        } else {
            assert!(records.is_err(), "invalid allocation {allocation}");
        }
        let mut store = serde_json::to_value(ColumnStorePartition::from_accumulator(
            0,
            &MetricsAccumulator::new(),
        ))
        .unwrap();
        store["graph_allocation"] = allocation.clone();
        let store =
            rmp_serde::from_slice::<ColumnStorePartition>(&rmp_serde::to_vec(&store).unwrap());
        if let Some(expected) = expected {
            assert_eq!(
                store
                    .expect("known-good store allocation map")
                    .graph_allocation()
                    .map(|allocation| allocation.width()),
                expected
            );
        } else {
            assert!(store.is_err(), "invalid allocation {allocation}");
        }
    }
}
