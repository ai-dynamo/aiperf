// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual sibling processing through Store composition, wire and root errors.
//!
//! This is an in-process producer/consumer proof, not a Velo or process-launch
//! test. No accumulator is fabricated: the partition is captured at the real
//! scheduled plan's terminal ship boundary, then crosses the production codec.

use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::metrics::{
    ExportContext, MetricsConfig, MetricsStorageMode, NativeReport, Phase, RunOutcome,
};
use aiperf_engine::distributed::{
    ColumnStorePartition, WorkerGroupMessage, controller::probe::merged_report_errors,
    merge_store_partitions,
};
use aiperf_engine::kernel::distributed_hooks::WorkerGroupPartitionPayload;
use serde_json::json;

fn assert_coupled_order(sketch: bool, detail_only: bool) {
    let run = crate::distributed_integration::centralized_error_order_fixture::execute(
        sketch,
        detail_only,
    )
    .expect("real scheduled pipeline and every paired processor must drain");
    assert_eq!(
        run.accepted,
        [2, 0, 1],
        "receipt gates establish B,C,A joins"
    );
    assert_eq!(run.ready.len(), 3);
    for row in &run.ready {
        assert_eq!(row.label, Some(format!("rust-{}", row.worker)));
        assert!(!row.canceled);
        assert_eq!(row.errored, !detail_only);
        assert_eq!(
            row.terminal,
            if detail_only {
                ReplayTerminalStatus::Completed
            } else {
                ReplayTerminalStatus::Failed
            }
        );
    }
    let WorkerGroupPartitionPayload::Store {
        store,
        error_summary,
        gpu_telemetry,
        server_metrics,
        counters,
        epoch_ns: _,
        graph_supplement,
        graph_allocation,
        expected_replay_traces,
        network_rtt_ns,
        probe_rtt_summary,
        spans,
        media_counters,
        phase_lifecycle,
        phase_errors,
        media_distributions,
        branch_stats,
    } = run.payload
    else {
        panic!("compose_sidecars must ship its folded Store, never retained rows");
    };
    assert_eq!(store.sketch().is_some(), sketch);
    assert_eq!(store.ingested_count(), 3);
    assert_eq!(counters.issued, 3);
    assert_eq!(counters.completed, if detail_only { 3 } else { 0 });
    assert_eq!(counters.errored, if detail_only { 0 } else { 3 });
    assert!(graph_supplement.is_none());
    assert!(expected_replay_traces.is_empty());
    assert!(phase_lifecycle.is_some());
    if detail_only {
        // These successful rows have accumulator errors but never enter the
        // separately retained errored-record population/per-phase grouping.
        assert!(phase_errors.as_ref().unwrap().is_empty());
    }
    assert_eq!(
        error_summary.keys().map(|key| key.0).collect::<Vec<_>>(),
        [Some(503), Some(500)]
    );
    assert_eq!(
        error_summary
            .values()
            .map(|entry| entry.count)
            .collect::<Vec<_>>(),
        [2, 1]
    );

    // The scheduled fixture has no graph, so its composed branch field is absent.
    // Install a non-zero witness before using the production Store partition
    // builder: the wire round-trip below must prove carriage, not round-trip None.
    assert_eq!(branch_stats, None);
    let branch_stats = Some(aiperf_core::model::report::report_output::BranchStats {
        children_spawned: 3,
        parents_suspended: 2,
        parents_resumed: 1,
        ..Default::default()
    });

    // The same builders used by WorkerGroupRecordsShipper consume the ACTUAL
    // composed payload. Preserve all its carried fields rather than rebuilding
    // an accumulator whose first-seen ordering would be chosen by this test.
    let partition = ColumnStorePartition::from_store(0, store)
        .with_error_summary(error_summary)
        .with_gpu_telemetry(gpu_telemetry)
        .with_server_metrics(server_metrics)
        .with_network_rtt_ns(network_rtt_ns)
        .with_probe_rtt_summary(probe_rtt_summary)
        .with_spans(spans)
        .with_graph_allocation(graph_allocation)
        .with_media_counters(media_counters)
        .with_phase_lifecycle(phase_lifecycle)
        .with_phase_errors(phase_errors)
        .with_media_distributions(media_distributions)
        .with_branch_stats(branch_stats);
    let message = WorkerGroupMessage::StorePartition(Box::new(partition));
    let bytes = rmp_serde::to_vec(&message).expect("encode worker terminal message");
    let WorkerGroupMessage::StorePartition(partition) =
        rmp_serde::from_slice::<WorkerGroupMessage>(&bytes).expect("decode controller message")
    else {
        panic!("wire changed partition kind");
    };
    assert_eq!(
        partition.branch_stats(),
        branch_stats,
        "non-zero branch counters must survive the composed Store payload and wire codec"
    );
    let config = MetricsConfig {
        storage_mode: if sketch {
            MetricsStorageMode::Sketch { compression: 100.0 }
        } else {
            MetricsStorageMode::Exact
        },
        ..Default::default()
    };
    let merged = merge_store_partitions(config, vec![*partition]).expect("controller Store merge");
    assert_eq!(merged.column_store().ingested_count(), 3);
    let metrics = merged.export_results(&ExportContext::phase(Phase::Profiling));
    let report = NativeReport::from_outcome(
        &metrics,
        &RunOutcome {
            errors: merged_report_errors(&merged),
            ..Default::default()
        },
    );
    let raw = serde_json::to_value(&report).expect("root NativeReport JSON");
    assert_eq!(
        raw["errors"],
        json!([
            {
                "code": 503, "type": "HttpError", "message": "unavailable", "count": 2,
                "cause": "cause B", "cause_chain": ["HttpError", "B"]
            },
            {
                "code": 500, "type": "HttpError", "message": "distinct", "count": 1,
                "cause": "cause C", "cause_chain": ["HttpError", "C"]
            }
        ])
    );
    assert!(!raw["errors"].to_string().contains("cause A"));
}

#[test]
fn exact_paired_errors_keep_coordinator_order_through_store_wire_and_root_json() {
    assert_coupled_order(false, false);
}

#[test]
fn sketch_paired_errors_keep_coordinator_order_through_store_wire_and_root_json() {
    assert_coupled_order(true, false);
}

#[test]
fn exact_detail_only_errors_keep_coordinator_order_through_store_wire_and_root_json() {
    assert_coupled_order(false, true);
}

#[test]
fn sketch_detail_only_errors_keep_coordinator_order_through_store_wire_and_root_json() {
    assert_coupled_order(true, true);
}
