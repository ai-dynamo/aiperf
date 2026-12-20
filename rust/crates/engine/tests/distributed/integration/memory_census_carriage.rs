// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Distributed carriage of the retained-structure census
//! (`memory_inventory`) on the worker-group live plane.
//!
//! A worker group's [`WorkerGroupLiveSnapshotV2`] may carry its engine's
//! newest completed census (`memory`); the controller re-publishes each
//! group's census verbatim under that group's identity
//! (`worker_group_id`), never merged or summed across groups. These
//! witnesses pin the strict wire shape, the distributed frame budget, and
//! the absence semantics at the public DTO boundary; per-group
//! re-publication behavior itself is witnessed in
//! `controller_presentation.rs`'s unit tests.

use aiperf_core::model::distributed::heartbeat::{
    HeartbeatCounters, HeartbeatSaturation, MetricsHeartbeat,
};
use aiperf_core::protocol::runner_v2::RunEventKindV2;
use aiperf_core::protocol::runner_v2::event::{
    MemoryInventoryClassV2, MemoryInventoryCoverageV2, MemoryInventoryPointV2, MemoryInventoryV2,
};
use aiperf_engine::distributed::worker_group::live::{
    MAX_DISTRIBUTED_LIVE_FRAME_BYTES, MergeableAccumulatorV2, WorkerGroupLiveSnapshotV2,
};

fn heartbeat() -> MetricsHeartbeat {
    MetricsHeartbeat {
        observed_at_ns: 0,
        counters: HeartbeatCounters::default(),
        saturation: HeartbeatSaturation {
            in_flight: 0,
            concurrency_limit: 1,
        },
        ttft_ms: aiperf_core::model::report::sketch::TDigest::new(),
        itl_ms: aiperf_core::model::report::sketch::TDigest::new(),
        latency_ms: aiperf_core::model::report::sketch::TDigest::new(),
    }
}

fn snapshot(worker_group_id: u32, memory: Option<MemoryInventoryV2>) -> WorkerGroupLiveSnapshotV2 {
    WorkerGroupLiveSnapshotV2 {
        protocol_version: 2,
        benchmark_id: "bm-1".to_owned(),
        worker_group_id,
        revision: 7,
        observed_at_ns: 0,
        phases: Vec::new(),
        accumulator: MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat: heartbeat(),
        },
        health: None,
        gpus: Vec::new(),
        stream_chunks_received: None,
        records_folded: None,
        memory,
    }
}

fn census(revision: u64, workers: u32) -> MemoryInventoryV2 {
    MemoryInventoryV2 {
        protocol_version: 2,
        event: RunEventKindV2::MemoryInventory,
        sequence: 0,
        benchmark_id: "bm-1".to_owned(),
        worker_group_id: None,
        revision,
        observed_at_ns: 1_700_000_020_000_000_000,
        point: MemoryInventoryPointV2::Admission,
        coverage: MemoryInventoryCoverageV2 {
            classes_present: vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
                MemoryInventoryClassV2::WorkerStatics,
            ],
            classes_absent: vec![
                MemoryInventoryClassV2::Pins,
                MemoryInventoryClassV2::ActiveSinks,
            ],
            workers_expected: workers,
            workers_observed: workers,
            workers_unavailable: Vec::new(),
            residency_note: Some(
                "owned-tree residency unavailable: sampled current engine process only".to_owned(),
            ),
        },
        scopes: Vec::new(),
        omitted_scopes: 0,
    }
}

/// A snapshot frame from before the field existed decodes with no census;
/// no census never encodes as a fabricated empty one. A carried census
/// round-trips whole through the strict frame, and the strict envelope
/// still rejects unknown fields.
#[test]
fn snapshot_frame_round_trips_with_and_without_a_carried_census() {
    let without: WorkerGroupLiveSnapshotV2 =
        serde_json::from_value(serde_json::to_value(snapshot(1, None)).unwrap()).unwrap();
    assert_eq!(without.memory, None);
    let encoded = serde_json::to_value(&without).unwrap();
    assert!(encoded.get("memory").is_none());

    let carried = snapshot(1, Some(census(3, 1)));
    let decoded: WorkerGroupLiveSnapshotV2 =
        serde_json::from_value(serde_json::to_value(&carried).unwrap()).unwrap();
    assert_eq!(decoded, carried);
    // The producer's own census never asserts a controller identity.
    assert_eq!(decoded.memory.as_ref().unwrap().worker_group_id, None);

    let mut corrupted = serde_json::to_value(&carried).unwrap();
    corrupted
        .as_object_mut()
        .unwrap()
        .insert("unexpected".to_owned(), serde_json::Value::Bool(true));
    assert!(serde_json::from_value::<WorkerGroupLiveSnapshotV2>(corrupted).is_err());
}

/// A census clipped to the protocol-v2 event frame budget rides the bounded
/// distributed live frame alongside phases and the accumulator.
#[test]
fn fitted_census_rides_the_distributed_frame_budget() {
    let mut wide = census(0, 1);
    // Enough rows that the census exceeds the event frame budget and the
    // producer-side clip engages (each row is ~130 bytes on the wire).
    let components = (0..16384)
        .map(
            |index| aiperf_core::host_probe::memory_footprint::MemoryComponent {
                name: format!("component.{index}"),
                element_bytes: 8,
                elements: 1,
                capacity: 1,
                live_bytes: 8,
                accounted_bytes: 8,
                basis: aiperf_core::host_probe::memory_footprint::MemoryBasis::RequestedCapacity,
            },
        )
        .collect();
    wide.scopes.push(
        aiperf_core::host_probe::memory_footprint::MemorySnapshotDiagnostic {
            scope: aiperf_core::host_probe::memory_footprint::MemorySnapshotScope::Root,
            sampled_at_unix_ns: 1_700_000_020_000_000_000,
            footprint: Some(aiperf_core::host_probe::memory_footprint::MemoryFootprint {
                accounted_bytes: Some(16384 * 8),
                components,
                untracked_owners: Vec::new(),
                shared_objects: 0,
                overflowed: false,
                allocator_overhead_included: false,
                diagnostic_allocations_included: false,
            }),
            process: None,
            omitted_components: 0,
        },
    );
    assert!(wide.fit_to_frame(), "the producer-side clip must converge");

    let frame = serde_json::to_vec(&snapshot(0, Some(wide))).unwrap();
    assert!(
        frame.len() < MAX_DISTRIBUTED_LIVE_FRAME_BYTES,
        "a frame-budgeted census plus the live snapshot must fit the distributed frame"
    );
    let decoded: WorkerGroupLiveSnapshotV2 = serde_json::from_slice(&frame).unwrap();
    assert!(decoded.memory.as_ref().unwrap().scopes[0].omitted_components > 0);
}
