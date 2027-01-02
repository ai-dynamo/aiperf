// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Census retry across a failed writer and an explicitly supplied replacement.

use aiperf_core::model::distributed::heartbeat::{
    HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation,
};
use aiperf_core::protocol::runner_v2::event::RunEventV2;
use aiperf_core::protocol::runner_v2::{PhaseLifecycleStateV2, RunEventKindV2};
use aiperf_engine::distributed::controller::ControllerLiveMerger;
use aiperf_engine::distributed::controller_presentation_probe::Presentation as ControllerPresentation;
use aiperf_engine::distributed::worker_group::live::WorkerGroupPhaseStateV2;
use aiperf_engine::kernel::event_writer::Sequencer;

#[derive(Clone, Default)]
struct Frames(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for Frames {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn group(
    worker_group_id: u32,
    state: PhaseLifecycleStateV2,
    failed: u64,
) -> aiperf_engine::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 {
    let mut accumulator = HeartbeatAccumulator::new();
    accumulator.observe(Some(10.0), [1.0], Some(20.0));
    aiperf_engine::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 {
        protocol_version: 2,
        benchmark_id: "bm-dist".to_owned(),
        worker_group_id,
        revision: 1,
        observed_at_ns: 0,
        phases: vec![WorkerGroupPhaseStateV2 {
            phase_index: 0,
            phase_name: "profiling".to_owned(),
            phase_kind: aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling,
            revision: 0,
            state,
            observed_at_ns: 0,
            completion_reason: None,
            progress: None,
        }],
        accumulator: aiperf_engine::distributed::worker_group::live::MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat: accumulator.snapshot(
                0,
                HeartbeatCounters {
                    issued: 10,
                    completed: 4,
                    errored: failed,
                },
                HeartbeatSaturation::default(),
            ),
        },
        health: None,
        gpus: Vec::new(),
        stream_chunks_received: None,
        records_folded: None,
        memory: None,
    }
}

fn frames_of(frames: &Frames) -> Vec<serde_json::Value> {
    let raw = frames.0.lock().unwrap();
    std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn failed_memory_census_enqueue_is_retried_with_a_replacement_writer() {
    use aiperf_core::protocol::runner_v2::event::{
        MemoryInventoryClassV2, MemoryInventoryCoverageV2, MemoryInventoryPointV2,
        MemoryInventoryV2,
    };
    use aiperf_engine::kernel::event_writer::WriterOutcome;

    let census = |revision: u64, benchmark_id: &str| MemoryInventoryV2 {
        protocol_version: 2,
        event: RunEventKindV2::MemoryInventory,
        sequence: 0,
        benchmark_id: benchmark_id.to_owned(),
        worker_group_id: None,
        revision,
        observed_at_ns: 1_700_000_020_000_000_000,
        point: MemoryInventoryPointV2::Admission,
        coverage: MemoryInventoryCoverageV2 {
            classes_present: vec![MemoryInventoryClassV2::PlansArenas],
            classes_absent: vec![MemoryInventoryClassV2::ActiveSinks],
            workers_expected: 1,
            workers_observed: 1,
            workers_unavailable: Vec::new(),
            residency_note: None,
        },
        scopes: Vec::new(),
        omitted_scopes: 0,
    };

    struct Broken;
    impl std::io::Write for Broken {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "fixture pipe closed",
            ))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (failed_events, failed_join) = aiperf_engine::kernel::event_writer::spawn(
        Broken,
        aiperf_core::clock::SimClock::new(),
        aiperf_engine::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let sequencer = Sequencer::new();
    failed_events
        .enqueue_reliable_with(&sequencer, |sequence| {
            RunEventV2::MemoryInventory(MemoryInventoryV2 {
                sequence,
                ..census(0, "bm-primer")
            })
        })
        .expect("primer queues before the writer fails");
    failed_join.join().expect("failed writer exits");
    // Joining proves the receiver is gone. Do not finish this handle: closing
    // its terminal would intentionally turn later enqueue attempts into no-ops.
    assert!(matches!(
        failed_events.enqueue_reliable_with(&sequencer, |sequence| {
            RunEventV2::MemoryInventory(MemoryInventoryV2 {
                sequence,
                ..census(0, "bm-probe")
            })
        }),
        Err(WriterOutcome::Io(_))
    ));

    let mut merger = ControllerLiveMerger::new("bm-dist", 1);
    let mut presentation = ControllerPresentation::new(None);
    let mut with_census = group(0, PhaseLifecycleStateV2::Started, 0);
    with_census.memory = Some(census(0, "bm-dist"));
    assert!(merger.ingest(with_census, 5));
    presentation.on_tick(&merger, &failed_events, &sequencer, 10, i64::MAX);
    assert!(!presentation.has_forwarded_memory(0));

    let frames = Frames::default();
    let (events, join) = aiperf_engine::kernel::event_writer::spawn(
        frames.clone(),
        aiperf_core::clock::SimClock::new(),
        aiperf_engine::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    // Explicit replacement, not automatic recovery of the failed writer.
    // Failed enqueues may consume sequence numbers; density is not required.
    presentation.on_tick(&merger, &events, &sequencer, 20, i64::MAX);
    assert!(presentation.has_forwarded_memory(0));
    presentation.on_tick(&merger, &events, &sequencer, 30, i64::MAX);
    drop(events);
    join.join().unwrap();
    let frames = frames_of(&frames);
    let censuses: Vec<&serde_json::Value> = frames
        .iter()
        .filter(|frame| frame["event"] == "memory_inventory" && frame["benchmark_id"] == "bm-dist")
        .collect();
    assert_eq!(
        censuses.len(),
        1,
        "replacement retries once without duplication"
    );
    assert_eq!(censuses[0]["worker_group_id"], 0);
    assert_eq!(censuses[0]["revision"], 0);
}
