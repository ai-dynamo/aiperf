// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual writer-thread stamp-lock ordering proof.

use aiperf_core::clock::SimClock;
use aiperf_core::protocol::runner_v2::{RunOutcomeV2, event::PhaseProgressV2};
use aiperf_core::protocol::runner_v2::{RunTerminalV2, event::RunEventV2};
use aiperf_engine::kernel::event_writer::{EVENT_WRITE_DEADLINE, Sequencer, WriterOutcome, spawn};
use crossbeam_channel::bounded;
use std::collections::BTreeMap as Map;
use std::thread;
use std::{
    io::Write,
    sync::{Arc, Mutex},
    time::Duration,
};

fn dummy_control_result() -> aiperf_core::protocol::runner_v2::event::ControlResultV2 {
    use aiperf_core::protocol::runner_v2::{ControlCommandV2, ControlOutcomeV2};
    aiperf_core::protocol::runner_v2::event::ControlResultV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::ControlResult,
        sequence: 0,
        benchmark_id: "bm-1".to_string(),
        command_id: "cmd-1".to_string(),
        command: ControlCommandV2::Cancel,
        outcome: ControlOutcomeV2::Accepted,
        reason: None,
    }
}

fn progress(phase_index: u32, revision: u64, sequence: u64) -> PhaseProgressV2 {
    PhaseProgressV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::PhaseProgress,
        sequence,
        benchmark_id: "bm-1".to_string(),
        phase_index,
        phase_name: format!("phase-{phase_index}"),
        phase_kind: aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling,
        revision,
        observed_at_ns: 0,
        stats: Default::default(),
    }
}

/// A `Write` sink backed by a shared buffer so the test can inspect
/// exactly what the writer thread produced after joining it.
#[derive(Clone, Default)]
struct SharedBuffer(Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("shared buffer lock").write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn control_result(sequence: u64) -> RunEventV2 {
    RunEventV2::ControlResult(aiperf_core::protocol::runner_v2::event::ControlResultV2 {
        sequence,
        ..dummy_control_result()
    })
}

fn terminal(sequence: u64) -> RunTerminalV2 {
    RunTerminalV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::RunTerminal,
        sequence,
        benchmark_id: Some("bm-1".to_string()),
        outcome: RunOutcomeV2::Succeeded,
        success: true,
        report_path: None,
        summary_observation: None,
        stage: None,
        errors: Vec::new(),
        diagnostic_artifacts: Vec::new(),
        run_metadata: Map::new(),
    }
}

/// The direction the stress test can miss: a coalesced publisher cannot
/// take a sequence while a reliable producer holds the stamp lock, so it
/// is stamped after (and written after) the reliable event.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_coalesced_frame_waits_behind_a_reliable_stamp_in_progress() {
    let buffer = SharedBuffer::default();
    let (handle, join) = spawn(buffer.clone(), SimClock::new(), EVENT_WRITE_DEADLINE);
    let sequencer = Arc::new(Sequencer::new());
    let queue = handle.lock_reliable();
    let (started_tx, started_rx) = bounded::<()>(1);
    let coalesced = {
        let (handle, sequencer) = (handle.clone(), Arc::clone(&sequencer));
        thread::spawn(move || {
            started_tx.send(()).expect("started");
            handle.publish_coalesced_with(&sequencer, |sequence| progress(0, 1, sequence))
        })
    };
    started_rx.recv().expect("publisher started");
    // Give the publisher every chance to stamp first; it cannot.
    thread::sleep(Duration::from_millis(50));
    assert!(
        !handle.has_pending_coalesced_for_probe(),
        "blocked on the stamp lock"
    );
    queue
        .enqueue(control_result(sequencer.next()))
        .expect("queue has room");
    drop(queue);
    assert!(coalesced.join().expect("publisher"));
    let outcome = handle.finish_stamped_for_probe(terminal(sequencer.next()));
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    join.join().expect("writer thread");
    let bytes = buffer.0.lock().expect("buffer").clone();
    let frames: Vec<(String, u64)> = String::from_utf8(bytes)
        .expect("utf-8")
        .lines()
        .map(|line| {
            let frame: serde_json::Value = serde_json::from_str(line).expect("frame");
            (
                frame["event"].as_str().expect("event").to_owned(),
                frame["sequence"].as_u64().expect("sequence"),
            )
        })
        .collect();
    assert_eq!(frames[0], ("control_result".to_owned(), 0), "{frames:?}");
    assert!(
        frames.windows(2).all(|pair| pair[0].1 < pair[1].1),
        "{frames:?}"
    );
}
