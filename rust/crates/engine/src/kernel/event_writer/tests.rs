// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use aiperf_core::protocol::runner_v2::event::{SnapshotCoverageV2, SnapshotScopeV2};
use std::collections::BTreeMap;

fn snapshot(revision: u64) -> MetricsSnapshotV2 {
    MetricsSnapshotV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::MetricsSnapshot,
        sequence: 0,
        benchmark_id: "bm-1".to_string(),
        scope: SnapshotScopeV2::Run,
        revision,
        observed_at_ns: 0,
        coverage: SnapshotCoverageV2 {
            worker_groups_observed: 1,
            worker_groups_expected: 1,
            stale_worker_groups: Vec::new(),
        },
        metrics: BTreeMap::new(),
    }
}

#[test]
fn coalescing_slot_rejects_non_increasing_revision() {
    let slot = Arc::new(CoalescingSlot {
        latest: parking_lot::Mutex::new(None),
    });
    let (reliable_tx, _reliable_rx) = unbounded();
    let (terminal_tx, _terminal_rx) = bounded(1);
    let handle = EventWriterHandle {
        reliable: reliable_tx,
        reliable_high_water: Arc::default(),
        coalescing: slot,
        terminal: terminal_tx,
        final_outcome: Arc::new(parking_lot::Mutex::new(None)),
        stamp: Arc::default(),
        closed: Arc::default(),
    };
    assert!(handle.publish_coalesced(snapshot(1)));
    assert!(!handle.publish_coalesced(snapshot(1)));
    assert!(!handle.publish_coalesced(snapshot(0)));
    assert!(handle.publish_coalesced(snapshot(2)));
}

#[test]
fn coalescing_slot_retains_independent_snapshots_per_scope() {
    let slot = CoalescingSlot {
        latest: parking_lot::Mutex::new(None),
    };
    let run_snapshot = snapshot(1);
    let mut phase_snapshot = snapshot(1);
    phase_snapshot.scope = SnapshotScopeV2::Phase {
        phase_index: 0,
        phase_name: "profiling".to_string(),
    };

    assert!(slot.publish(run_snapshot.clone().into()));
    // Publishing a different scope must not discard the still-unsent
    // `Run` snapshot: a single-slot design would silently overwrite it here.
    assert!(slot.publish(phase_snapshot.clone().into()));
    assert!(slot.has_pending());

    // Same-scope revision rejection still applies per scope.
    assert!(!slot.publish(snapshot(1).into()));

    // Both scopes are independently retained and both eventually drain;
    // neither is discarded by the other's publish.
    let first = slot.take_if_next(None).expect("first pending snapshot");
    let second = slot.take_if_next(None).expect("second pending snapshot");
    let scope_of = |event: CoalescedEvent| match event {
        CoalescedEvent::MetricsSnapshot(snapshot) => snapshot.scope,
        other => panic!("unexpected coalesced event {other:?}"),
    };
    let drained = [scope_of(first), scope_of(second)];
    assert!(drained.contains(&run_snapshot.scope));
    assert!(drained.contains(&phase_snapshot.scope));
    assert!(!slot.has_pending());
    assert!(slot.take_if_next(None).is_none());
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

fn workers(revision: u64, sequence: u64) -> WorkerStatusV2 {
    WorkerStatusV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::WorkerStatus,
        sequence,
        benchmark_id: "bm-1".to_string(),
        revision,
        observed_at_ns: 0,
        workers: Vec::new(),
    }
}

#[test]
fn coalescing_keys_are_independent_per_phase_and_per_table() {
    let slot = CoalescingSlot {
        latest: parking_lot::Mutex::new(None),
    };
    assert!(slot.publish(progress(0, 0, 1).into()));
    assert!(slot.publish(progress(1, 0, 2).into()));
    assert!(slot.publish(workers(0, 3).into()));
    // Same metrics-snapshot scope is a different key from progress/workers.
    assert!(slot.publish(snapshot(0).into()));
    // Per-key revision gating.
    assert!(!slot.publish(progress(0, 0, 4).into()));
    assert!(!slot.publish(workers(0, 5).into()));
    // A newer revision replaces only its own key's retained value.
    assert!(slot.publish(progress(0, 1, 6).into()));
    let mut drained = Vec::new();
    while let Some(event) = slot.take_if_next(None) {
        drained.push(event.sequence());
    }
    // Lowest sequence first; phase 0's revision 0 (sequence 1) was replaced.
    assert_eq!(drained, vec![0, 2, 3, 6]);
}

#[test]
fn take_if_next_only_takes_when_strictly_lower_than_reliable_sequence() {
    let slot = CoalescingSlot {
        latest: parking_lot::Mutex::new(None),
    };
    assert!(
        slot.publish(
            MetricsSnapshotV2 {
                sequence: 5,
                ..snapshot(1)
            }
            .into()
        )
    );

    // A reliable event at the same or a lower sequence wins ties; the
    // snapshot must be left untouched (not taken) either time, so it is
    // still available once the reliable side no longer competes.
    assert!(slot.take_if_next(Some(5)).is_none());
    assert!(slot.take_if_next(Some(3)).is_none());
    assert!(slot.has_pending());

    // A reliable event at a strictly higher sequence loses: the
    // coalesced snapshot is the one taken, in the same locked call that
    // made the decision.
    let taken = slot.take_if_next(Some(6)).expect("snapshot is next");
    assert_eq!(taken.sequence(), 5);
    assert!(!slot.has_pending());
}

#[test]
fn reliable_queue_never_rejects_a_healthy_burst() {
    let (reliable_tx, _reliable_rx) = unbounded::<RunEventV2>();
    let (terminal_tx, _terminal_rx) = bounded(1);
    let handle = EventWriterHandle {
        reliable: reliable_tx,
        reliable_high_water: Arc::default(),
        coalescing: Arc::new(CoalescingSlot {
            latest: parking_lot::Mutex::new(None),
        }),
        terminal: terminal_tx,
        final_outcome: Arc::new(parking_lot::Mutex::new(None)),
        stamp: Arc::default(),
        closed: Arc::default(),
    };
    for _ in 0..10_000 {
        handle
            .lock_reliable()
            .enqueue(RunEventV2::ControlResult(dummy_control_result()))
            .expect("an unbounded queue never rejects an enqueue");
    }
}

#[test]
fn sampled_reliable_high_water_is_shared_and_does_not_reset_on_drain() {
    let (handle, receiver) = test_support::recording_handle();
    let clone = handle.clone();
    let sequencer = Sequencer::new();
    assert_eq!(handle.reliable_high_water.load(Ordering::Relaxed), 0);
    for _ in 0..RELIABLE_QUEUE_WARNING_MESSAGES + 1 {
        clone
            .enqueue_reliable_with(&sequencer, |sequence| {
                let mut event = dummy_control_result();
                event.sequence = sequence;
                RunEventV2::ControlResult(event)
            })
            .expect("diagnostic threshold never limits the queue");
    }
    let high_water = RELIABLE_QUEUE_WARNING_MESSAGES + 1;
    assert_eq!(
        handle.reliable_high_water.load(Ordering::Relaxed),
        high_water
    );
    assert_eq!(receiver.try_iter().count(), high_water);
    handle
        .enqueue_reliable_with(&sequencer, |sequence| {
            let mut event = dummy_control_result();
            event.sequence = sequence;
            RunEventV2::ControlResult(event)
        })
        .unwrap();
    assert_eq!(
        clone.reliable_high_water.load(Ordering::Relaxed),
        high_water
    );
    assert_eq!(receiver.len(), 1);
}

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

// -- writer-thread (`spawn`) coverage -----------------------------------
//
// These exercise the concurrency primitive the two tests above do not
// touch: the dedicated OS thread, its strict-by-sequence interleaving of
// the reliable queue and the coalescing slot, and the terminal-drain
// ordering guarantee.

use aiperf_core::clock::SimClock;
use aiperf_core::protocol::runner_v2::RunOutcomeV2;
use aiperf_core::protocol::runner_v2::event::{PhaseKindV2, PhaseLifecycleStateV2, PhaseStateV2};
use std::collections::BTreeMap as Map;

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

fn phase_state(sequence: u64) -> RunEventV2 {
    RunEventV2::PhaseState(PhaseStateV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::PhaseState,
        sequence,
        benchmark_id: "bm-1".to_string(),
        phase_index: 0,
        phase_name: "profiling".to_string(),
        phase_kind: PhaseKindV2::Profiling,
        revision: 0,
        state: PhaseLifecycleStateV2::Started,
        observed_at_ns: 0,
        completion_reason: None,
    })
}

fn named_snapshot(sequence: u64) -> MetricsSnapshotV2 {
    MetricsSnapshotV2 {
        sequence,
        ..snapshot(1)
    }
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

fn lines_of(buffer: &SharedBuffer) -> Vec<serde_json::Value> {
    let bytes = buffer.0.lock().expect("shared buffer lock").clone();
    String::from_utf8(bytes)
        .expect("writer output is UTF-8")
        .lines()
        .map(|line| serde_json::from_str(line).expect("writer emits one JSON object per line"))
        .collect()
}

/// A `Write` sink that blocks every `write` call on a test-controlled
/// permit channel, so the test can pace the writer thread's I/O one
/// frame at a time instead of racing its real-time scheduling.
struct GatedBuffer {
    inner: SharedBuffer,
    ready: Receiver<()>,
}

impl Write for GatedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.ready
            .recv()
            .expect("test releases one permit per expected frame");
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A `Write` sink whose first write waits for a test permit and whose
/// second stalls past the injected deadline — a bounded `recv_timeout` on a
/// channel that is never sent to, not a gated real-time call — so the frame
/// that times out is the drain's own next frame rather than a per-frame
/// write.
struct GatedThenStallingBuffer {
    inner: SharedBuffer,
    ready: Receiver<()>,
    stall: Duration,
    writes: usize,
}

impl Write for GatedThenStallingBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writes += 1;
        match self.writes {
            1 => self.ready.recv().expect("test releases the first frame"),
            2 => {
                // Bounded stall: wait out the write deadline without reaching
                // for a gated real-time call. The sender stays bound for the
                // whole block and nothing is ever sent, so `recv_timeout`
                // cannot return early -- it blocks for the full `stall`.
                let (_never_sends, stall_rx) = bounded::<()>(0);
                let _ = stall_rx.recv_timeout(self.stall);
            }
            _ => {}
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A `Write` sink whose first write waits for a test permit and whose second
/// rejects the frame with an I/O error, so the drain's own next frame is the
/// one that fails with `Io` rather than `Timeout`.
struct GatedThenRejectingBuffer {
    inner: SharedBuffer,
    ready: Receiver<()>,
    writes: usize,
}

impl Write for GatedThenRejectingBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writes += 1;
        match self.writes {
            1 => self.ready.recv().expect("test releases the first frame"),
            2 => return Err(std::io::Error::other("simulated disconnected stdout")),
            _ => {}
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `drain_and_finish`'s reliable-write failure is the third site that could
/// drop the terminal frame, and the one the integration file cannot reach
/// deterministically: forcing it needs the terminal handoff to be provably
/// in the channel before the writer can reach the top of its loop, where the
/// terminal is checked ahead of the reliable queue.
///
/// The handoff is therefore sent here *synchronously*, before the first
/// frame is released. The writer cannot write frame 1 without that permit,
/// so it cannot reach the top of its loop again before the handoff is
/// buffered -- whichever branch it takes first, the drain is the path that
/// writes frame 2 and times out on it. Nothing here depends on thread
/// scheduling: the stall is a bounded `recv_timeout` on a channel that never
/// receives, which blocks for the full duration and never returns early.
#[test]
fn a_drain_write_timeout_still_delivers_the_terminal_frame() {
    let buffer = SharedBuffer::default();
    let (permit_tx, permit_rx) = bounded::<()>(0);
    let (handle, join) = spawn(
        GatedThenStallingBuffer {
            inner: buffer.clone(),
            ready: permit_rx,
            // Load-bearing, not decorative: the stall MUST exceed the
            // injected 500 ms write deadline, or frame 2 would land inside
            // its own budget and the test would pass vacuously without ever
            // exercising the timeout path. It stays under the terminal's own
            // budget, so the terminal still lands once the actor returns.
            stall: Duration::from_millis(600),
            writes: 0,
        },
        SimClock::new(),
        Duration::from_millis(500),
    );
    handle
        .lock_reliable()
        .enqueue(control_result(1))
        .expect("enqueue succeeds");
    handle
        .lock_reliable()
        .enqueue(phase_state(2))
        .expect("enqueue succeeds");

    let (ack_tx, ack_rx) = bounded(1);
    handle
        .terminal
        .send(TerminalHandoff {
            terminal: terminal(99),
            ack: ack_tx,
        })
        .expect("terminal handoff succeeds");
    permit_tx.send(()).expect("release the first frame");

    let outcome = ack_rx
        .recv_timeout(EVENT_WRITE_DEADLINE)
        .expect("terminal acknowledgement arrives");
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(thread_outcome, WriterOutcome::Completed),
        "{thread_outcome:?}"
    );

    let events: Vec<String> = lines_of(&buffer)
        .iter()
        .map(|line| line["event"].as_str().expect("event field").to_owned())
        .collect();
    assert_eq!(
        events,
        vec!["control_result", "phase_state", "run_terminal"]
    );
}

/// The `Io` half of the drain site. A sink rejection is *not* a deadline
/// expiry, so the terminal is deliberately never attempted -- the stream may
/// already hold a partial frame. The handoff the drain took off the channel is
/// still owned, though, and its `ack` is what `finish()` is blocked on:
/// dropping it disconnects the ack channel, and `finish()` then falls back to
/// `recorded_outcome()` before `run` has published one, so it reports a
/// fabricated "event writer exited without a recorded outcome" instead of the
/// sink's own error.
///
/// The permit makes the ordering deterministic, exactly as in the timeout test
/// above: frame 1 cannot be written until the test releases it, and the
/// handoff is buffered before that, so whichever branch the writer takes first
/// the drain is the path that writes frame 2 -- and frame 2 is the write that
/// rejects.
#[test]
fn a_drain_write_rejection_acks_the_sink_error_and_never_writes_the_terminal() {
    let buffer = SharedBuffer::default();
    let (permit_tx, permit_rx) = bounded::<()>(0);
    let (handle, join) = spawn(
        GatedThenRejectingBuffer {
            inner: buffer.clone(),
            ready: permit_rx,
            writes: 0,
        },
        SimClock::new(),
        Duration::from_millis(500),
    );
    handle
        .lock_reliable()
        .enqueue(control_result(1))
        .expect("enqueue succeeds");
    handle
        .lock_reliable()
        .enqueue(phase_state(2))
        .expect("enqueue succeeds");

    let (ack_tx, ack_rx) = bounded(1);
    handle
        .terminal
        .send(TerminalHandoff {
            terminal: terminal(99),
            ack: ack_tx,
        })
        .expect("terminal handoff succeeds");
    permit_tx.send(()).expect("release the first frame");

    let outcome = ack_rx
        .recv_timeout(EVENT_WRITE_DEADLINE)
        .expect("the writer acks the handoff it already took off the channel");
    assert!(
        matches!(&outcome, WriterOutcome::Io(message)
            if message.contains("simulated disconnected stdout")),
        "finish() must report the sink's own error, not a fabricated \
         'exited without a recorded outcome': {outcome:?}"
    );
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(&thread_outcome, WriterOutcome::Io(message)
            if message.contains("simulated disconnected stdout")),
        "{thread_outcome:?}"
    );

    // The rejection rule holds: no terminal is attempted on an `Io` failure,
    // so neither the rejected frame nor the terminal reaches the stream.
    let events: Vec<String> = lines_of(&buffer)
        .iter()
        .map(|line| line["event"].as_str().expect("event field").to_owned())
        .collect();
    assert_eq!(events, vec!["control_result"]);
}

#[test]
fn writer_thread_interleaves_reliable_and_coalesced_by_sequence_and_writes_terminal_last() {
    let buffer = SharedBuffer::default();
    let (permit_tx, permit_rx) = bounded::<()>(0);
    let gated = GatedBuffer {
        inner: buffer.clone(),
        ready: permit_rx,
    };
    let (handle, join) = spawn(gated, SimClock::new(), EVENT_WRITE_DEADLINE);

    // Enqueue/publish everything up front, in non-decreasing sequence
    // order: phase_state(0), snapshot(1), control_result(2).
    handle
        .lock_reliable()
        .enqueue(phase_state(0))
        .expect("enqueue succeeds");
    assert!(handle.publish_coalesced(named_snapshot(1)));
    handle
        .lock_reliable()
        .enqueue(control_result(2))
        .expect("enqueue succeeds");

    // Release exactly enough permits to let phase_state(0) and the
    // snapshot land *before* the terminal is even requested. This is
    // what proves a live coalesced snapshot interleaves with the
    // reliable stream by sequence, rather than only ever being written
    // via the discard-or-drain path exercised by the test below.
    permit_tx.send(()).expect("writer waiting on permit 1");
    permit_tx.send(()).expect("writer waiting on permit 2");

    let finish_handle = {
        let handle = handle.clone();
        thread::spawn(move || handle.finish_stamped(terminal(3)))
    };
    permit_tx.send(()).expect("writer waiting on permit 3"); // control_result(2)
    permit_tx.send(()).expect("writer waiting on permit 4"); // terminal

    let outcome = finish_handle.join().expect("finish thread does not panic");
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(thread_outcome, WriterOutcome::Completed),
        "{thread_outcome:?}"
    );

    let lines = lines_of(&buffer);
    let sequences: Vec<u64> = lines
        .iter()
        .map(|line| line["sequence"].as_u64().expect("sequence field"))
        .collect();
    assert_eq!(sequences, vec![0, 1, 2, 3]);
    assert_eq!(lines[1]["event"], "metrics_snapshot");
    assert_eq!(lines[3]["event"], "run_terminal");
}

#[test]
fn finish_discards_a_still_pending_snapshot_and_drains_the_reliable_queue_in_order() {
    let buffer = SharedBuffer::default();
    let (permit_tx, permit_rx) = bounded::<()>(0);
    let gated = GatedBuffer {
        inner: buffer.clone(),
        ready: permit_rx,
    };
    let (handle, join) = spawn(gated, SimClock::new(), EVENT_WRITE_DEADLINE);

    // Both reliable events sort strictly ahead of the snapshot (whose
    // sequence is deliberately the highest of the three), so the
    // snapshot can only ever be selected third — by which point the
    // terminal handoff below is certain to have already been sent.
    handle
        .lock_reliable()
        .enqueue(control_result(1))
        .expect("enqueue succeeds");
    handle
        .lock_reliable()
        .enqueue(phase_state(2))
        .expect("enqueue succeeds");
    assert!(handle.publish_coalesced(named_snapshot(5)));

    // Complete the actual bounded terminal handoff before releasing any
    // write permit. A notification that a finish thread has started does
    // not establish that terminal.send() ran: preemption between those
    // operations can let the snapshot consume the third permit.
    let (ack_tx, ack_rx) = bounded(1);
    handle
        .terminal
        .send(TerminalHandoff {
            terminal: terminal(99),
            ack: ack_tx,
        })
        .expect("terminal handoff succeeds");

    // Exactly three frames must ever reach the wrapped writer: the two
    // reliable events and the terminal. No permit is ever offered for
    // the snapshot, so if the writer tried to write it this test would
    // hang (and time out) instead of silently passing.
    for _ in 0..3 {
        permit_tx
            .send(())
            .expect("writer thread is waiting on a permit");
    }

    let outcome = ack_rx
        .recv_timeout(EVENT_WRITE_DEADLINE)
        .expect("terminal acknowledgement arrives");
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(thread_outcome, WriterOutcome::Completed),
        "{thread_outcome:?}"
    );

    let lines = lines_of(&buffer);
    let events: Vec<&str> = lines
        .iter()
        .map(|line| line["event"].as_str().expect("event field"))
        .collect();
    assert_eq!(
        events,
        vec!["control_result", "phase_state", "run_terminal"]
    );
}

/// Reliable events stamped on one thread and coalesced frames stamped on
/// another reach stdout in strictly increasing sequence order: a
/// later-stamped coalesced frame never overtakes a reliable event whose
/// sequence was taken first.
#[test]
fn concurrent_reliable_and_coalesced_producers_write_in_sequence_order() {
    for _ in 0..20 {
        let buffer = SharedBuffer::default();
        let (handle, join) = spawn(buffer.clone(), SimClock::new(), EVENT_WRITE_DEADLINE);
        let sequencer = Arc::new(Sequencer::new());
        let reliable = {
            let (handle, sequencer) = (handle.clone(), Arc::clone(&sequencer));
            thread::spawn(move || {
                for _ in 0..200 {
                    handle
                        .enqueue_reliable_with(&sequencer, control_result)
                        .expect("queue has room");
                }
            })
        };
        let coalesced = {
            let (handle, sequencer) = (handle.clone(), Arc::clone(&sequencer));
            thread::spawn(move || {
                for revision in 1..2000 {
                    handle.publish_coalesced_with(&sequencer, |sequence| {
                        progress(0, revision, sequence)
                    });
                }
            })
        };
        reliable.join().expect("reliable producer");
        coalesced.join().expect("coalesced producer");
        let outcome = handle.finish_stamped(terminal(sequencer.next()));
        assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
        join.join().expect("writer thread");
        let bytes = buffer.0.lock().expect("buffer").clone();
        let frames: Vec<serde_json::Value> = String::from_utf8(bytes)
            .expect("utf-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("frame"))
            .collect();
        let sequences: Vec<u64> = frames
            .iter()
            .map(|frame| frame["sequence"].as_u64().expect("sequence"))
            .collect();
        assert!(
            sequences.windows(2).all(|pair| pair[0] < pair[1]),
            "out of order: {sequences:?}"
        );
        let control_results = frames
            .iter()
            .filter(|frame| frame["event"] == "control_result")
            .count();
        assert_eq!(control_results, 200, "every reliable event was written");
    }
}

/// The terminal is stamped under the stamp lock and closes the handle:
/// every event stamped before it is numbered below it, and nothing (a
/// late control result, a live frame) can be written after it.
#[test]
fn the_terminal_is_stamped_last_and_closes_the_handle() {
    let buffer = SharedBuffer::default();
    let (handle, join) = spawn(buffer.clone(), SimClock::new(), EVENT_WRITE_DEADLINE);
    let sequencer = Sequencer::new();
    handle
        .enqueue_reliable_with(&sequencer, control_result)
        .expect("before the terminal");
    // The terminal built upstream carries an early stamp; finish re-stamps it.
    let outcome = handle.finish(&sequencer, terminal(0));
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    // A control result after the terminal is dropped (never written below).
    handle
        .enqueue_reliable_with(&sequencer, control_result)
        .expect("dropped quietly, not an error");
    assert!(!handle.publish_coalesced_with(&sequencer, |sequence| progress(0, 1, sequence)));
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
    assert_eq!(
        frames,
        [
            ("control_result".to_owned(), 0),
            ("run_terminal".to_owned(), 1)
        ]
    );
}

#[test]
fn finish_retains_writer_failure_after_receiver_disconnects() {
    struct FailingWriter;
    impl Write for FailingWriter {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("simulated disconnected stdout"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let (handle, join) = spawn(FailingWriter, SimClock::new(), EVENT_WRITE_DEADLINE);
    handle
        .lock_reliable()
        .enqueue(control_result(0))
        .expect("enqueue before writer exits");
    assert!(matches!(
        join.join().expect("writer exits"),
        WriterOutcome::Io(_)
    ));
    assert!(matches!(
        handle.finish_stamped(terminal(1)),
        WriterOutcome::Io(_)
    ));
}

/// The production `spawn` constructor must leave the reliable lane unbounded.
///
/// Crossbeam's `Sender` is the same type for bounded and unbounded channels, so
/// no caller-visible type distinguishes them — only an executed assertion does.
/// `Sender::capacity` reports `None` for an unbounded lane and `Some(depth)` for
/// a bounded one, and the burst shows the consequence: 1024 events are accepted
/// through the handle `spawn` returned while the writer is held still. A bounded
/// constructor would both report its depth here and park this producer at
/// capacity.
#[test]
fn spawn_wires_an_unbounded_reliable_lane() {
    /// Holds every write until the test releases it, so the producer can fill
    /// the lane while the writer is blocked in its first frame.
    struct Gate {
        open: Mutex<bool>,
        released: std::sync::Condvar,
    }

    struct ReleasedWriter(Arc<Gate>);

    impl Write for ReleasedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut open = self.0.open.lock().expect("gate lock");
            while !*open {
                open = self.0.released.wait(open).expect("gate lock");
            }
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let gate = Arc::new(Gate {
        open: Mutex::new(false),
        released: std::sync::Condvar::new(),
    });
    let (handle, join) = spawn(
        ReleasedWriter(Arc::clone(&gate)),
        SimClock::new(),
        EVENT_WRITE_DEADLINE,
    );
    assert_eq!(
        handle.reliable.capacity(),
        None,
        "spawn must construct the reliable lane unbounded: a bounded lane reports its depth here"
    );

    let sequencer = Sequencer::new();
    for _ in 0..1024 {
        handle
            .enqueue_reliable_with(&sequencer, control_result)
            .expect("an unbounded reliable lane never rejects a healthy producer");
    }
    // The writer has taken at most the one frame it is about to write.
    let queued = handle.reliable.len();
    assert!(
        queued >= 1024 - 1,
        "every burst event stayed queued, not parked at a bound: {queued}"
    );

    *gate.open.lock().expect("gate lock") = true;
    gate.released.notify_all();
    let outcome = handle.finish_stamped(terminal(sequencer.next()));
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    join.join().expect("writer thread");
}
