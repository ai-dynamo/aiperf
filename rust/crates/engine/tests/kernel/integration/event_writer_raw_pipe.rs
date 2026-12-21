// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual OS-pipe deadline and handle-retention proof.

use aiperf_core::clock::SimClock;
use aiperf_core::protocol::runner_v2::RunOutcomeV2;
use aiperf_core::protocol::runner_v2::RunTerminalV2;
use aiperf_core::protocol::runner_v2::event::{
    MetricsSnapshotV2, RunEventV2, SnapshotCoverageV2, SnapshotScopeV2,
};
use aiperf_engine::kernel::event_writer::{Sequencer, WriterOutcome, spawn};
use std::collections::BTreeMap as Map;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::{io::Write, time::Duration};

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

/// Confirms the per-frame write deadline fires against a genuinely
/// stalled *real* OS pipe (a raw `pipe()`, shrunk to one page, that
/// nobody ever reads), not just the in-process `GatedBuffer` fixture the
/// tests above use. Exercises the injectable `write_deadline` parameter
/// `spawn` takes (the same parameter `execute_mode.rs`'s
/// `event_write_deadline` test-only override supplies at the real
/// stdout call site) directly against `libc`-level pipe backpressure.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
#[cfg(target_os = "linux")]
fn writer_thread_hits_deadline_against_a_genuinely_stalled_raw_pipe() {
    let mut fds = [0i32; 2];
    let result = unsafe { libc::pipe(fds.as_mut_ptr()) };
    assert_eq!(
        result,
        0,
        "pipe() failed: {}",
        std::io::Error::last_os_error()
    );
    let (read_fd, write_fd) = (fds[0], fds[1]);
    // Shrink to one page so a handful of frames overflow it.
    let shrink = unsafe { libc::fcntl(read_fd, libc::F_SETPIPE_SZ, 4096) };
    assert!(
        shrink >= 0,
        "fcntl(F_SETPIPE_SZ) failed: {}",
        std::io::Error::last_os_error()
    );

    /// A `Write` sink backed directly by a raw fd -- unlike
    /// `std::io::Stdout`, this has no internal buffering that could mask
    /// a genuinely stalled underlying `write()` syscall.
    struct RawFdWriter(i32);
    impl Write for RawFdWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = unsafe { libc::write(self.0, buf.as_ptr().cast(), buf.len()) };
            if n < 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(n as usize)
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let write_deadline = Duration::from_millis(500);
    let (handle, join) = spawn(RawFdWriter(write_fd), SimClock::new(), write_deadline);
    let start = std::time::Instant::now();
    // Flood enough reliable events to exceed the shrunk 4096-byte
    // buffer without anyone ever reading `read_fd`.
    for i in 0..100u64 {
        let _ = handle.lock_reliable().enqueue(control_result(i));
    }
    let outcome = join.join().expect("writer thread does not panic");
    let elapsed = start.elapsed();
    assert!(matches!(outcome, WriterOutcome::Timeout), "{outcome:?}");
    // Generous upper bound to absorb scheduling jitter under load while
    // still proving the *shortened* deadline (not the real 5s constant)
    // governed this write.
    assert!(
        elapsed < Duration::from_secs(5),
        "expected the writer thread to exit near the {write_deadline:?} deadline, took {elapsed:?}"
    );
    unsafe {
        libc::close(read_fd);
        libc::close(write_fd);
    }
}

// ---------------------------------------------------------------------------
// Deterministic terminal-delivery proof
//
// Three sites in the writer loop can drop the terminal frame: `run_loop`'s
// coalesced-snapshot write failure, `run_loop`'s reliable-event write failure,
// and `drain_and_finish`'s reliable-event write failure. The first two are
// driven here, through the writer thread's real loop -- not a re-implementation
// of it -- with the sink itself putting the thread into a known state instead of
// the test racing the writer's scheduling: `thread::sleep` never returns early,
// so a sleep longer than the injected deadline *guarantees* the writer's own
// `recv_timeout` fires first, and the terminal handoff is only ever handed over
// once the writer is provably inside the write under test, so the top-of-loop
// `terminal.try_recv()` cannot have taken it instead.
//
// The drain site needs the terminal handoff itself to be provably buffered
// before the writer can reach the top of its loop again, which only the
// in-module unit tests can arrange (they hand the terminal over synchronously);
// see `event_writer::tests::a_drain_write_timeout_still_delivers_the_terminal_frame`.
//
// These run in the ordinary harness. Only the raw-pipe tests around them need
// the serial real-clock tier.
// ---------------------------------------------------------------------------

/// A `Write` sink that records every byte it accepts and announces every write
/// it starts, so a test can synchronise with the writer thread instead of
/// guessing at its progress.
struct ScriptedSink {
    landed: Arc<Mutex<Vec<u8>>>,
    started: mpsc::Sender<usize>,
    /// Writes that sleep this long before landing.
    sleeps: Vec<(usize, Duration)>,
    /// Writes that land half the frame and then fail, as a partial `write_all`
    /// against a broken sink does.
    partial_failures: Vec<usize>,
    writes: usize,
}

impl ScriptedSink {
    fn new(landed: Arc<Mutex<Vec<u8>>>, started: mpsc::Sender<usize>) -> Self {
        Self {
            landed,
            started,
            sleeps: Vec::new(),
            partial_failures: Vec::new(),
            writes: 0,
        }
    }

    fn sleeps(mut self, write: usize, sleep: Duration) -> Self {
        self.sleeps.push((write, sleep));
        self
    }

    fn partial_failure(mut self, write: usize) -> Self {
        self.partial_failures.push(write);
        self
    }
}

impl Write for ScriptedSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.writes += 1;
        let write = self.writes;
        let _ = self.started.send(write);
        if let Some((_, sleep)) = self.sleeps.iter().find(|(index, _)| *index == write) {
            std::thread::sleep(*sleep);
        }
        let mut landed = self.landed.lock().expect("landed buffer lock");
        if self.partial_failures.contains(&write) {
            landed.extend_from_slice(&buf[..buf.len() / 2]);
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "sink failed mid-frame",
            ));
        }
        landed.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Every complete frame the sink accepted, in order, by event name.
fn landed_event_names(landed: &Arc<Mutex<Vec<u8>>>) -> Vec<String> {
    String::from_utf8_lossy(&landed.lock().expect("landed buffer lock"))
        .lines()
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .expect("the writer emits one JSON object per line")["event"]
                .as_str()
                .expect("event field")
                .to_owned()
        })
        .collect()
}

fn landed_text(landed: &Arc<Mutex<Vec<u8>>>) -> String {
    String::from_utf8_lossy(&landed.lock().expect("landed buffer lock")).into_owned()
}

fn named_snapshot(sequence: u64) -> MetricsSnapshotV2 {
    MetricsSnapshotV2 {
        protocol_version: 2,
        event: aiperf_core::protocol::runner_v2::RunEventKindV2::MetricsSnapshot,
        sequence,
        benchmark_id: "bm-1".to_string(),
        scope: SnapshotScopeV2::Run,
        revision: 1,
        observed_at_ns: 0,
        coverage: SnapshotCoverageV2 {
            worker_groups_observed: 1,
            worker_groups_expected: 1,
            stale_worker_groups: Vec::new(),
        },
        metrics: Map::new(),
    }
}

/// `run_loop`'s reliable-event write failure is one of the three sites that
/// could drop the terminal frame. The sink's first write is guaranteed to
/// outlast the injected deadline, so the writer's own `recv_timeout` must fire
/// first, and the terminal handoff is handed over only once the writer is
/// provably inside that write -- so this exercises the write-failure path, not
/// the drain.
#[test]
fn a_reliable_frame_timeout_still_delivers_the_terminal_frame() {
    let deadline = Duration::from_millis(500);
    let landed = Arc::new(Mutex::new(Vec::new()));
    let (started_tx, started_rx) = mpsc::channel();
    let sink =
        ScriptedSink::new(Arc::clone(&landed), started_tx).sleeps(1, Duration::from_millis(600));
    let (handle, join) = spawn(sink, SimClock::new(), deadline);
    let sequencer = Sequencer::new();
    handle
        .enqueue_reliable_with(&sequencer, control_result)
        .expect("queue has room");
    handle
        .enqueue_reliable_with(&sequencer, control_result)
        .expect("queue has room");
    assert_eq!(
        started_rx.recv().expect("writer entered its first write"),
        1
    );

    let outcome = handle.finish(&sequencer, terminal(0));
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(thread_outcome, WriterOutcome::Completed),
        "{thread_outcome:?}"
    );

    // The terminal landed and the second reliable frame did not: that absence
    // is what proves this went through the write-failure path rather than the
    // drain, which would have written it before the terminal.
    assert_eq!(
        landed_event_names(&landed),
        vec!["control_result", "run_terminal"]
    );
}

/// `run_loop`'s coalesced-snapshot write failure is the second such site: a
/// live snapshot that times out must not cost the run its terminal either.
#[test]
fn a_coalesced_frame_timeout_still_delivers_the_terminal_frame() {
    let deadline = Duration::from_millis(500);
    let landed = Arc::new(Mutex::new(Vec::new()));
    let (started_tx, started_rx) = mpsc::channel();
    let sink =
        ScriptedSink::new(Arc::clone(&landed), started_tx).sleeps(1, Duration::from_millis(600));
    let (handle, join) = spawn(sink, SimClock::new(), deadline);
    let sequencer = Sequencer::new();
    assert!(handle.publish_coalesced_with(&sequencer, named_snapshot));
    assert_eq!(
        started_rx.recv().expect("writer entered its first write"),
        1
    );

    let outcome = handle.finish(&sequencer, terminal(0));
    assert!(matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(thread_outcome, WriterOutcome::Completed),
        "{thread_outcome:?}"
    );
    assert_eq!(
        landed_event_names(&landed),
        vec!["metrics_snapshot", "run_terminal"]
    );
}

/// The design's rule, pinned: a sink *rejection* means a partial frame
/// may already be on the wire, so the terminal is not attempted at all --
/// appending it would splice it onto that half-written line and the parent's
/// strict line decoder would lose both. This write fails well inside the
/// injected deadline, so it is a definite `Io` failure rather than a deadline
/// expiry.
#[test]
fn an_io_write_failure_never_appends_the_terminal_frame() {
    let deadline = Duration::from_millis(500);
    let landed = Arc::new(Mutex::new(Vec::new()));
    let (started_tx, started_rx) = mpsc::channel();
    let sink = ScriptedSink::new(Arc::clone(&landed), started_tx)
        .sleeps(1, Duration::from_millis(200))
        .partial_failure(1);
    let (handle, join) = spawn(sink, SimClock::new(), deadline);
    let sequencer = Sequencer::new();
    handle
        .enqueue_reliable_with(&sequencer, control_result)
        .expect("queue has room");
    assert_eq!(
        started_rx.recv().expect("writer entered its first write"),
        1
    );

    let outcome = handle.finish(&sequencer, terminal(0));
    assert!(matches!(outcome, WriterOutcome::Io(_)), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        matches!(thread_outcome, WriterOutcome::Io(_)),
        "{thread_outcome:?}"
    );
    let text = landed_text(&landed);
    assert!(
        !text.contains("run_terminal"),
        "a sink that rejected a frame must not then be handed the terminal; landed: {text}"
    );
}

/// The other half of that rule, and the reason a deadline expiry *is* allowed
/// to try: when the timed-out write only resolves as a failed write once the
/// I/O actor returns, the actor has already given up on that sink and refuses
/// the terminal too -- so the terminal is still never spliced onto the
/// half-written frame that failed write left behind.
#[test]
fn a_timeout_whose_write_later_fails_never_appends_the_terminal_frame() {
    let deadline = Duration::from_millis(500);
    let landed = Arc::new(Mutex::new(Vec::new()));
    let (started_tx, started_rx) = mpsc::channel();
    let sink = ScriptedSink::new(Arc::clone(&landed), started_tx)
        // Past the deadline, so the writer must time out on this frame...
        .sleeps(1, Duration::from_millis(600))
        // ...and then fail, having already landed half of it.
        .partial_failure(1);
    let (handle, join) = spawn(sink, SimClock::new(), deadline);
    let sequencer = Sequencer::new();
    handle
        .enqueue_reliable_with(&sequencer, control_result)
        .expect("queue has room");
    assert_eq!(
        started_rx.recv().expect("writer entered its first write"),
        1
    );

    let outcome = handle.finish(&sequencer, terminal(0));
    assert!(!matches!(outcome, WriterOutcome::Completed), "{outcome:?}");
    let thread_outcome = join.join().expect("writer thread does not panic");
    assert!(
        !matches!(thread_outcome, WriterOutcome::Completed),
        "{thread_outcome:?}"
    );
    let text = landed_text(&landed);
    assert!(
        !text.contains("run_terminal"),
        "a stream that already holds a partial frame must not be handed the \
         terminal; landed: {text}"
    );
}

/// Characterises the consequence of the deadline, which the test above does not
/// cover: when a buffered reliable frame times out against a dead pipe, the
/// terminal frame cannot be delivered at all.
///
/// This is the child-side mechanism behind the parent's
/// `native execution child closed stdout before run_terminal`
/// (the `aiperf` binary's profile module): the run's authoritative outcome
/// never reaches the parent, which can report nothing but a closed stdout.
///
/// Note this holds with or without the terminal-always-attempted fix, because a
/// permanently stalled pipe fails the terminal on its own budget too. It pins
/// the mechanism; its own benefit shows only when the stall is transient.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
#[cfg(target_os = "linux")]
fn a_stalled_reliable_frame_never_delivers_the_terminal_frame() {
    let mut fds = [0i32; 2];
    let result = unsafe { libc::pipe(fds.as_mut_ptr()) };
    assert_eq!(
        result,
        0,
        "pipe() failed: {}",
        std::io::Error::last_os_error()
    );
    let (read_fd, write_fd) = (fds[0], fds[1]);
    let shrink = unsafe { libc::fcntl(read_fd, libc::F_SETPIPE_SZ, 4096) };
    assert!(
        shrink >= 0,
        "fcntl(F_SETPIPE_SZ) failed: {}",
        std::io::Error::last_os_error()
    );

    struct RawFdWriter(i32);
    impl Write for RawFdWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = unsafe { libc::write(self.0, buf.as_ptr().cast(), buf.len()) };
            if n < 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(n as usize)
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let write_deadline = Duration::from_millis(500);
    let (handle, join) = spawn(RawFdWriter(write_fd), SimClock::new(), write_deadline);
    let sequencer = Sequencer::new();

    // Overflow the shrunk buffer with reliable events nobody reads, so the
    // drain inside `drain_and_finish` hits the deadline before the terminal.
    for i in 0..100u64 {
        let _ = handle.lock_reliable().enqueue(control_result(i));
    }
    let outcome = handle.finish(&sequencer, terminal(0));
    assert!(
        matches!(outcome, WriterOutcome::Timeout),
        "expected the stalled drain to time out, got {outcome:?}"
    );
    let _ = join.join().expect("writer thread does not panic");

    // Close the write end before draining, so the reads below see EOF instead
    // of blocking on a pipe whose writer is gone. `RawFdWriter` deliberately
    // owns no `Drop`, so this is the only close of that descriptor.
    unsafe { libc::close(write_fd) };

    // Drain whatever did land. The terminal is the run's authoritative
    // outcome; if it is absent, the parent has nothing to report but EOF.
    let mut landed = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = unsafe { libc::read(read_fd, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n <= 0 {
            break;
        }
        landed.extend_from_slice(&chunk[..n as usize]);
    }
    let text = String::from_utf8_lossy(&landed).into_owned();
    assert!(
        !text.contains("\"run_terminal\""),
        "a dead pipe cannot deliver the terminal frame; drained: {text}"
    );
    unsafe { libc::close(read_fd) };
}

/// `finish()` must return promptly with the writer thread's real outcome
/// even when *another* `EventWriterHandle` clone is still alive and
/// never dropped -- mirroring a duplex session's control-reader thread,
/// which legitimately outlives the run (blocked reading further stdin;
/// see `run_v2_direct_execute` in the binary's `execute_mode` module,
/// whose control-reader thread is "deliberately never joined").
///
/// Without `run`'s best-effort final drain of an already-buffered
/// terminal handoff, `finish()` would instead block for the full
/// `FINISH_ACK_POLL_INTERVAL`: the buffered `TerminalHandoff` (and the
/// one-shot `ack` sender inside it) can only be dropped once every
/// `terminal: Sender<TerminalHandoff>` clone is gone, and `extra_handle`
/// below deliberately keeps one alive past this test's own `finish()`
/// call -- exactly the interleaving a genuinely stalled reader plus an
/// open duplex control channel produces in production.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
#[cfg(target_os = "linux")]
fn finish_returns_promptly_even_with_another_handle_clone_still_alive() {
    let mut fds = [0i32; 2];
    let result = unsafe { libc::pipe(fds.as_mut_ptr()) };
    assert_eq!(
        result,
        0,
        "pipe() failed: {}",
        std::io::Error::last_os_error()
    );
    let (read_fd, write_fd) = (fds[0], fds[1]);
    let shrink = unsafe { libc::fcntl(read_fd, libc::F_SETPIPE_SZ, 4096) };
    assert!(
        shrink >= 0,
        "fcntl(F_SETPIPE_SZ) failed: {}",
        std::io::Error::last_os_error()
    );

    struct RawFdWriter(i32);
    impl Write for RawFdWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = unsafe { libc::write(self.0, buf.as_ptr().cast(), buf.len()) };
            if n < 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(n as usize)
            }
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let (handle, join) = spawn(
        RawFdWriter(write_fd),
        SimClock::new(),
        Duration::from_millis(500),
    );
    // Mirrors the control-reader thread's own long-lived clone.
    let extra_handle = handle.clone();

    for i in 0..100u64 {
        let _ = handle.lock_reliable().enqueue(control_result(i));
    }
    // Give the writer thread time to actually enter a blocked write
    // before `finish` races it -- this is a real, small wait for the
    // background thread to reach a known state, not a timing
    // assertion.
    std::thread::sleep(Duration::from_millis(50));

    let start = std::time::Instant::now();
    let outcome = handle.finish_stamped_for_probe(terminal(200));
    let elapsed = start.elapsed();
    assert!(matches!(outcome, WriterOutcome::Timeout), "{outcome:?}");
    assert!(
        elapsed < Duration::from_secs(5),
        "finish() took {elapsed:?}; expected it to return near the 500ms \
         write_deadline, not wait out FINISH_ACK_POLL_INTERVAL for extra_handle \
         to drop"
    );

    drop(extra_handle);
    let _ = join.join();
    unsafe {
        libc::close(read_fd);
        libc::close(write_fd);
    }
}
