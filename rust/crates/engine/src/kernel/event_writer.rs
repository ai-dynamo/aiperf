// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The dedicated stdout event writer: an unbounded reliable queue for
//! lifecycle/control-result events, a coalescing cell that retains at most one
//! unsent live event per coalescing key (snapshot or live-metrics scope, phase
//! progress identity, worker table, GPU table), and a
//! reserved one-shot terminal slot — all ordered by one shared sequencer so
//! reliable and coalesced events never reorder.
//!
//! The writer owns a dedicated OS thread so a stalled stdout pipe can never
//! block request dispatch. Every complete frame write is bounded by
//! [`EVENT_WRITE_DEADLINE`]. That deadline is enforced by handing the
//! serialized bytes to a persistent helper "I/O actor" thread that owns the
//! wrapped writer for the writer thread's whole lifetime: the writer loop
//! `recv_timeout`s on the actor's completion channel, so a hung
//! `write_all` blocks only the actor thread, never the writer loop that is
//! timing it.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TryRecvError, bounded, unbounded};
use serde::Serialize;

use aiperf_core::clock::Clock;
use aiperf_core::protocol::runner_v2::RunTerminalV2;
use aiperf_core::protocol::runner_v2::event::{
    GpuTelemetryV2, LiveMetricsV2, MetricsSnapshotV2, PhaseProgressV2, RunEventV2, SnapshotScopeV2,
    WorkerStatusV2,
};

/// Assigns monotonically increasing sequence numbers to outgoing events.
/// Coalescing may create gaps; emitted values never decrease.
#[derive(Debug, Default)]
pub struct Sequencer(AtomicU64);

impl Sequencer {
    /// Create a sequencer whose first assigned value is zero.
    #[must_use]
    pub fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// Return the next sequence value, starting at zero.
    pub fn next(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst)
    }
}

/// Per-complete-frame monotonic write deadline.
pub const EVENT_WRITE_DEADLINE: Duration = Duration::from_secs(5);
/// Idle re-poll interval used by the writer loop while it has nothing ready
/// to write. This bounds a real I/O wait (`recv_timeout` on a channel), not
/// a simulated measurement, so it deliberately uses wall-clock `Duration`
/// rather than the injected [`Clock`]; see the note on [`spawn`] below.
const IDLE_POLL_INTERVAL: Duration = Duration::from_millis(20);
/// Short grace window the writer thread waits, once a frame write has already
/// failed on `Timeout`, to catch a `finish()` handoff racing its own exit
/// before dropping the terminal channel -- see
/// [`EventWriter::terminal_after_write_failure`] and the call site in `run`
/// for why this matters (it is not merely cosmetic). Deliberately far
/// smaller than `FINISH_ACK_POLL_INTERVAL`: by the time this thread has given
/// up, any `finish()` call already in flight is expected to land within
/// microseconds, not seconds.
const FINAL_TERMINAL_DRAIN_WINDOW: Duration = Duration::from_millis(50);
/// Interval at which [`EventWriterHandle::finish`] re-checks whether the
/// writer thread has already exited while it waits for the terminal ack.
/// The reliable queue is unbounded, so a terminal drain may flush any number
/// of buffered frames and no finite aggregate deadline is correct: a fixed
/// total would report `Timeout` for a drain that is merely long but healthy.
/// Every frame is individually bounded by [`EVENT_WRITE_DEADLINE`] and the
/// writer acks (or records its final outcome) as soon as one fails, so the
/// wait is bounded by progress, not by a total. This is a real I/O wait, like
/// [`IDLE_POLL_INTERVAL`], so it is wall-clock by design.
const FINISH_ACK_POLL_INTERVAL: Duration = EVENT_WRITE_DEADLINE;
/// Diagnostic message-count threshold only; never rejects or throttles enqueue.
const RELIABLE_QUEUE_WARNING_MESSAGES: usize = 4096;

#[derive(Debug)]
pub enum WriterOutcome {
    Completed,
    Timeout,
    Io(String),
}

/// Build an independently-owned copy of an outcome without adding a `Clone`
/// impl to the wire-adjacent [`WriterOutcome`] enum itself.
fn duplicate_outcome(outcome: &WriterOutcome) -> WriterOutcome {
    match outcome {
        WriterOutcome::Completed => WriterOutcome::Completed,
        WriterOutcome::Timeout => WriterOutcome::Timeout,
        WriterOutcome::Io(message) => WriterOutcome::Io(message.clone()),
    }
}

/// One coalescable stdout event. Reliable lifecycle/control events are never
/// coalescable, so this closed set is the only input
/// [`EventWriterHandle::publish_coalesced_with`] accepts.
#[derive(Clone, Debug)]
pub enum CoalescedEvent {
    /// `metrics_snapshot`.
    MetricsSnapshot(MetricsSnapshotV2),
    /// `phase_progress` (boxed: several times larger than the others).
    PhaseProgress(Box<PhaseProgressV2>),
    /// `live_metrics`.
    LiveMetrics(LiveMetricsV2),
    /// `worker_status`.
    WorkerStatus(WorkerStatusV2),
    /// `gpu_telemetry`.
    GpuTelemetry(GpuTelemetryV2),
}

impl From<MetricsSnapshotV2> for CoalescedEvent {
    fn from(event: MetricsSnapshotV2) -> Self {
        Self::MetricsSnapshot(event)
    }
}

impl From<PhaseProgressV2> for CoalescedEvent {
    fn from(event: PhaseProgressV2) -> Self {
        Self::PhaseProgress(Box::new(event))
    }
}

impl From<LiveMetricsV2> for CoalescedEvent {
    fn from(event: LiveMetricsV2) -> Self {
        Self::LiveMetrics(event)
    }
}

impl From<WorkerStatusV2> for CoalescedEvent {
    fn from(event: WorkerStatusV2) -> Self {
        Self::WorkerStatus(event)
    }
}

impl From<GpuTelemetryV2> for CoalescedEvent {
    fn from(event: GpuTelemetryV2) -> Self {
        Self::GpuTelemetry(event)
    }
}

/// The independent coalescing target of one [`CoalescedEvent`]: one slot per
/// snapshot/live-metrics scope, one per phase identity for progress, and one
/// each for the worker and GPU tables.
#[derive(Clone, Debug, PartialEq)]
enum CoalescingKey {
    MetricsSnapshot(SnapshotScopeV2),
    PhaseProgress {
        phase_index: u32,
        phase_name: String,
    },
    LiveMetrics(SnapshotScopeV2),
    WorkerStatus,
    GpuTelemetry,
}

impl CoalescedEvent {
    fn key(&self) -> CoalescingKey {
        match self {
            Self::MetricsSnapshot(event) => CoalescingKey::MetricsSnapshot(event.scope.clone()),
            Self::PhaseProgress(event) => CoalescingKey::PhaseProgress {
                phase_index: event.phase_index,
                phase_name: event.phase_name.clone(),
            },
            Self::LiveMetrics(event) => CoalescingKey::LiveMetrics(event.scope.clone()),
            Self::WorkerStatus(_) => CoalescingKey::WorkerStatus,
            Self::GpuTelemetry(_) => CoalescingKey::GpuTelemetry,
        }
    }

    fn revision(&self) -> u64 {
        match self {
            Self::MetricsSnapshot(event) => event.revision,
            Self::PhaseProgress(event) => event.revision,
            Self::LiveMetrics(event) => event.revision,
            Self::WorkerStatus(event) => event.revision,
            Self::GpuTelemetry(event) => event.revision,
        }
    }

    fn sequence(&self) -> u64 {
        match self {
            Self::MetricsSnapshot(event) => event.sequence,
            Self::PhaseProgress(event) => event.sequence,
            Self::LiveMetrics(event) => event.sequence,
            Self::WorkerStatus(event) => event.sequence,
            Self::GpuTelemetry(event) => event.sequence,
        }
    }
}

impl Serialize for CoalescedEvent {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::MetricsSnapshot(event) => event.serialize(serializer),
            Self::PhaseProgress(event) => event.serialize(serializer),
            Self::LiveMetrics(event) => event.serialize(serializer),
            Self::WorkerStatus(event) => event.serialize(serializer),
            Self::GpuTelemetry(event) => event.serialize(serializer),
        }
    }
}

/// Retains at most one unsent [`CoalescedEvent`] per [`CoalescingKey`].
/// The key cardinality is always small (run scope, a handful of phases, two
/// tables), so a linear-scan `Vec` keyed by `PartialEq` is the simplest
/// correct representation without adding `Hash`/`Ord` to wire DTOs.
///
/// `None` and `Some(Vec::new())` are equivalent ("nothing retained");
/// `None` is only the lazy initial state so [`CoalescingSlot`]'s single
/// field can still be constructed as `Mutex::new(None)`.
///
/// A latest-value cache: every critical section is a single `Vec` edit that
/// cannot leave a torn entry, so it uses non-poisoning `parking_lot`.
struct CoalescingSlot {
    latest: parking_lot::Mutex<Option<Vec<(CoalescingKey, CoalescedEvent)>>>,
}

impl CoalescingSlot {
    /// Offer an event, replacing any unsent value for the same key. Rejects
    /// (returns `false`) an event whose revision is not strictly newer than
    /// the retained one for that key.
    fn publish(&self, event: CoalescedEvent) -> bool {
        let key = event.key();
        let mut guard = self.latest.lock();
        let retained = guard.get_or_insert_with(Vec::new);
        if let Some(index) = retained.iter().position(|(existing, _)| *existing == key) {
            if event.revision() <= retained[index].1.revision() {
                return false;
            }
            retained[index].1 = event;
        } else {
            retained.push((key, event));
        }
        true
    }

    /// Whether any scope currently retains an unsent snapshot.
    fn has_pending(&self) -> bool {
        let guard = self.latest.lock();
        guard.as_ref().is_some_and(|scopes| !scopes.is_empty())
    }

    /// Under one critical section, decide whether the lowest-sequence
    /// retained snapshot (across every scope) should be written ahead of
    /// `reliable_sequence`, and if so remove and return it.
    ///
    /// Deciding and removing in the same lock acquisition is required for
    /// correctness: splitting this into a separate peek followed by a
    /// separate take would let a concurrent `publish` race in between them,
    /// so the take could return a *different* (newer) snapshot than the one
    /// the ordering decision was actually made against — emitting it ahead
    /// of a lower-sequence reliable event that had correctly "won" the
    /// original comparison. A single locked read-decide-remove closes that
    /// window entirely.
    fn take_if_next(&self, reliable_sequence: Option<u64>) -> Option<CoalescedEvent> {
        let mut guard = self.latest.lock();
        let retained = guard.as_mut()?;
        let (index, candidate) = retained
            .iter()
            .enumerate()
            .min_by_key(|(_, (_, event))| event.sequence())?;
        let should_take = match reliable_sequence {
            Some(reliable_sequence) => candidate.1.sequence() < reliable_sequence,
            None => true,
        };
        should_take.then(|| retained.remove(index).1)
    }

    /// Discard every retained snapshot, across every scope, unwritten. Used
    /// once the terminal frame becomes authoritative.
    fn discard_all(&self) {
        if let Some(scopes) = self.latest.lock().as_mut() {
            scopes.clear();
        }
    }
}

/// One terminal handoff: the wire payload plus the ack channel `finish`
/// blocks on for its outcome, sent through [`EventWriterHandle`]'s terminal
/// channel.
struct TerminalHandoff {
    terminal: RunTerminalV2,
    ack: Sender<WriterOutcome>,
}

/// The frontend handle used by execution code to enqueue events. Cloneable
/// and cheap; the writer thread owns the only receivers.
#[derive(Clone)]
pub struct EventWriterHandle {
    reliable: Sender<RunEventV2>,
    /// Maximum sampled post-enqueue message count, shared by this writer's handles.
    reliable_high_water: Arc<AtomicUsize>,
    coalescing: Arc<CoalescingSlot>,
    terminal: Sender<TerminalHandoff>,
    final_outcome: Arc<parking_lot::Mutex<Option<WriterOutcome>>>,
    /// Held while any event's sequence is taken and the event handed over
    /// (reliable, coalesced, and the terminal), and by the writer while it
    /// chooses between the reliable queue and a coalesced frame, so events
    /// reach stdout in sequence order whichever thread stamped them.
    stamp: Arc<Mutex<()>>,
    /// Set (under `stamp`) once the terminal is stamped: later events would
    /// be numbered after it, so they are refused.
    closed: Arc<AtomicBool>,
}

/// The reliable queue, locked for stamping: events queued through one guard
/// enter the queue in the order of the sequences taken while it is held,
/// before the writer can choose a later-stamped coalesced frame.
pub struct ReliableQueue<'a> {
    handle: &'a EventWriterHandle,
    _stamp: MutexGuard<'a, ()>,
}

impl ReliableQueue<'_> {
    /// Enqueue a lifecycle/control-result event whose sequence was taken
    /// while this guard is held. The queue is unbounded, so enqueueing never
    /// blocks or drops: bounding it would distort the measured run. Errs only
    /// with the writer's recorded outcome once the writer has exited. Once
    /// the terminal is stamped the event is dropped (it would follow it).
    pub fn enqueue(&self, event: RunEventV2) -> Result<(), WriterOutcome> {
        if self.handle.closed.load(Ordering::Acquire) {
            // An expected race at the end of a run (a control arriving as the
            // run finishes), not a failure: the terminal already went out.
            tracing::debug!(
                sequence = event.sequence(),
                "event after the terminal dropped"
            );
            return Ok(());
        }
        self.handle
            .reliable
            .send(event)
            .map_err(|_| self.handle.recorded_outcome())?;
        // A concurrent drain can escape this sample: this is not an exact
        // peak, byte budget, age, or sustained-growth measurement.
        let queued = self.handle.reliable.len();
        let previous = self
            .handle
            .reliable_high_water
            .fetch_max(queued, Ordering::Relaxed);
        if previous < RELIABLE_QUEUE_WARNING_MESSAGES && queued >= RELIABLE_QUEUE_WARNING_MESSAGES {
            tracing::warn!(
                sampled_stdout_reliable_queue_message_high_water = queued,
                diagnostic_threshold_messages = RELIABLE_QUEUE_WARNING_MESSAGES,
                "stdout reliable queue diagnostic threshold crossed; queue remains unbounded"
            );
        }
        Ok(())
    }
}

impl EventWriterHandle {
    /// Lock the reliable queue for stamping: take each event's sequence and
    /// enqueue it while the guard is held.
    pub fn lock_reliable(&self) -> ReliableQueue<'_> {
        ReliableQueue {
            handle: self,
            _stamp: self.stamp.lock().unwrap_or_else(PoisonError::into_inner),
        }
    }

    /// Take the next sequence from `sequencer`, build the event with it, and
    /// enqueue it, as one step with respect to the writer.
    pub fn enqueue_reliable_with(
        &self,
        sequencer: &Sequencer,
        build: impl FnOnce(u64) -> RunEventV2,
    ) -> Result<(), WriterOutcome> {
        let queue = self.lock_reliable();
        queue.enqueue(build(sequencer.next()))
    }

    /// Take the next sequence from `sequencer`, build the coalescable event
    /// with it, and offer it, as one step with respect to the writer (under
    /// the stamp lock, like a reliable event). The offer replaces any unsent
    /// value for the same coalescing key and is rejected (`false`) when its
    /// revision is not strictly newer than the retained one. Build anything
    /// expensive before the call: `build` runs under the lock.
    pub fn publish_coalesced_with<E: Into<CoalescedEvent>>(
        &self,
        sequencer: &Sequencer,
        build: impl FnOnce(u64) -> E,
    ) -> bool {
        let _stamp = self.stamp.lock().unwrap_or_else(PoisonError::into_inner);
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        self.coalescing.publish(build(sequencer.next()).into())
    }

    /// Offer an already-stamped coalescable event (tests).
    #[cfg(test)]
    pub fn publish_coalesced(&self, event: impl Into<CoalescedEvent>) -> bool {
        self.coalescing.publish(event.into())
    }

    fn recorded_outcome(&self) -> WriterOutcome {
        self.final_outcome
            .lock()
            .as_ref()
            .map(duplicate_outcome)
            .unwrap_or_else(|| {
                WriterOutcome::Io("event writer exited without a recorded outcome".to_owned())
            })
    }

    /// Write `terminal` last: stamp it with the next sequence from
    /// `sequencer` under the stamp lock and close the handle there, so every
    /// event already stamped is numbered below it and none can follow it.
    /// The writer then drains the reliable queue in sequence order, discards
    /// any pending coalesced snapshots, and writes the terminal. Blocks until
    /// that write completes or the writer exits (each frame write is bounded
    /// by the per-frame write deadline, so the wait is progress-bounded).
    pub fn finish(&self, sequencer: &Sequencer, mut terminal: RunTerminalV2) -> WriterOutcome {
        let handoff = {
            let _stamp = self.stamp.lock().unwrap_or_else(PoisonError::into_inner);
            terminal.sequence = sequencer.next();
            self.closed.store(true, Ordering::Release);
            terminal
        };
        self.finish_stamped(handoff)
    }

    /// Inspect the actual coalescing slot without changing writer locking or stamping.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn has_pending_coalesced_for_probe(&self) -> bool {
        self.coalescing.has_pending()
    }

    /// Exercise the actual stamped-terminal handoff without changing its ownership.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn finish_stamped_for_probe(&self, terminal: RunTerminalV2) -> WriterOutcome {
        self.finish_stamped(terminal)
    }

    /// Hand over an already-stamped terminal (tests that fix sequences).
    pub fn finish_stamped(&self, terminal: RunTerminalV2) -> WriterOutcome {
        let (ack_tx, ack_rx) = bounded(1);
        let handoff = TerminalHandoff {
            terminal,
            ack: ack_tx,
        };
        if self.terminal.send(handoff).is_err() {
            return self.recorded_outcome();
        }
        loop {
            match ack_rx.recv_timeout(FINISH_ACK_POLL_INTERVAL) {
                Ok(outcome) => return outcome,
                Err(RecvTimeoutError::Disconnected) => return self.recorded_outcome(),
                Err(RecvTimeoutError::Timeout) => {
                    // A long drain is healthy while the writer lives; only a
                    // writer that already exited (its handoff stranded) ends
                    // the wait. The writer acks before recording its outcome.
                    let exited = self.final_outcome.lock().is_some();
                    if exited {
                        return ack_rx
                            .try_recv()
                            .unwrap_or_else(|_| self.recorded_outcome());
                    }
                }
            }
        }
    }
}

/// Writer-thread-owned receiver half, paired with one [`EventWriterHandle`]
/// by [`spawn`]. Nothing outside this module reconstructs one from parts.
pub struct EventWriter {
    reliable: Receiver<RunEventV2>,
    coalescing: Arc<CoalescingSlot>,
    /// Shared with every handle; see [`EventWriterHandle`]'s `stamp`.
    stamp: Arc<Mutex<()>>,
    terminal: Receiver<TerminalHandoff>,
    final_outcome: Arc<parking_lot::Mutex<Option<WriterOutcome>>>,
    write_deadline: Duration,
}

/// Spawn the dedicated stdout event-writer thread.
///
/// `clock` is accepted to match this crate's Clock-injection convention for
/// spawned execution threads, but the writer deliberately does not read it:
/// [`EVENT_WRITE_DEADLINE`] bounds a real pipe write, an I/O deadline
/// enforced with real wall-clock `recv_timeout`, not a simulated
/// measurement.
/// The writer thread performs no cadence/interval logic that would need
/// virtual time.
///
/// `write_deadline` bounds every individual frame write; production callers
/// must pass [`EVENT_WRITE_DEADLINE`] itself. It is a parameter (rather than
/// `write_frame` always reading the constant directly) solely so an
/// integration test can inject a much shorter deadline against a genuinely
/// stalled pipe and observe [`WriterOutcome::Timeout`] deterministically in
/// well under [`EVENT_WRITE_DEADLINE`]'s real 5 seconds — see
/// `aiperf::execute_mode`'s `event_write_deadline` for the
/// test-only environment-variable override that supplies this at the one
/// production call site.
pub fn spawn<W, C>(
    writer: W,
    _clock: C,
    write_deadline: Duration,
) -> (EventWriterHandle, JoinHandle<WriterOutcome>)
where
    W: Write + Send + 'static,
    C: Clock + 'static,
{
    let (reliable_tx, reliable_rx) = unbounded();
    let (terminal_tx, terminal_rx) = bounded(1);
    let coalescing = Arc::new(CoalescingSlot {
        latest: parking_lot::Mutex::new(None),
    });
    let final_outcome = Arc::new(parking_lot::Mutex::new(None));
    let stamp = Arc::new(Mutex::new(()));
    let handle = EventWriterHandle {
        reliable: reliable_tx,
        reliable_high_water: Arc::default(),
        coalescing: coalescing.clone(),
        terminal: terminal_tx,
        final_outcome: final_outcome.clone(),
        stamp: Arc::clone(&stamp),
        closed: Arc::default(),
    };
    let state = EventWriter {
        reliable: reliable_rx,
        coalescing,
        stamp,
        terminal: terminal_rx,
        final_outcome,
        write_deadline,
    };
    let reliable_high_water = Arc::clone(&handle.reliable_high_water);
    let join = thread::spawn(move || {
        let outcome = state.run(writer);
        tracing::debug!(
            sampled_stdout_reliable_queue_message_high_water =
                reliable_high_water.load(Ordering::Relaxed),
            "stdout reliable queue final diagnostic sample"
        );
        outcome
    });
    (handle, join)
}

impl EventWriter {
    /// Drive the writer thread until the terminal frame is written, a
    /// deadline expires, or an I/O error is hit.
    fn run<W: Write + Send + 'static>(self, writer: W) -> WriterOutcome {
        let io = IoActor::spawn(writer);
        let outcome = self.run_loop(&io);
        // Only join the I/O actor once every write it was asked to perform
        // actually completed: on `Timeout`/`Io` the actor may still be
        // blocked inside `write_all`, and joining it would trade a bounded
        // write deadline for an unbounded shutdown wait. `Completed` covers
        // both the ordinary exit and a drain that recovered by delivering the
        // terminal after a reliable frame timed out -- in either case the
        // actor acknowledged the last frame it was handed, so it is back in
        // `recv` and the join cannot block on a hung write.
        if matches!(outcome, WriterOutcome::Completed) {
            io.shutdown();
        } else if let Ok(handoff) = self.terminal.recv_timeout(FINAL_TERMINAL_DRAIN_WINDOW) {
            // Backstop for the one window
            // [`EventWriter::terminal_after_write_failure`] cannot cover: a
            // `finish()` handoff that lands just after that call's own grace
            // window closed. A handoff buffered in this now-abandoned channel
            // is otherwise only dropped once every `EventWriterHandle` clone's
            // `terminal: Sender<TerminalHandoff>` is gone -- but a duplex
            // session's control-reader thread holds its own clone for the
            // run's whole duration (by design: it is "deliberately never
            // joined" and may legitimately still be blocked reading stdin),
            // so without this, `finish()`'s `ack_rx.recv_timeout` would have
            // no sender left to observe a disconnect and would block for the
            // full `FINISH_ACK_POLL_INTERVAL` instead of returning
            // promptly with this thread's real outcome. The terminal frame
            // itself is not attempted here: the write that failed already
            // ended this thread's chance to append it.
            let _ = handoff.ack.send(duplicate_outcome(&outcome));
        }
        *self.final_outcome.lock() = Some(duplicate_outcome(&outcome));
        outcome
    }

    fn run_loop(&self, io: &IoActor) -> WriterOutcome {
        let mut pending_reliable: Option<RunEventV2> = None;
        let mut reliable_closed = false;

        loop {
            // A terminal drains whatever reliable events are still queued.
            match self.terminal.try_recv() {
                Ok(handoff) => return self.drain_and_finish(pending_reliable, handoff, io),
                Err(TryRecvError::Disconnected) => {
                    if reliable_closed
                        && pending_reliable.is_none()
                        && !self.coalescing.has_pending()
                    {
                        // Every handle clone was dropped without a call to
                        // `finish`. Nothing more can ever arrive: exit
                        // gracefully rather than spin.
                        return WriterOutcome::Completed;
                    }
                }
                Err(TryRecvError::Empty) => {}
            }

            // Under the stamp lock every event stamped so far, reliable or
            // coalesced, is already queued or offered (producers stamp and
            // hand over under it), so the reliable re-check below finds the
            // lowest pending reliable sequence, and `take_if_next` decides
            // and takes the coalesced side against it in one locked call.
            let stamp = self.stamp.lock().unwrap_or_else(PoisonError::into_inner);
            if pending_reliable.is_none() && !reliable_closed {
                match self.reliable.try_recv() {
                    Ok(event) => pending_reliable = Some(event),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => reliable_closed = true,
                }
            }
            let reliable_sequence = pending_reliable.as_ref().map(RunEventV2::sequence);
            let next_coalesced = self.coalescing.take_if_next(reliable_sequence);
            drop(stamp);
            if let Some(snapshot) = next_coalesced {
                if let Err(outcome) = write_frame(io, &snapshot, self.write_deadline) {
                    return self.terminal_after_write_failure(io, None, outcome);
                }
                continue;
            }

            if let Some(event) = pending_reliable.take() {
                if let Err(outcome) = write_frame(io, &event, self.write_deadline) {
                    return self.terminal_after_write_failure(io, None, outcome);
                }
                continue;
            }

            // Nothing ready on either side.
            if reliable_closed {
                // Only the terminal handoff can still arrive; block on it
                // directly instead of polling.
                match self.terminal.recv() {
                    Ok(handoff) => return self.drain_and_finish(None, handoff, io),
                    Err(_) => return WriterOutcome::Completed,
                }
            }
            match self.reliable.recv_timeout(IDLE_POLL_INTERVAL) {
                Ok(event) => pending_reliable = Some(event),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => reliable_closed = true,
            }
        }
    }

    /// Drain whatever reliable events are already buffered — including one
    /// already popped off the channel for the pending sequence comparison —
    /// write them in sequence order, discard any pending coalesced
    /// snapshot, then write `terminal` last. Reports the final outcome back
    /// through `handoff.ack` for `EventWriterHandle::finish` and returns it
    /// as this thread's own exit value.
    fn drain_and_finish(
        &self,
        pending_reliable: Option<RunEventV2>,
        handoff: TerminalHandoff,
        io: &IoActor,
    ) -> WriterOutcome {
        let mut buffered: Vec<RunEventV2> = pending_reliable.into_iter().collect();
        while let Ok(event) = self.reliable.try_recv() {
            buffered.push(event);
        }
        buffered.sort_by_key(RunEventV2::sequence);

        let mut failure: Option<WriterOutcome> = None;
        for event in &buffered {
            if let Err(outcome) = write_frame(io, event, self.write_deadline) {
                failure = Some(outcome);
                break;
            }
        }
        if let Some(failure) = failure {
            return self.terminal_after_write_failure(io, Some(handoff), failure);
        }

        // The terminal frame is authoritative from here on; every snapshot
        // still retained in the coalescing slot, for every scope, is
        // superseded and discarded unwritten.
        self.coalescing.discard_all();

        let outcome = match write_frame(io, &handoff.terminal, self.write_deadline) {
            Ok(()) => WriterOutcome::Completed,
            Err(outcome) => outcome,
        };
        let _ = handoff.ack.send(duplicate_outcome(&outcome));
        outcome
    }

    /// A frame write failed on the writer loop. The terminal frame is the
    /// run's authoritative outcome -- the parent cannot report the run at all
    /// without it, and otherwise sees only a closed stdout and raises
    /// `native execution child closed stdout before run_terminal` -- so
    /// attempt it once before giving up, but only while the stream is still
    /// trustworthy.
    ///
    /// Two conditions must hold for that attempt to be sound, and each is
    /// enforced by a different owner:
    ///
    /// * The failure must be a deadline expiry ([`WriterOutcome::Timeout`]),
    ///   not a sink rejection. A `Timeout` means the deadline elapsed while
    ///   the write was still in flight: the sink may still be alive, and a
    ///   terminal write that then succeeds proves it was, because the same
    ///   sink that rejected the earlier frame would reject this one too. An
    ///   `Io` failure is the sink itself rejecting the bytes, so a partial
    ///   frame may already be on the wire; appending the terminal would
    ///   splice it into that partial frame, and the parent's strict line
    ///   decoder would lose both. That is the design's "a partial
    ///   frame makes the stream untrustworthy" rule, and it is why an `Io`
    ///   failure is returned untouched, with no terminal attempt. The owned
    ///   handoff is still acknowledged with that real failure before the
    ///   return -- see the early-return arm below for why dropping it would
    ///   misreport the sink's error.
    /// * No write may have failed on this sink at all. [`IoActor`] enforces
    ///   that structurally: once a write fails it refuses every later write,
    ///   so a `Timeout` that is only resolved as a failed write when the
    ///   actor finally returns cannot be followed by terminal bytes either.
    ///
    /// `handoff` is the terminal already taken off the channel, when the
    /// caller has one ([`EventWriter::drain_and_finish`]); otherwise a
    /// `finish()` call already in flight -- or one that lands inside
    /// [`FINAL_TERMINAL_DRAIN_WINDOW`] -- is taken here. Returns `Completed`
    /// when the terminal landed, so that this thread's exit value, the
    /// outcome recorded for later [`EventWriterHandle::recorded_outcome`]
    /// reads, and the ack `finish()` observes all agree.
    fn terminal_after_write_failure(
        &self,
        io: &IoActor,
        handoff: Option<TerminalHandoff>,
        failure: WriterOutcome,
    ) -> WriterOutcome {
        if !matches!(failure, WriterOutcome::Timeout) {
            // No terminal attempt: the sink rejected these bytes, so the
            // stream may already hold a partial frame. The handoff the caller
            // already took off the channel is still owned here, though, and
            // its `ack` is exactly what `finish()` is blocked on. Dropping it
            // would disconnect the ack channel and make `finish()` fall back
            // to `recorded_outcome()` before `run` has published one, so
            // `finish()` would report a fabricated
            // "event writer exited without a recorded outcome" instead of the
            // sink's real error. Ack the true failure and drop only the frame.
            if let Some(handoff) = handoff {
                let _ = handoff.ack.send(duplicate_outcome(&failure));
            }
            return failure;
        }
        let handoff = match handoff {
            Some(handoff) => Some(handoff),
            None => self.terminal.recv_timeout(FINAL_TERMINAL_DRAIN_WINDOW).ok(),
        };
        let Some(handoff) = handoff else {
            return failure;
        };
        // The terminal frame is authoritative from here on; every snapshot
        // still retained in the coalescing slot, for every scope, is
        // superseded and discarded unwritten.
        self.coalescing.discard_all();
        match write_frame(io, &handoff.terminal, self.write_deadline) {
            Ok(()) => {
                let _ = handoff.ack.send(WriterOutcome::Completed);
                WriterOutcome::Completed
            }
            Err(terminal_failure) => {
                let _ = handoff.ack.send(duplicate_outcome(&terminal_failure));
                terminal_failure
            }
        }
    }
}

fn write_frame<T: Serialize>(
    io: &IoActor,
    value: &T,
    write_deadline: Duration,
) -> Result<(), WriterOutcome> {
    let mut bytes =
        serde_json::to_vec(value).map_err(|error| WriterOutcome::Io(error.to_string()))?;
    bytes.push(b'\n');
    io.write_with_deadline(bytes, write_deadline)
}

/// Owns the wrapped writer for the writer thread's whole lifetime and
/// performs every frame write on its own OS thread, so a hung `write_all`
/// blocks only this actor, never the writer loop that times it via
/// [`EVENT_WRITE_DEADLINE`].
struct IoActor {
    job: Sender<(u64, Vec<u8>)>,
    done: Receiver<(u64, Result<(), String>)>,
    next_job: AtomicU64,
    handle: JoinHandle<()>,
}

impl IoActor {
    fn spawn<W: Write + Send + 'static>(mut writer: W) -> Self {
        let (job_tx, job_rx) = bounded::<(u64, Vec<u8>)>(0);
        // Unbounded, so the actor never parks reporting a completion the writer
        // loop has already stopped waiting for. Completions carry their job id
        // and the loop discards any that is not the one it is waiting on, so a
        // stale completion can neither wedge the actor nor be mistaken for a
        // later write's result.
        let (done_tx, done_rx) = unbounded::<(u64, Result<(), String>)>();
        let handle = thread::spawn(move || {
            // Once a write to this sink has failed, the sink is unusable and
            // the stream may already hold a partial frame. Refuse every later
            // write rather than append bytes after that partial frame: this is
            // what lets the writer loop attempt a terminal frame after a
            // deadline expiry without ever splicing it into a half-written
            // line -- see `EventWriter::terminal_after_write_failure`.
            let mut poisoned = false;
            while let Ok((id, bytes)) = job_rx.recv() {
                let result = if poisoned {
                    Err("event writer stream poisoned by an earlier failed write".to_string())
                } else {
                    let result = writer
                        .write_all(&bytes)
                        .and_then(|()| writer.flush())
                        .map_err(|error| error.to_string());
                    poisoned = result.is_err();
                    result
                };
                if done_tx.send((id, result)).is_err() {
                    break;
                }
            }
        });
        Self {
            job: job_tx,
            done: done_rx,
            next_job: AtomicU64::new(0),
            handle,
        }
    }

    /// Hand off one complete frame and wait up to `deadline` for it to land.
    /// A write that never returns leaves the actor thread blocked
    /// indefinitely; this call still returns `Err(WriterOutcome::Timeout)`
    /// on schedule because the deadline is enforced on the completion
    /// channel, never on the write itself. A dropped completion channel
    /// (the actor thread terminated, e.g. panicked) is reported as `Io`,
    /// not `Timeout` — the deadline never actually elapsed in that case.
    ///
    /// One frame gets one `deadline`, covering both the handoff to the actor
    /// and the wait for that frame's completion — not one `deadline` each.
    /// Every frame keeps this finite budget even though terminal draining has
    /// no aggregate queue-length deadline; healthy progress may drain any
    /// number of buffered reliable frames.
    fn write_with_deadline(&self, bytes: Vec<u8>, deadline: Duration) -> Result<(), WriterOutcome> {
        let started = Instant::now();
        // The handoff itself is bounded. `job` is a rendezvous channel, so a
        // plain `send` blocks until the actor returns to `recv()` -- and after
        // a timed-out write the actor is still inside `write_all` on the
        // stalled pipe, so it may never return. An unbounded send here would
        // hang the writer loop instead of failing it on schedule, which is
        // exactly what a second write attempt after a deadline needs to avoid.
        // A healthy actor is always waiting, so the send still completes
        // immediately on the normal path.
        let id = self.next_job.fetch_add(1, Ordering::Relaxed);
        match self
            .job
            .send_timeout((id, bytes), deadline.saturating_sub(started.elapsed()))
        {
            Ok(()) => {}
            Err(crossbeam_channel::SendTimeoutError::Timeout(_)) => {
                return Err(WriterOutcome::Timeout);
            }
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => {
                return Err(WriterOutcome::Io(
                    "event writer I/O actor thread terminated".to_string(),
                ));
            }
        }
        // Accept only this job's completion. `job` is a rendezvous channel, so
        // the actor is back at `recv()` -- and has therefore already sent the
        // completion for any earlier job -- before this job's handoff can
        // succeed: at most one stale completion can ever be waiting here. The
        // loop still discards rather than assumes, and every wait draws on the
        // same remaining budget, so a stale completion can neither be mistaken
        // for this write's result nor extend this frame's wait past its one
        // `deadline`.
        loop {
            match self
                .done
                .recv_timeout(deadline.saturating_sub(started.elapsed()))
            {
                Ok((done_id, Ok(()))) if done_id == id => return Ok(()),
                Ok((done_id, Err(message))) if done_id == id => {
                    return Err(WriterOutcome::Io(message));
                }
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => return Err(WriterOutcome::Timeout),
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(WriterOutcome::Io(
                        "event writer I/O actor thread terminated".to_string(),
                    ));
                }
            }
        }
    }

    /// Close the job channel and join. Only called once every write this
    /// actor was asked to perform has already completed, so the actor is
    /// guaranteed to be idle in `job_rx.recv()` and this never blocks on a
    /// hung write.
    fn shutdown(self) {
        drop(self.job);
        let _ = self.handle.join();
    }
}

/// Test-only construction surface for an in-memory [`EventWriterHandle`].
///
/// `EventWriterHandle`'s fields are private to this module and every real
/// caller obtains one from [`spawn`], which also stands up the dedicated
/// writer thread and its stdout sink. Tests of code that only ever
/// *enqueues* events (never calls `finish`), such as the stdin control-reader
/// thread, don't need that thread or a real writer — just a handle
/// whose reliable queue they can inspect afterward.
#[cfg(any(test, feature = "test-util"))]
pub mod test_support {
    use super::{CoalescedEvent, CoalescingSlot, EventWriterHandle};
    use crossbeam_channel::{Receiver, bounded, unbounded};
    use std::sync::{Arc, Mutex};

    /// Build a standalone [`EventWriterHandle`] backed by its own unbounded
    /// reliable-queue channel, paired with the receiving half so a test can
    /// inspect what was enqueued.
    ///
    /// The returned `Receiver` is drained with `try_iter()`/`try_recv()`
    /// *after* the code under test returns, never from a separate collector
    /// thread: `enqueue_reliable`'s `send` lands in the channel's own
    /// buffer synchronously, independent of whether anything is
    /// receiving, so there is nothing to race — a background thread here
    /// would only add a nondeterministic scheduling window with no benefit.
    pub fn recording_handle() -> (
        EventWriterHandle,
        Receiver<aiperf_core::protocol::runner_v2::event::RunEventV2>,
    ) {
        let (reliable_tx, reliable_rx) = unbounded();
        let (terminal_tx, _terminal_rx) = bounded(1);
        let handle = EventWriterHandle {
            reliable: reliable_tx,
            reliable_high_water: Arc::default(),
            coalescing: Arc::new(CoalescingSlot {
                latest: parking_lot::Mutex::new(None),
            }),
            terminal: terminal_tx,
            final_outcome: Arc::new(parking_lot::Mutex::new(None)),
            stamp: Arc::new(Mutex::new(())),
            closed: Arc::default(),
        };
        (handle, reliable_rx)
    }

    /// Inspect a recording handle's actual pending live observations before a
    /// terminal discards them. No writer thread competes with this test drain.
    pub fn drain_coalesced(handle: &EventWriterHandle) -> Vec<CoalescedEvent> {
        std::iter::from_fn(|| handle.coalescing.take_if_next(None)).collect()
    }
}

#[cfg(test)]
mod tests;
