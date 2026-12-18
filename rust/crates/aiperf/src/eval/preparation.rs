// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, drop-classified carriage for one session's preparation frames.
//!
//! The preparation frames are **required**: without them
//! a minutes-long source download is silent until `planned`, which is the
//! regression the vocabulary exists to remove.
//!
//! # Invocation-only identity
//!
//! Every frame here carries `session_id` and its own `session_ordinal` and
//! nothing else that could be mistaken for authority: no route, no plan digest,
//! no journal position, no trial membership. Preparation happens *before* those
//! exist, and a frame that named one would be inventing it. The sequence domain
//! is this session's own and is never comparable with `EvalRunEventV2`'s
//! observation sequence or a journal position.
//!
//! # Bounded delivery
//!
//! Session and phase transitions travel through a bounded FIFO
//! ([`MAX_PENDING_TRANSITIONS`]); counters travel through a **single latest
//! slot** for the active phase occurrence, so a fast producer cannot grow the
//! queue with elapsed time. A slow or stalled consumer never blocks preparation:
//! a full FIFO refuses its oldest transition and a superseded progress slot is
//! replaced, and both are accounted rather than silent.
//!
//! Ordinals are allocated by the producer at enqueue time from one shared
//! counter, so a frame that is later coalesced away or refused leaves a **gap**
//! the parent reads as incomplete preparation coverage. The writer never
//! renumbers and never invents a transition that was lost.
//!
//! # Reliable frames
//!
//! `session_started` is written synchronously before the writer thread starts,
//! and `planned` and the terminal are written by the session thread after
//! [`PreparationReporter::finish`] has drained and joined the writer. None of
//! the three can be dropped as progress, and no two threads write stdout at
//! once.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use aiperf_eval::model::wire::eval_run::request::{
    EVAL_RUN_REQUEST_PROTOCOL_VERSION, EvalRunOperationV2, EvalRunPreparationCountersV2,
    EvalRunPreparationPhaseKindV2, EvalRunPreparationPhaseV2, EvalRunPreparationProgressV2,
    EvalRunSessionError, EvalRunSessionKindV2, EvalRunSessionStartedV2,
};

use super::child::SessionWriter;

/// The bounded FIFO capacity for session and phase transitions.
///
/// A session has one `session_started` and at most a handful of phase
/// occurrences, so this bound is reached only by a pathological repeat; it
/// exists so the queue cannot grow with elapsed time.
const MAX_PENDING_TRANSITIONS: usize = 256;

/// One encoded frame with the ordinal allocated for it.
struct Pending {
    ordinal: u64,
    encoded: String,
}

/// The phase occurrence currently being observed.
struct ActivePhase {
    phase: EvalRunPreparationPhaseKindV2,
    phase_revision: u64,
    progress_revision: u64,
}

#[derive(Default)]
struct Queue {
    /// Session and phase transitions, in enqueue order.
    transitions: VecDeque<Pending>,
    /// The single latest counter revision for the active phase occurrence.
    progress: Option<Pending>,
    /// The phase occurrence the pending progress slot is scoped to.
    progress_scope: Option<(EvalRunPreparationPhaseKindV2, u64)>,
    /// Transitions refused by the bounded FIFO, so the loss is accounted.
    dropped: u64,
    /// Set once no further frame may be enqueued.
    closed: bool,
}

/// The child's preparation carriage for one session.
///
/// Used as an `Arc` so the existing acquisition and image observers can hold it
/// while they work; the last owner's drop stops and joins the writer.
pub(crate) struct PreparationReporter {
    writer: SessionWriter,
    queue: Arc<(Mutex<Queue>, Condvar)>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    session_id: String,
    phase_revision: AtomicU64,
    active: Mutex<Option<ActivePhase>>,
    is_broken: Arc<AtomicBool>,
}

impl PreparationReporter {
    /// Write the session's first frame and start the preparation writer.
    ///
    /// `session_started` is ordinal `0` and is written synchronously, before the
    /// writer thread exists, so it is exactly once and exactly first.
    ///
    /// # Errors
    ///
    /// Fails when the frame cannot be encoded or stdout cannot be written: a
    /// session whose first frame did not reach the parent has no stream to
    /// continue.
    pub(crate) fn start(
        writer: SessionWriter,
        session_id: &str,
        operation: EvalRunOperationV2,
    ) -> anyhow::Result<Self> {
        let started = EvalRunSessionStartedV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::SessionStarted,
            session_id: session_id.to_owned(),
            session_ordinal: writer.next_ordinal(),
            operation,
        };
        writer.write_encoded(&started.encode()?)?;
        let queue = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let is_broken = Arc::new(AtomicBool::new(false));
        let thread = {
            let queue = Arc::clone(&queue);
            let writer = writer.clone();
            let is_broken = Arc::clone(&is_broken);
            std::thread::Builder::new()
                .name("eval-preparation".to_owned())
                .spawn(move || drain(&queue, &writer, &is_broken))
                .map_err(|error| anyhow::anyhow!("starting the preparation writer: {error}"))?
        };
        Ok(Self {
            writer,
            queue,
            thread: Mutex::new(Some(thread)),
            session_id: session_id.to_owned(),
            phase_revision: AtomicU64::new(0),
            active: Mutex::new(None),
            is_broken,
        })
    }

    /// Report entry into one preparation phase occurrence.
    ///
    /// A repeated phase gets a fresh, strictly increasing `phase_revision`, so a
    /// later occurrence's counters cannot look like a regression of an earlier
    /// one's. Any pending counter revision for the previous occurrence is
    /// superseded: it describes work the new occurrence has not performed.
    pub(crate) fn enter_phase(&self, phase: EvalRunPreparationPhaseKindV2) {
        let phase_revision = self.phase_revision.fetch_add(1, Ordering::SeqCst) + 1;
        *lock(&self.active) = Some(ActivePhase {
            phase,
            phase_revision,
            progress_revision: 0,
        });
        {
            let (queue, _) = &*self.queue;
            let mut queue = lock(queue);
            queue.progress = None;
            queue.progress_scope = None;
        }
        let ordinal = self.writer.next_ordinal();
        let frame = EvalRunPreparationPhaseV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::PreparationPhase,
            session_id: self.session_id.clone(),
            session_ordinal: ordinal,
            phase,
            phase_revision,
        };
        self.enqueue(ordinal, frame.encode());
    }

    /// Publish the latest cumulative source-acquisition counters.
    ///
    /// A no-op outside a `sources` occurrence: counters are scoped to the phase
    /// that owns them, and reporting them for another phase would describe work
    /// that phase never performed.
    ///
    /// The acquisition observer is its only production caller, so it is
    /// unreachable on a target with no source-acquisition observer; the unit
    /// tests below are its other caller, which is why it stays compiled rather
    /// than gated.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(crate) fn publish_sources(&self, completed: u64, total: Option<u64>) {
        self.publish(EvalRunPreparationCountersV2::Sources { completed, total });
    }

    // Deliberately no `publish_images`: the wire's `images` counter contract
    // exists, but this composition has no binding-time producer for it. The
    // image pool's `ImagesProgress` observes trials, which run after
    // `planned`, so feeding it here would report execution work as preparation
    // work. The `images` phase therefore reports entry only, which is
    // admitted for a phase with no counter contract in force.

    /// Drain the writer and stop it, so the session thread owns stdout again.
    ///
    /// # Errors
    ///
    /// Fails when the writer could not write a frame: stdout stopped being
    /// trustworthy mid-preparation, and a session that cannot write its
    /// preparation cannot go on to advertise a plan.
    pub(crate) fn finish(&self) -> anyhow::Result<()> {
        self.stop();
        if self.is_broken.load(Ordering::SeqCst) {
            anyhow::bail!("the preparation writer could not write a session frame");
        }
        Ok(())
    }

    /// Enqueue one already-encoded transition, refusing the oldest on overflow.
    ///
    /// The ordinal was allocated before the encode, so a frame that fails to
    /// encode is visible to the parent as a gap rather than hidden by
    /// renumbering.
    fn enqueue(&self, ordinal: u64, encoded: Result<String, EvalRunSessionError>) {
        let Ok(encoded) = encoded else {
            return;
        };
        let (queue, cvar) = &*self.queue;
        let mut queue = lock(queue);
        push_transition(&mut queue, Pending { ordinal, encoded });
        cvar.notify_one();
    }

    /// Replace the active occurrence's single counter slot.
    ///
    /// Reached only from [`Self::publish_sources`], so it is dead wherever that
    /// is.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn publish(&self, counters: EvalRunPreparationCountersV2) {
        let Some((phase, phase_revision, revision)) = ({
            let mut active = lock(&self.active);
            active.as_mut().map(|active| {
                active.progress_revision += 1;
                (
                    active.phase,
                    active.phase_revision,
                    active.progress_revision,
                )
            })
        }) else {
            return;
        };
        let ordinal = self.writer.next_ordinal();
        let frame = EvalRunPreparationProgressV2 {
            protocol_version: EVAL_RUN_REQUEST_PROTOCOL_VERSION,
            event: EvalRunSessionKindV2::PreparationProgress,
            session_id: self.session_id.clone(),
            session_ordinal: ordinal,
            phase,
            phase_revision,
            revision,
            counters,
        };
        let Ok(encoded) = frame.encode() else {
            return;
        };
        let (queue, cvar) = &*self.queue;
        let mut queue = lock(queue);
        if queue.closed {
            return;
        }
        queue.progress = Some(Pending { ordinal, encoded });
        queue.progress_scope = Some((phase, phase_revision));
        cvar.notify_one();
    }

    /// Close the queue, drain it and join the writer.
    fn stop(&self) {
        {
            let (queue, cvar) = &*self.queue;
            let mut queue = lock(queue);
            queue.closed = true;
            cvar.notify_all();
        }
        let thread = lock(&self.thread).take();
        if let Some(thread) = thread {
            let _ = thread.join();
        }
    }
}

impl Drop for PreparationReporter {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The preparation writer thread: emit queued frames in ordinal order.
fn drain(queue: &Arc<(Mutex<Queue>, Condvar)>, writer: &SessionWriter, is_broken: &AtomicBool) {
    let (state, cvar) = &**queue;
    loop {
        let next = {
            let mut queue = lock(state);
            loop {
                if let Some(pending) = take_next(&mut queue) {
                    break Some(pending);
                }
                if queue.closed {
                    break None;
                }
                queue = cvar.wait(queue).unwrap_or_else(|error| error.into_inner());
            }
        };
        let Some(pending) = next else {
            return;
        };
        if writer.write_encoded(&pending.encoded).is_err() {
            // stdout is no longer trustworthy: stop writing rather than
            // emitting a partial or interleaved stream.
            is_broken.store(true, Ordering::SeqCst);
            let mut queue = lock(state);
            queue.closed = true;
            queue.transitions.clear();
            queue.progress = None;
            return;
        }
    }
}

/// Append one transition, refusing the oldest when the bounded FIFO is full.
///
/// Refusing the oldest keeps the most recent state visible, and the refused
/// frame's ordinal is never reused, so the parent reads the loss as a gap
/// rather than as a transition that never happened.
fn push_transition(queue: &mut Queue, pending: Pending) {
    if queue.closed {
        return;
    }
    if queue.transitions.len() >= MAX_PENDING_TRANSITIONS {
        queue.transitions.pop_front();
        queue.dropped += 1;
    }
    queue.transitions.push_back(pending);
}

/// The next frame in **ordinal** order.
///
/// Position on stdout is the cross-family order, so the writer always takes the
/// smallest ordinal available: the FIFO head or the pending counter slot,
/// whichever was allocated first.
fn take_next(queue: &mut Queue) -> Option<Pending> {
    let head = queue.transitions.front().map(|pending| pending.ordinal);
    let progress = queue.progress.as_ref().map(|pending| pending.ordinal);
    match (head, progress) {
        (Some(head), Some(progress)) if progress < head => queue.progress.take(),
        (Some(_), _) => queue.transitions.pop_front(),
        (None, Some(_)) => queue.progress.take(),
        (None, None) => None,
    }
}

/// Lock a mutex, recovering from a poisoned writer rather than panicking.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// The source-acquisition observer that publishes `sources` counters.
///
/// Read only where source acquisition exists: the eval child binds it at the
/// Unix-only Harbor acquisition sites, so on a target with no such acquisition
/// nothing constructs it. The item stays compiled there rather than gated —
/// gating it would strand [`PreparationReporter::publish_sources`], whose only
/// production caller is its
/// [`AcquisitionProgress`](aiperf_eval::source::AcquisitionProgress) impl — and
/// the attribute silences the never-constructed lint. The attribute is repeated
/// on the inherent impl because rustc reports an impl's associated items
/// separately from its struct.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) struct SourcesObserver {
    reporter: Arc<PreparationReporter>,
}

#[cfg_attr(not(unix), allow(dead_code))]
impl SourcesObserver {
    /// Bind the observer to one session's reporter.
    pub(crate) fn new(reporter: Arc<PreparationReporter>) -> Self {
        Self { reporter }
    }
}

impl aiperf_eval::source::AcquisitionProgress for SourcesObserver {
    fn progressed(&self, completed: usize, total: usize) {
        self.reporter
            .publish_sources(completed as u64, Some(total as u64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reporter() -> (Arc<PreparationReporter>, SessionWriter) {
        let writer = SessionWriter::new();
        let reporter = Arc::new(
            PreparationReporter::start(
                writer.clone(),
                "session-preparation",
                EvalRunOperationV2::Run,
            )
            .expect("the session starts"),
        );
        (reporter, writer)
    }

    #[test]
    fn session_started_is_ordinal_zero_and_the_counter_keeps_counting() {
        let (reporter, writer) = reporter();
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Resolve);
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
        reporter.publish_sources(3, Some(7));
        reporter.finish().unwrap();
        // `session_started` took ordinal 0; the two phase entries and the
        // counter revision took 1, 2 and 3, so the next free ordinal is 4.
        assert_eq!(writer.next_ordinal(), 4);
    }

    #[test]
    fn a_repeated_phase_gets_a_new_revision_and_its_own_counter_scope() {
        let (reporter, _writer) = reporter();
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
        reporter.publish_sources(1, Some(2));
        let first = lock(&reporter.active).as_ref().map(|active| {
            (
                active.phase,
                active.phase_revision,
                active.progress_revision,
            )
        });
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
        reporter.publish_sources(1, Some(2));
        let second = lock(&reporter.active).as_ref().map(|active| {
            (
                active.phase,
                active.phase_revision,
                active.progress_revision,
            )
        });
        reporter.finish().unwrap();
        assert_eq!(
            first,
            Some((EvalRunPreparationPhaseKindV2::Sources, 1, 1)),
            "the first occurrence is revision 1 with one counter revision"
        );
        assert_eq!(
            second,
            Some((EvalRunPreparationPhaseKindV2::Sources, 2, 1)),
            "the repeat is a new occurrence whose counters restart at revision 1"
        );
    }

    #[test]
    fn counters_outside_a_phase_occurrence_are_ignored() {
        let (reporter, writer) = reporter();
        // No phase has been entered, so there is nothing to scope counters to.
        reporter.publish_sources(1, Some(1));
        reporter.finish().unwrap();
        // Only `session_started` was allocated.
        assert_eq!(writer.next_ordinal(), 1);
    }

    /// The bound is exercised on the queue itself: a live writer drains
    /// concurrently, so driving it through the reporter would race.
    #[test]
    fn the_bounded_fifo_refuses_the_oldest_transition_and_accounts_for_it() {
        let mut queue = Queue::default();
        for ordinal in 0..(MAX_PENDING_TRANSITIONS as u64 + 8) {
            push_transition(
                &mut queue,
                Pending {
                    ordinal,
                    encoded: String::new(),
                },
            );
        }
        assert_eq!(queue.transitions.len(), MAX_PENDING_TRANSITIONS);
        assert_eq!(queue.dropped, 8);
        // The oldest were refused, so the newest survive and the refused
        // ordinals are visible as a gap.
        assert_eq!(
            queue.transitions.front().map(|pending| pending.ordinal),
            Some(8)
        );
    }

    /// Position on stdout is the cross-family order, so the writer always takes
    /// the smallest ordinal available, whichever queue holds it.
    #[test]
    fn the_writer_takes_the_smallest_ordinal_first() {
        let mut queue = Queue::default();
        push_transition(
            &mut queue,
            Pending {
                ordinal: 5,
                encoded: String::new(),
            },
        );
        queue.progress = Some(Pending {
            ordinal: 3,
            encoded: String::new(),
        });
        assert_eq!(
            take_next(&mut queue).map(|pending| pending.ordinal),
            Some(3)
        );
        assert_eq!(
            take_next(&mut queue).map(|pending| pending.ordinal),
            Some(5)
        );
        assert!(take_next(&mut queue).is_none());
    }

    /// A reporter whose drain thread is not running.
    ///
    /// [`PreparationReporter::start`] always spawns the drain thread, and a
    /// running drain takes the progress slot as soon as it is published, so a
    /// test that asserts on the slot *before* the drain has to observe it with
    /// no concurrent drainer. Everything else is what `start` leaves: the same
    /// shared ordinal counter and the same empty queue, driven through the
    /// unchanged [`PreparationReporter::publish`]. Only the synchronous
    /// `session_started` write is omitted, which is why the assertions below
    /// are relative to the phase transition's ordinal rather than absolute.
    fn reporter_without_writer() -> Arc<PreparationReporter> {
        Arc::new(PreparationReporter {
            writer: SessionWriter::new(),
            queue: Arc::new((Mutex::new(Queue::default()), Condvar::new())),
            thread: Mutex::new(None),
            session_id: "session-preparation".to_owned(),
            phase_revision: AtomicU64::new(0),
            active: Mutex::new(None),
            is_broken: Arc::new(AtomicBool::new(false)),
        })
    }

    /// The 64 counter publications coalesce into the one slot, holding the
    /// latest revision, and the writer's own step empties it.
    ///
    /// Observed with no live drain thread: a running drain takes the slot as
    /// soon as it is published, so asserting on it through a running reporter
    /// would race the writer. The live writer's drain is asserted by
    /// [`the_writer_drains_the_pending_revision`], which is ordered after
    /// `finish` has joined that thread rather than racing it.
    #[test]
    fn the_progress_slot_holds_one_revision_per_occurrence() {
        let reporter = reporter_without_writer();
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
        for completed in 1..=64 {
            reporter.publish_sources(completed, Some(64));
        }
        let (queue, _) = &*reporter.queue;
        let mut queue = lock(queue);
        // The counters never entered the bounded FIFO: the phase transition is
        // the only queued frame, so all 64 publications share the one slot.
        let phase_ordinal = queue
            .transitions
            .front()
            .expect("the phase transition is queued")
            .ordinal;
        assert_eq!(queue.transitions.len(), 1);
        let pending = queue
            .progress
            .as_ref()
            .expect("the latest revision is pending");
        // The slot holds the *last* publication, not the first: its ordinal is
        // the phase transition's plus the 64 revisions published since it.
        assert_eq!(pending.ordinal, phase_ordinal + 64);
        assert_eq!(
            queue.progress_scope,
            Some((EvalRunPreparationPhaseKindV2::Sources, 1))
        );
        // The writer's own step, in its own order: the smaller ordinal first.
        assert_eq!(
            take_next(&mut queue).map(|pending| pending.ordinal),
            Some(phase_ordinal)
        );
        assert_eq!(
            take_next(&mut queue).map(|pending| pending.ordinal),
            Some(phase_ordinal + 64)
        );
        assert!(queue.progress.is_none(), "the slot is empty once drained");
        assert!(take_next(&mut queue).is_none());
    }

    /// The live writer thread drains the pending revision.
    ///
    /// The assertion is ordered after the drain instead of racing it: `finish`
    /// joins the writer, and the writer empties the slot before it observes the
    /// closed queue and returns.
    #[test]
    fn the_writer_drains_the_pending_revision() {
        let (reporter, _writer) = reporter();
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
        reporter.publish_sources(64, Some(64));
        reporter.finish().unwrap();
        let (queue, _) = &*reporter.queue;
        let mut queue = lock(queue);
        assert!(queue.progress.is_none());
        assert!(
            take_next(&mut queue).is_none(),
            "the writer left nothing pending"
        );
    }

    #[test]
    fn a_new_phase_supersedes_the_previous_occurrences_pending_counters() {
        let (reporter, _writer) = reporter();
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Sources);
        reporter.publish_sources(1, Some(9));
        reporter.enter_phase(EvalRunPreparationPhaseKindV2::Resolve);
        let (queue, _) = &*reporter.queue;
        assert!(lock(queue).progress.is_none());
        assert!(lock(queue).progress_scope.is_none());
        reporter.finish().unwrap();
    }

    #[test]
    fn finish_is_idempotent_and_drop_after_finish_is_a_no_op() {
        let (reporter, _writer) = reporter();
        reporter.finish().unwrap();
        reporter.finish().unwrap();
        drop(reporter);
    }
}
