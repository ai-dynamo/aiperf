// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The local in-process transport for one eval run's `EvalRunEventV2` frames.
//!
//! [`EvalRunEventProducer`](super::observe_v2::EvalRunEventProducer) emits
//! encoded frames to an [`EvalRunEventSink`]. For a suite that runs in the
//! CLI parent — the only topology `aiperf eval run` has today — the honest
//! delivery is a bounded in-process channel of encoded frames: the frames
//! still cross the encode/decode boundary (the consumer decodes what the
//! producer encoded, and never sees the producer's own event value), the
//! queue is bounded, and a full or disconnected channel drops the frame
//! instead of blocking the scheduler or a worker thread. No network hop is
//! invented for a consumer that lives in the same process.
//!
//! # Observation loss, never a suite failure
//!
//! [`EvalRunEventSink::emit`] returns nothing, by contract. A frame the
//! transport cannot queue — the bounded capacity is reached, or the consumer
//! end is already gone — is counted in [`FrameReceiver::drop_counts`] and
//! dropped. The producer never waits, never fails, and never changes
//! scheduling, journal authority, scoring or cleanup because a frame could
//! not be delivered. A frame that could not be built, admitted or encoded
//! never reaches the transport at all; the producer reports that drop through
//! [`EvalRunEventSink::note_dropped`] so it lands in the same accounting.
//!
//! Every drop is counted by **repair class and reason**
//! ([`EvalRunDropClass`]/[`EvalRunDropReason`], both carried by the producer
//! at handoff because a dropped frame's bytes are gone): the serving edge
//! watches the committed-class count — committed lifecycle is durable in the
//! run's journal, so a committed drop arms a journal repair pass — while a
//! provisional-class loss is only ever surfaced as a typed gap. The reason
//! axis (full buffer, gone consumer, refused, oversized) is reported for
//! diagnostics; the class axis is what repair keys on.
//!
//! # Framing
//!
//! One queue entry is one frame: the channel is the frame boundary, so the
//! consumer needs no delimiter handling. The bound that matters is the
//! contract's own — [`EvalRunEventV2::encode`](crate::model::wire::eval_run::event::EvalRunEventV2::encode)
//! refuses an over-bound frame before it is queued, and
//! [`decode_eval_run_event`](crate::model::wire::eval_run::event::decode_eval_run_event)
//! re-checks the same bound before parsing, so a frame that arrives is read
//! fail-closed.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, TryLockError};

use super::observe_v2::{EvalRunDropClass, EvalRunDropReason, EvalRunEventSink};

/// Frames queued between the producer and the local consumer.
///
/// The consumer drains continuously (one reduction per frame), so this bound
/// is only reached by a consumer that has stopped draining; the frame count
/// of a whole suite pass is far below it.
pub const FRAME_CHANNEL_CAPACITY: usize = 4096;

/// The transport's drop counters: one cell per (repair class, drop reason).
#[derive(Debug, Default)]
struct FrameDrops {
    committed_full: AtomicU64,
    committed_disconnected: AtomicU64,
    committed_refused: AtomicU64,
    committed_oversized: AtomicU64,
    provisional_full: AtomicU64,
    provisional_disconnected: AtomicU64,
    provisional_refused: AtomicU64,
    provisional_oversized: AtomicU64,
}

impl FrameDrops {
    fn note(&self, class: EvalRunDropClass, reason: EvalRunDropReason) {
        let cell = match (class, reason) {
            (EvalRunDropClass::Committed, EvalRunDropReason::Full) => &self.committed_full,
            (EvalRunDropClass::Committed, EvalRunDropReason::Disconnected) => {
                &self.committed_disconnected
            }
            (EvalRunDropClass::Committed, EvalRunDropReason::Refused) => &self.committed_refused,
            (EvalRunDropClass::Committed, EvalRunDropReason::Oversized) => {
                &self.committed_oversized
            }
            (EvalRunDropClass::Provisional, EvalRunDropReason::Full) => &self.provisional_full,
            (EvalRunDropClass::Provisional, EvalRunDropReason::Disconnected) => {
                &self.provisional_disconnected
            }
            (EvalRunDropClass::Provisional, EvalRunDropReason::Refused) => {
                &self.provisional_refused
            }
            (EvalRunDropClass::Provisional, EvalRunDropReason::Oversized) => {
                &self.provisional_oversized
            }
        };
        cell.fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> FrameDropCounts {
        let load = |cell: &AtomicU64| cell.load(Ordering::Relaxed);
        let committed = load(&self.committed_full)
            + load(&self.committed_disconnected)
            + load(&self.committed_refused)
            + load(&self.committed_oversized);
        let provisional = load(&self.provisional_full)
            + load(&self.provisional_disconnected)
            + load(&self.provisional_refused)
            + load(&self.provisional_oversized);
        FrameDropCounts {
            committed,
            provisional,
            full: load(&self.committed_full) + load(&self.provisional_full),
            disconnected: load(&self.committed_disconnected) + load(&self.provisional_disconnected),
            refused: load(&self.committed_refused) + load(&self.provisional_refused),
            oversized: load(&self.committed_oversized) + load(&self.provisional_oversized),
        }
    }
}

/// A read of the transport's drop accounting: how many frames never reached
/// the consumer, by repair class and by reason.
///
/// The serving edge's journal repair keys on `committed`: those facts are
/// durable in the run's journal (or re-derived from the admitted plan the
/// re-read replays), so a committed-class loss arms a repair pass. A
/// `provisional` loss has no journal record and is only ever surfaced as a
/// typed gap. The reason axis is diagnostic: a repair pass re-reads the
/// journal regardless of why the frame was lost, and a `disconnected`
/// consumer has no one left to repair for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameDropCounts {
    /// Dropped frames whose fact a journal re-read reproduces.
    pub committed: u64,
    /// Dropped frames with no journal record — typed gaps only.
    pub provisional: u64,
    /// Of all drops, those with a full bounded queue (the consumer stopped
    /// draining).
    pub full: u64,
    /// Of all drops, those with a gone consumer.
    pub disconnected: u64,
    /// Of all drops, those the producer reported as refused by its journal
    /// authority (or by the contract's own validation at encode).
    pub refused: u64,
    /// Of all drops, those the producer reported as over the contract's
    /// frame bound.
    pub oversized: u64,
}

impl FrameDropCounts {
    /// Every dropped frame, of either class.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.committed + self.provisional
    }
}

/// The producer end of a [`FrameChannel`]: the local realization of
/// [`EvalRunEventSink`].
///
/// Cheap to share: one `FrameChannel` is handed to the producer as
/// `Arc<dyn EvalRunEventSink>` and is emitted into from the scheduler thread
/// and from every worker thread.
pub struct FrameChannel {
    frames: SyncSender<String>,
    drops: Arc<FrameDrops>,
    /// The serving edge's committed-lifecycle hook
    /// ([`Self::set_committed_lifecycle_hook`]), fired synchronously from the
    /// producer's emission path at every committed-class arrival until it
    /// reports done, then dropped.
    committed_hook: Mutex<Option<Box<dyn Fn() -> bool + Send + Sync>>>,
    /// Cheap gate keeping the hook's mutex off emissions after the hook has
    /// completed (or was never registered).
    hook_pending: AtomicBool,
}

/// The consumer end of a [`FrameChannel`]: frames in emission order.
pub struct FrameReceiver {
    frames: Receiver<String>,
    drops: Arc<FrameDrops>,
}

impl FrameChannel {
    /// A bounded channel `capacity` frames deep, with its consumer end.
    ///
    /// `capacity` is the number of frames that may wait for the consumer;
    /// `0` would make every emission a rendezvous, so the callers use
    /// [`FRAME_CHANNEL_CAPACITY`].
    #[must_use]
    pub fn new(capacity: usize) -> (Self, FrameReceiver) {
        let (frames, receiver) = sync_channel(capacity);
        let drops = Arc::new(FrameDrops::default());
        (
            Self {
                frames,
                drops: Arc::clone(&drops),
                committed_hook: Mutex::new(None),
                hook_pending: AtomicBool::new(false),
            },
            FrameReceiver {
                frames: receiver,
                drops,
            },
        )
    }

    /// Registers the serving edge's committed-lifecycle hook: fired
    /// synchronously from the producer's emission path at every
    /// committed-class arrival — whether the frame queues or drops — until
    /// it returns `true` (done), then dropped. A committed frame's existence
    /// proves its journal record is durable (the append precedes the
    /// observation callback), and the producer's emission path is the
    /// earliest synchronous sight of it: a serving edge that must bind
    /// run-directory custody before any later consumer-side pass binds here,
    /// exactly as the projection queue's own committed-lifecycle hook
    /// (`crate::model::observe::sink::BoundedObservationQueue`) does for the
    /// envelope path. The hook fires outside the channel's send path lock,
    /// must be prompt and bounded, and a firing already in progress on
    /// another producer's thread is skipped, not waited on.
    pub fn set_committed_lifecycle_hook(&self, hook: Box<dyn Fn() -> bool + Send + Sync>) {
        {
            let mut slot = match self.committed_hook.lock() {
                Ok(slot) => slot,
                Err(poisoned) => poisoned.into_inner(),
            };
            *slot = Some(hook);
        }
        self.hook_pending.store(true, Ordering::Release);
    }

    /// Fires the committed-lifecycle hook (when registered and not yet done)
    /// for one committed-class arrival. Never waits: a hook firing in
    /// progress on another producer's thread already carries this arrival's
    /// signal.
    fn note_committed_arrival(&self) {
        if !self.hook_pending.load(Ordering::Acquire) {
            return;
        }
        let mut slot = match self.committed_hook.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::WouldBlock) => return,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        };
        let done = match &*slot {
            Some(hook) => hook(),
            None => true,
        };
        if done {
            *slot = None;
            self.hook_pending.store(false, Ordering::Release);
        }
    }
}

impl FrameReceiver {
    /// The next frame in emission order, or `None` once every producer end
    /// has been dropped. Blocks until a frame is available.
    ///
    /// A consumer that must not block drains with
    /// [`Self::try_recv`] instead.
    #[must_use]
    pub fn recv(&self) -> Option<String> {
        self.frames.recv().ok()
    }

    /// The next frame in emission order if one is already queued, `None`
    /// otherwise (whether the channel is empty or closed).
    #[must_use]
    pub fn try_recv(&self) -> Option<String> {
        self.frames.try_recv().ok()
    }

    /// Frames that never reached the consumer, in total: the observation gap
    /// a consumer reports rather than reconstructs.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.drop_counts().total()
    }

    /// Frames that never reached the consumer, by repair class and reason.
    /// The serving edge arms journal repair on the committed class and
    /// surfaces the rest as typed gaps.
    #[must_use]
    pub fn drop_counts(&self) -> FrameDropCounts {
        self.drops.snapshot()
    }
}

impl EvalRunEventSink for FrameChannel {
    fn emit(&self, frame: String, class: EvalRunDropClass) {
        // The hook fires on the frame's arrival, BEFORE the send: a full or
        // disconnected channel turns this frame into a counted committed
        // drop, and a committed record's existence — the signal the hook
        // carries — holds whether or not the observation queues.
        if class == EvalRunDropClass::Committed {
            self.note_committed_arrival();
        }
        // Never waits: a full buffer (a consumer that stopped draining) or a
        // gone consumer is a counted observation loss, exactly as the
        // producer's own refused/oversized drop is. The scheduler and every
        // worker thread keep running.
        match self.frames.try_send(frame) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => self.drops.note(class, EvalRunDropReason::Full),
            Err(TrySendError::Disconnected(_)) => {
                self.drops.note(class, EvalRunDropReason::Disconnected);
            }
        }
    }

    fn note_dropped(&self, class: EvalRunDropClass, reason: EvalRunDropReason) {
        // A producer-side drop of a committed-class frame is still a
        // committed arrival: its journal record is durable (the frame was
        // derived from it), so the hook's signal holds.
        if class == EvalRunDropClass::Committed {
            self.note_committed_arrival();
        }
        self.drops.note(class, reason);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::model::report::classification::TrialClassification;
    use crate::model::report::vocabulary::Authority;
    use crate::model::wire::eval_run::event::decode_eval_run_event;
    use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
    use crate::model::wire::trial::identity::RepetitionKey;
    use crate::model::wire::trial::identity::RunRelativePath;
    use crate::model::wire::trial::identity::TrialKey;
    use crate::model::wire::trial::stage::TrialStage;
    use crate::runs::journal::EvalJournalRecord;
    use aiperf_core::model::agent::stop::AgentStopReason;

    use super::*;
    use crate::runs::scheduler::live::EvalRunLive;
    use crate::runs::scheduler::observe_v2::EvalRunEventProducer;
    use crate::runs::scheduler::progress::EvalRunProgress;

    const RUN: &str = "run-abc";

    fn repetition(task: &str) -> RepetitionKey {
        RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: task.to_owned(),
            repetition_index: 0,
        }
    }

    fn key(task: &str, index: u32) -> TrialKey {
        TrialKey {
            repetition: repetition(task),
            trial_index: index,
        }
    }

    fn record(seq: u64, event: EvalJournalEvent) -> EvalJournalRecord {
        EvalJournalRecord {
            seq,
            at_ns: 0,
            event,
        }
    }

    fn opened(generation: u32) -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation,
            plan_digest: "d".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "fixture".to_owned(),
        }
    }

    fn started(task: &str, index: u32, verify_only: bool) -> EvalJournalEvent {
        EvalJournalEvent::TrialStarted {
            key: key(task, index),
            verify_only,
        }
    }

    fn finished(task: &str, index: u32) -> EvalJournalEvent {
        EvalJournalEvent::TrialFinished {
            key: key(task, index),
            classification: TrialClassification::Scored {
                passed: true,
                authority: Authority::AiperfVerified,
            },
            reward: Some(1.0),
            record: RunRelativePath::new("trials/p/t/verification.json").expect("safe"),
            trajectory_sha256: None,
            stop: Some(AgentStopReason::Submitted),
            frozen_patch: false,
            session_retire_errors: 0,
        }
    }

    /// The committed prefix a pass holds: opened, one trial started and
    /// finished.
    fn prefix() -> Vec<EvalJournalRecord> {
        vec![
            record(0, opened(0)),
            record(1, started("alpha", 0, false)),
            record(2, finished("alpha", 0)),
        ]
    }

    /// Every frame the producer emitted, in emission order, taken once the
    /// producer (and so the channel's only producer end) is gone.
    fn frames_of(producer: EvalRunEventProducer, receiver: &FrameReceiver) -> Vec<String> {
        drop(producer);
        let mut frames = Vec::new();
        while let Some(frame) = receiver.recv() {
            frames.push(frame);
        }
        frames
    }

    fn kinds(frames: &[String]) -> Vec<&'static str> {
        frames
            .iter()
            .map(|frame| {
                decode_eval_run_event(frame.as_bytes())
                    .expect("every queued frame decodes")
                    .kind()
                    .as_str()
            })
            .collect()
    }

    #[test]
    fn the_transport_delivers_every_frame_the_producer_emitted_in_order() {
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let producer = EvalRunEventProducer::new(Arc::new(channel), RUN.to_owned(), None);
        producer.replay(
            &[repetition("alpha"), repetition("beta")],
            2,
            &[],
            &prefix(),
        );
        producer.stage(&key("alpha", 0), TrialStage::Agent);
        producer.appended(3, EvalJournalEvent::Closed { complete: true });

        let frames = frames_of(producer, &receiver);
        assert_eq!(
            kinds(&frames),
            vec![
                "plan",
                "generation_opened",
                "trial_started",
                "trial_finished",
                "progress",
                "trial_stage",
                "closed",
                "progress",
            ]
        );
        // Nothing was lost on the way: the bounded transport only drops what
        // it cannot queue.
        assert_eq!(receiver.dropped_count(), 0);
        assert_eq!(receiver.drop_counts(), FrameDropCounts::default());
        // The consumer reads the producer's encoding, not its event value.
        for frame in &frames {
            assert_eq!(
                decode_eval_run_event(frame.as_bytes())
                    .expect("decodes")
                    .eval_run_id(),
                RUN
            );
        }
    }

    #[test]
    fn a_full_transport_drops_frames_as_observation_loss() {
        let (channel, receiver) = FrameChannel::new(1);
        channel.emit("first".to_owned(), EvalRunDropClass::Committed);
        channel.emit("second".to_owned(), EvalRunDropClass::Committed);
        channel.emit("third".to_owned(), EvalRunDropClass::Provisional);
        // The producer is never told and never blocked; the gap is counted by
        // class and reason.
        assert_eq!(receiver.dropped_count(), 2);
        assert_eq!(
            receiver.drop_counts(),
            FrameDropCounts {
                committed: 1,
                provisional: 1,
                full: 2,
                disconnected: 0,
                refused: 0,
                oversized: 0,
            }
        );
        assert_eq!(receiver.recv().as_deref(), Some("first"));
        assert_eq!(receiver.dropped_count(), 2);
    }

    #[test]
    fn a_gone_consumer_is_counted_apart_from_a_full_buffer() {
        let (channel, receiver) = FrameChannel::new(1);
        channel.emit("first".to_owned(), EvalRunDropClass::Committed);
        drop(receiver);
        channel.emit("second".to_owned(), EvalRunDropClass::Committed);
        assert_eq!(
            channel.drops.snapshot(),
            FrameDropCounts {
                committed: 1,
                provisional: 0,
                full: 0,
                disconnected: 1,
                refused: 0,
                oversized: 0,
            }
        );
    }

    #[test]
    fn the_committed_hook_fires_on_committed_arrivals_until_done() {
        let (channel, _receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let calls = Arc::new(AtomicU64::new(0));
        let calls_hook = Arc::clone(&calls);
        channel.set_committed_lifecycle_hook(Box::new(move || {
            // Not done until the second firing: the hook retries at every
            // committed-class arrival.
            calls_hook.fetch_add(1, Ordering::Relaxed) + 1 >= 2
        }));
        // A provisional arrival never fires it.
        channel.emit("live".to_owned(), EvalRunDropClass::Provisional);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        // A producer-reported committed drop fires it: the record exists in
        // the journal whether or not its frame was ever built.
        channel.note_dropped(EvalRunDropClass::Committed, EvalRunDropReason::Oversized);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        channel.emit("committed".to_owned(), EvalRunDropClass::Committed);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        // Done now: retired.
        channel.emit("committed".to_owned(), EvalRunDropClass::Committed);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_frame_larger_than_the_contract_bound_is_dropped_without_failing_the_suite() {
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let producer = EvalRunEventProducer::new(Arc::new(channel), RUN.to_owned(), None);
        // A plan whose admitted trial membership does not fit one frame: the
        // contract's own encoder refuses it, so it never reaches the
        // transport and the pass carries on.
        let mut trials = vec![repetition("alpha")];
        trials.extend(
            (0..8_000).map(|index| repetition(&format!("task-{index:06}-{}", "x".repeat(200)))),
        );
        producer.replay(&trials, 1, &[], &prefix());
        producer.appended(3, EvalJournalEvent::Closed { complete: true });

        let frames = frames_of(producer, &receiver);
        let kinds = kinds(&frames);
        assert!(
            !kinds.contains(&"plan"),
            "an over-bound plan frame is never presented: {kinds:?}"
        );
        // The suite kept observing: the committed prefix and the close still
        // arrive.
        assert!(kinds.contains(&"trial_finished"));
        assert!(kinds.contains(&"closed"));
        // The producer-side loss is counted in the same accounting the
        // transport's own drops use: committed (the plan is re-derived by a
        // journal re-read), oversized.
        assert_eq!(
            receiver.drop_counts(),
            FrameDropCounts {
                committed: 1,
                provisional: 0,
                full: 0,
                disconnected: 0,
                refused: 0,
                oversized: 1,
            }
        );
    }

    #[test]
    fn a_frame_the_journal_authority_refuses_is_dropped_without_failing_the_suite() {
        let (channel, receiver) = FrameChannel::new(FRAME_CHANNEL_CAPACITY);
        let producer = EvalRunEventProducer::new(Arc::new(channel), RUN.to_owned(), None);
        // The admitted plan holds `alpha` only.
        producer.replay(&[repetition("alpha")], 1, &[], &prefix()[..2]);
        // A provisional fact for a trial the plan does not hold, then a
        // legitimate one: the refusal is an observation loss, not a failure.
        producer.stage(&key("gamma", 0), TrialStage::Agent);
        producer.appended(2, finished("alpha", 0));

        let frames = frames_of(producer, &receiver);
        let kinds = kinds(&frames);
        assert!(
            !kinds.contains(&"trial_stage"),
            "a refused frame is never presented: {kinds:?}"
        );
        assert!(kinds.contains(&"trial_finished"));
        // The refused provisional frame never reached the transport, but the
        // producer reported it: provisional class (nothing to repair),
        // refused reason.
        assert_eq!(
            receiver.drop_counts(),
            FrameDropCounts {
                committed: 0,
                provisional: 1,
                full: 0,
                disconnected: 0,
                refused: 1,
                oversized: 0,
            }
        );
    }
}
