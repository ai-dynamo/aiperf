// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The producer-side observation sink.
//!
//! Producers (the suite's progress and live adapters) emit through
//! [`ObservationSink`]. Emission itself never performs network or disk I/O,
//! never waits for subscribers, and never blocks admission: the bounded queue
//! coalesces replaceable observations under pressure and records typed gaps
//! for anything dropped, and a contended queue lock (a slow drain on the
//! consumer side) records a counted drop instead of blocking the producer.
//! Observation failure can degrade the view; it can never modify the
//! journal or convert an execution's outcome. The one extension point on the
//! emission path is the committed-lifecycle hook
//! ([`BoundedObservationQueue::set_committed_lifecycle_hook`]): it runs
//! synchronously on the producer's thread OUTSIDE the queue lock and is
//! contractually prompt and bounded — the live-run serving edge's one-time
//! repair-custody open is a single bounded, best-effort syscall per run root,
//! and the hook retires once custody is captured.
//!
//! Drop accounting distinguishes authority: every drop advances
//! [`BoundedObservationQueue::dropped_count`], and a dropped
//! committed-lifecycle draft additionally advances
//! [`BoundedObservationQueue::committed_dropped_count`]. The serving edge
//! watches the committed count: committed lifecycle is durable in the run's
//! journal, so a committed drop triggers a journal repair pass that
//! re-applies the committed record set (the reducer's journal-position
//! guards make re-application idempotent); provisional losses are only ever
//! surfaced as typed gaps — they are not in the journal and are never
//! reconstructed.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, TryLockError};

use crate::model::observe::authority::Authority;
use crate::model::observe::bounds;
use crate::model::observe::envelope::{EnvelopeDraft, ObservationEnvelope};
use crate::model::observe::identity::StreamSequence;
use crate::model::observe::payload::ObservationPayload;

/// A non-blocking, I/O-free destination for observation drafts.
pub trait ObservationSink: Send + Sync {
    /// Whether observation is still needed. Must be cheap; disabling
    /// observation has no effect on journal or execution authority.
    fn is_enabled(&self) -> bool {
        true
    }
    /// Queues one draft, stamping its transport sequence. Returns promptly
    /// under all load; overflow is coalesced or recorded as a typed gap.
    fn emit(&self, draft: EnvelopeDraft);
}

/// Whether a payload of this kind may replace a queued predecessor of the
/// same entity under pressure (cumulative observations only — terminals and
/// lifecycle records are never coalesced away).
fn is_coalescable(payload: &ObservationPayload) -> bool {
    matches!(
        payload,
        ObservationPayload::TrialStageChanged { .. }
            | ObservationPayload::TrialBudgetKnown { .. }
            | ObservationPayload::AdmissionPaused { .. }
            | ObservationPayload::RunSummaryObserved { .. }
    )
}

/// A bounded in-process queue between producers and the projection. Stamps
/// transport sequences in emission order within one epoch.
pub struct BoundedObservationQueue {
    queue: Mutex<VecDeque<ObservationEnvelope>>,
    next_sequence: AtomicU64,
    dropped: AtomicU64,
    /// Of the dropped drafts, how many carried committed-lifecycle authority.
    /// The serving edge repairs exactly these from committed journal replay;
    /// provisional drops have no journal record and are only ever surfaced
    /// as typed gaps.
    committed_dropped: AtomicU64,
    coalesced: AtomicU64,
    /// The serving edge's committed-lifecycle hook
    /// ([`Self::set_committed_lifecycle_hook`]), fired synchronously from
    /// [`ObservationSink::emit`] at every committed-lifecycle emission until
    /// it reports done, then dropped.
    committed_hook: Mutex<Option<Box<dyn Fn() -> bool + Send + Sync>>>,
    /// Cheap gate keeping the hook's mutex off emissions after the hook has
    /// completed (or was never registered).
    hook_pending: AtomicBool,
}

impl BoundedObservationQueue {
    /// An empty queue with the documented capacity.
    pub fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::with_capacity(bounds::PROJECTION_QUEUE_CAPACITY)),
            next_sequence: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            committed_dropped: AtomicU64::new(0),
            coalesced: AtomicU64::new(0),
            committed_hook: Mutex::new(None),
            hook_pending: AtomicBool::new(false),
        }
    }

    /// Observations dropped under overflow (surfaced as
    /// [`crate::model::observe::snapshot::GapNotice::ObservationDropped`]).
    pub fn dropped_count(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Dropped observations carrying committed-lifecycle authority (a subset
    /// of [`Self::dropped_count`]). The dropping emit knows the draft's
    /// authority; the serving edge triggers a journal repair pass when this
    /// count advances.
    pub fn committed_dropped_count(&self) -> u64 {
        self.committed_dropped.load(Ordering::Relaxed)
    }

    /// Observations replaced by a coalescing successor.
    pub fn coalesced_count(&self) -> u64 {
        self.coalesced.load(Ordering::Relaxed)
    }

    /// Takes all queued envelopes in transport order, leaving the queue
    /// empty. The projection drains; subscribers never read the queue. The
    /// deque swaps out under the lock and the copy into the returned Vec
    /// happens after the guard drops, so a draining projection never holds
    /// producers past the swap.
    pub fn drain(&self) -> Vec<ObservationEnvelope> {
        let taken = {
            let mut queue = match self.queue.lock() {
                Ok(queue) => queue,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::take(&mut *queue)
        };
        Vec::from(taken)
    }

    /// Stamps each repair draft with the next transport sequence under the
    /// queue lock — the same authority and critical section as `emit`'s
    /// reservation — WITHOUT queueing it: committed lifecycle under repair
    /// never waits in a droppable queue. The drain stamps the block BEFORE
    /// draining, then applies the drained batch and the block merged in
    /// ascending sequence order, so every queued envelope predates the block
    /// and every concurrent emission follows it: application order stays
    /// sequence order and the retained window's stream boundary never
    /// regresses. Producers emitting while the block stamps record counted
    /// drops (emission never waits), which a later repair pass re-reads.
    pub fn stamp_repair_block(&self, drafts: Vec<EnvelopeDraft>) -> Vec<ObservationEnvelope> {
        let _queue = match self.queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        drafts
            .into_iter()
            .map(|draft| {
                let sequence = StreamSequence(self.next_sequence.fetch_add(1, Ordering::Relaxed));
                draft.into_envelope(sequence)
            })
            .collect()
    }

    /// Registers the serving edge's committed-lifecycle hook: fired
    /// synchronously from [`ObservationSink::emit`] at every committed
    /// emission until it returns `true` (done), then dropped. The hook fires
    /// on the draft's ARRIVAL — whether the draft queues, coalesces, or drops:
    /// a committed record's existence (its journal append is durable before
    /// the producer's observation callback) is the signal, and a dropped
    /// committed record is exactly the repair case. The hook runs on the
    /// producer's emission path OUTSIDE the queue lock, so it must be prompt,
    /// bounded, and never wait on another actor; a firing already in progress
    /// on another producer's thread is skipped, not waited on.
    ///
    /// The live-run serving edge uses this to bind the journal repair
    /// source's run-directory custody at the earliest moment a committed
    /// journal record is known to exist — the producer's own commit path —
    /// never in the async drain, whose later bind a create→replace racing the
    /// drain pass could capture a successor directory through.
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
    /// for one committed emission. Never waits: a hook firing in progress on
    /// another producer's thread already carries this emission's signal.
    fn note_committed_emission(&self) {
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

    /// Queued envelopes awaiting drain.
    pub fn len(&self) -> usize {
        match self.queue.lock() {
            Ok(queue) => queue.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        }
    }

    /// Whether the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for BoundedObservationQueue {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(test, feature = "test-util"))]
impl BoundedObservationQueue {
    /// Holds the queue lock until the returned guard drops, so contention
    /// probes can prove that emission never waits on a held lock
    /// (test-support only; production builds never enable the feature).
    pub fn hold_queue_lock_for_probe(
        &self,
    ) -> std::sync::MutexGuard<'_, VecDeque<ObservationEnvelope>> {
        match self.queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl ObservationSink for BoundedObservationQueue {
    fn emit(&self, draft: EnvelopeDraft) {
        // The committed-lifecycle hook fires on the draft's arrival, BEFORE
        // the queue lock: a contended queue turns this draft into a counted
        // committed drop, and a dropped committed record is exactly the
        // repair case the hook arms — its durable journal record exists
        // whether or not the observation queues.
        if draft.authority == Authority::CommittedLifecycle {
            self.note_committed_emission();
        }
        // The sequence is reserved inside the critical section with the
        // insertion itself: reserving it before the lock would let a
        // later-reserving producer insert first, inverting the transport
        // sequence against the queue order. The lock is never waited on —
        // emission is on execution's critical path, so a contended queue
        // records the observation as a counted drop (a typed gap) instead
        // of blocking the producer.
        let mut queue = match self.queue.try_lock() {
            Ok(queue) => queue,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                self.note_dropped(&draft);
                return;
            }
        };
        if queue.len() >= bounds::PROJECTION_QUEUE_CAPACITY {
            if is_coalescable(&draft.payload) {
                // Replace the newest queued coalescable observation of the
                // same entity and kind, keeping its earlier sequence.
                let replacement = queue.iter_mut().rev().find(|queued| {
                    queued.entity_id == draft.entity_id
                        && std::mem::discriminant(&queued.payload)
                            == std::mem::discriminant(&draft.payload)
                        && is_coalescable(&queued.payload)
                });
                if let Some(queued) = replacement {
                    let sequence = queued.stream_sequence;
                    *queued = draft.into_envelope(sequence);
                    self.coalesced.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
            // Nothing may be silently lost: lifecycle is repairable from the
            // journal, and the drop is surfaced as a typed gap. A dropped
            // draft never consumes a sequence.
            self.note_dropped(&draft);
            return;
        }
        let sequence = StreamSequence(self.next_sequence.fetch_add(1, Ordering::Relaxed));
        queue.push_back(draft.into_envelope(sequence));
    }
}

impl BoundedObservationQueue {
    /// Counts one dropped draft, distinguishing committed-lifecycle losses
    /// (repairable from committed journal replay — the serving edge watches
    /// `committed_dropped_count`) from provisional ones (surfaced as typed
    /// gaps only; the journal has no record of them to replay).
    fn note_dropped(&self, draft: &EnvelopeDraft) {
        self.dropped.fetch_add(1, Ordering::Relaxed);
        if draft.authority == Authority::CommittedLifecycle {
            self.committed_dropped.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A sink recording every envelope, for adapter unit tests.
#[cfg(any(test, feature = "test-util"))]
pub mod recording {
    use std::sync::Mutex;

    use super::{EnvelopeDraft, ObservationEnvelope, ObservationSink};
    use crate::model::observe::identity::StreamSequence;

    /// Records every emitted envelope in emission order.
    #[derive(Default)]
    pub struct RecordingSink {
        envelopes: Mutex<Vec<ObservationEnvelope>>,
    }

    impl RecordingSink {
        /// Every recorded envelope, in order.
        pub fn envelopes(&self) -> Vec<ObservationEnvelope> {
            match self.envelopes.lock() {
                Ok(envelopes) => envelopes.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            }
        }
    }

    impl ObservationSink for RecordingSink {
        fn emit(&self, draft: EnvelopeDraft) {
            // The sequence read and the append share one critical section:
            // separate locks would let concurrent producers record the same
            // sequence out of order.
            let mut envelopes = match self.envelopes.lock() {
                Ok(envelopes) => envelopes,
                Err(poisoned) => poisoned.into_inner(),
            };
            let sequence = StreamSequence(envelopes.len() as u64);
            envelopes.push(draft.into_envelope(sequence));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::observe::authority::Authority;
    use crate::model::observe::identity::{EntityId, EntityRevision, ObservationEpoch};

    fn draft(payload: ObservationPayload) -> EnvelopeDraft {
        EnvelopeDraft {
            run_id: "run-1".to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 1,
            producer: None,
            journal: None,
            payload,
        }
    }

    #[test]
    fn overflow_drops_are_counted_never_silent() {
        let queue = BoundedObservationQueue::new();
        for _ in 0..bounds::PROJECTION_QUEUE_CAPACITY {
            queue.emit(draft(ObservationPayload::GenerationClosed {
                complete: false,
            }));
        }
        queue.emit(draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(queue.dropped_count(), 1);
        assert_eq!(queue.len(), bounds::PROJECTION_QUEUE_CAPACITY);
    }

    #[test]
    fn overflow_coalesces_cumulative_observations_in_place() {
        let queue = BoundedObservationQueue::new();
        for _ in 0..bounds::PROJECTION_QUEUE_CAPACITY {
            queue.emit(draft(ObservationPayload::AdmissionPaused {
                is_paused: true,
                reason: None,
                generation: 0,
            }));
        }
        queue.emit(draft(ObservationPayload::AdmissionPaused {
            is_paused: false,
            reason: None,
            generation: 0,
        }));
        assert_eq!(queue.dropped_count(), 0);
        assert_eq!(queue.coalesced_count(), 1);
        assert_eq!(queue.len(), bounds::PROJECTION_QUEUE_CAPACITY);
        let drained = queue.drain();
        // The coalescing successor replaced the newest same-kind predecessor
        // in place, keeping that predecessor's earlier sequence.
        assert!(matches!(
            drained.last().map(|envelope| &envelope.payload),
            Some(ObservationPayload::AdmissionPaused {
                is_paused: false,
                ..
            })
        ));
    }

    #[test]
    fn sequences_are_dense_in_emission_order() {
        let queue = BoundedObservationQueue::new();
        for _ in 0..3 {
            queue.emit(draft(ObservationPayload::GenerationClosed {
                complete: true,
            }));
        }
        let drained = queue.drain();
        let sequences: Vec<u64> = drained.iter().map(|e| e.stream_sequence.0).collect();
        assert_eq!(sequences, vec![0, 1, 2]);
        assert!(queue.is_empty());
    }

    fn committed_draft(payload: ObservationPayload) -> EnvelopeDraft {
        EnvelopeDraft {
            authority: Authority::CommittedLifecycle,
            ..draft(payload)
        }
    }

    #[test]
    fn drop_accounting_distinguishes_committed_from_provisional() {
        let queue = BoundedObservationQueue::new();
        for _ in 0..bounds::PROJECTION_QUEUE_CAPACITY {
            queue.emit(draft(ObservationPayload::GenerationClosed {
                complete: false,
            }));
        }
        // A committed-lifecycle drop is counted on both axes: the total
        // (the typed gap) and the committed subset (the repair trigger).
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(queue.dropped_count(), 1);
        assert_eq!(queue.committed_dropped_count(), 1);
        // A provisional drop advances only the total: it has no journal
        // record, so there is nothing to repair.
        queue.emit(draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(queue.dropped_count(), 2);
        assert_eq!(queue.committed_dropped_count(), 1);
        // A coalescable provisional draft with no queued predecessor drops
        // the same way: provisional only.
        queue.emit(draft(ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 0,
        }));
        assert_eq!(queue.dropped_count(), 3);
        assert_eq!(queue.committed_dropped_count(), 1);
        assert_eq!(queue.coalesced_count(), 0);
    }

    #[test]
    fn the_committed_hook_fires_once_when_done_and_never_for_provisional() {
        let queue = BoundedObservationQueue::new();
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let calls_hook = std::sync::Arc::clone(&calls);
        queue.set_committed_lifecycle_hook(Box::new(move || {
            calls_hook.fetch_add(1, Ordering::Relaxed);
            true
        }));
        // Provisional emissions never fire it.
        queue.emit(draft(ObservationPayload::GenerationClosed {
            complete: false,
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        // The first committed emission fires it; returning done retires it.
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn the_committed_hook_retries_until_done_and_fires_on_dropped_drafts() {
        let queue = BoundedObservationQueue::new();
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let calls_hook = std::sync::Arc::clone(&calls);
        queue.set_committed_lifecycle_hook(Box::new(move || {
            // Not done until the third firing: the hook retries at every
            // committed emission.
            calls_hook.fetch_add(1, Ordering::Relaxed) + 1 >= 3
        }));
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // A committed DROP (the queue is full of non-coalescable drafts)
        // still fires the hook: the record exists in the journal whether or
        // not its observation queues. The first emission already queued one
        // envelope, so CAPACITY - 1 more fill the queue exactly.
        for _ in 1..bounds::PROJECTION_QUEUE_CAPACITY {
            queue.emit(draft(ObservationPayload::GenerationClosed {
                complete: false,
            }));
        }
        assert_eq!(
            queue.dropped_count(),
            0,
            "the fill exactly reaches capacity"
        );
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(queue.committed_dropped_count(), 1);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        // Done now: retired.
        queue.emit(committed_draft(ObservationPayload::GenerationClosed {
            complete: true,
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn repair_block_stamps_sequences_without_queueing() {
        let queue = BoundedObservationQueue::new();
        for _ in 0..2 {
            queue.emit(draft(ObservationPayload::GenerationClosed {
                complete: true,
            }));
        }
        let first = queue.drain();
        // The repair block reserves the next sequences under the queue lock
        // but never enters the droppable queue.
        let block = queue.stamp_repair_block(vec![
            committed_draft(ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "digest".to_owned(),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            }),
            committed_draft(ObservationPayload::GenerationClosed { complete: true }),
        ]);
        assert!(queue.is_empty(), "repair envelopes never wait in the queue");
        assert_eq!(queue.dropped_count(), 0);
        assert_eq!(
            block
                .iter()
                .map(|e| e.stream_sequence.0)
                .collect::<Vec<_>>(),
            vec![2, 3],
            "the block continues the queue's dense sequence space"
        );
        // A concurrent emission after the stamp follows the block; merged in
        // ascending sequence order, the pass's application is globally dense.
        queue.emit(draft(ObservationPayload::GenerationClosed {
            complete: false,
        }));
        let mut merged = queue.drain();
        merged.extend(block);
        merged.sort_by_key(|envelope| envelope.stream_sequence);
        let sequences: Vec<u64> = first
            .iter()
            .chain(merged.iter())
            .map(|envelope| envelope.stream_sequence.0)
            .collect();
        assert_eq!(sequences, vec![0, 1, 2, 3, 4]);
    }
}

/// The recording test-support sink under concurrency: reading the next
/// sequence and appending under separate locks would let two producers
/// record the same sequence out of order.
#[cfg(test)]
mod recording_ordering_tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::recording::RecordingSink;
    use super::{EnvelopeDraft, ObservationPayload, ObservationSink};
    use crate::model::observe::authority::Authority;
    use crate::model::observe::identity::{EntityId, EntityRevision, ObservationEpoch};

    fn draft(payload: ObservationPayload) -> EnvelopeDraft {
        EnvelopeDraft {
            run_id: "run-recording-ordering".to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::ProvisionalObservation,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload,
        }
    }

    #[test]
    fn concurrent_recording_never_inverts_or_reuses_sequences() {
        const THREADS: usize = 16;
        const PER_THREAD: usize = 64;
        let sink = Arc::new(RecordingSink::default());
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let sink = Arc::clone(&sink);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for _ in 0..PER_THREAD {
                    sink.emit(draft(ObservationPayload::AdmissionPaused {
                        is_paused: false,
                        reason: None,
                        generation: 0,
                    }));
                }
            }));
        }
        for handle in handles {
            handle.join().expect("producer thread finishes");
        }
        let envelopes = sink.envelopes();
        assert_eq!(envelopes.len(), THREADS * PER_THREAD);
        let sequences: Vec<u64> = envelopes
            .iter()
            .map(|envelope| envelope.stream_sequence.0)
            .collect();
        assert!(
            sequences.windows(2).all(|pair| pair[0] < pair[1]),
            "recorded order must match strictly increasing sequences"
        );
    }
}
