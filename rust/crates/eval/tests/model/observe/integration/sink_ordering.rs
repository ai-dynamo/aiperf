// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Concurrent producers must never invert the transport sequence against
//! queue insertion order: a sequence reserved before the queue lock is taken
//! lets a later-reserving producer insert first.

use std::sync::{Arc, Barrier};
use std::thread;

use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::identity::{EntityId, EntityRevision, ObservationEpoch};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::sink::{BoundedObservationQueue, ObservationSink};

fn draft(salt: u64) -> EnvelopeDraft {
    EnvelopeDraft {
        run_id: "run-sink-ordering".to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(salt),
        authority: Authority::ProvisionalObservation,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 0,
        },
    }
}

/// A consumer holding the queue lock (a slow drain) must never block a
/// producer's emission: a contended emission returns promptly and the lost
/// observation is a typed, counted gap — never a blocked execution callback.
/// The probe holds the lock and emits on the same thread precisely because
/// that shape discriminates against a blocking `lock()`: a blocking lock
/// would deadlock here, since the held lock never releases for the
/// same-thread emission.
#[cfg(feature = "test-util")]
#[test]
fn emission_never_waits_on_a_held_queue_lock() {
    let queue = BoundedObservationQueue::new();
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(draft(0));
    assert_eq!(
        queue.dropped_count(),
        1,
        "a contended emission is a counted drop, never a wait"
    );
    drop(held);
    // The contended emission consumed no sequence: the next emission takes
    // sequence 0 and drains in order.
    queue.emit(draft(1));
    let drained = queue.drain();
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].stream_sequence.0, 0);
    assert_eq!(queue.coalesced_count(), 0);
}

/// A contended emission carrying committed-lifecycle authority advances the
/// committed drop count — the serving edge's journal-repair trigger — in
/// addition to the total. A contended provisional emission never does: it
/// has no journal record, so there is nothing to replay.
#[cfg(feature = "test-util")]
#[test]
fn contended_drops_are_accounted_by_authority() {
    let queue = BoundedObservationQueue::new();
    let held = queue.hold_queue_lock_for_probe();
    queue.emit(EnvelopeDraft {
        authority: Authority::CommittedLifecycle,
        ..draft(0)
    });
    queue.emit(draft(1));
    assert_eq!(queue.dropped_count(), 2);
    assert_eq!(
        queue.committed_dropped_count(),
        1,
        "exactly the committed drop is the repair trigger"
    );
    drop(held);
}

/// Sixteen producers emitting into one queue behind a barrier: the drained
/// order's transport sequences must be strictly increasing and dense — no
/// reservation may overtake an earlier one. Emission never waits on the
/// lock, so contention records counted drops instead; every emission is
/// queued, coalesced, or counted as dropped — never silently lost.
#[test]
fn concurrent_emission_never_inverts_sequence_against_insertion() {
    const THREADS: usize = 16;
    const PER_THREAD: usize = 256;
    let queue = Arc::new(BoundedObservationQueue::new());
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::new();
    for _ in 0..THREADS {
        let queue = Arc::clone(&queue);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for salt in 0..PER_THREAD {
                queue.emit(draft(salt as u64));
            }
        }));
    }
    for handle in handles {
        handle.join().expect("producer thread finishes");
    }

    let total = THREADS * PER_THREAD;
    let drained = queue.drain();
    // Emission never blocks: a contended producer's observation is a counted
    // drop, and a full queue coalesces the coalescable kind in place. The
    // accounting is exact — nothing is silently lost.
    assert_eq!(
        drained.len() as u64 + queue.dropped_count() + queue.coalesced_count(),
        total as u64,
        "every emission is queued, coalesced, or a counted drop"
    );
    let sequences: Vec<u64> = drained
        .iter()
        .map(|envelope| envelope.stream_sequence.0)
        .collect();
    let inversions = sequences
        .windows(2)
        .filter(|pair| pair[0] > pair[1])
        .count();
    assert_eq!(
        inversions, 0,
        "queue insertion order must match transport-sequence order"
    );
    assert_eq!(
        sequences,
        (0..sequences.len() as u64).collect::<Vec<_>>(),
        "accepted sequences are dense: drops consume no sequence"
    );
}
