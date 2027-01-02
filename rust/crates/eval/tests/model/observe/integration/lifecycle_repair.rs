// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A committed observation dropped by the bounded queue (a contended queue
//! lock or overflow) must be repaired from committed journal replay, never
//! left lost. The serving edge re-reads the journal and re-stamps the
//! replayed drafts through [`BoundedObservationQueue::stamp_repair_block`];
//! these probes prove the reducer half of that contract: re-applying the
//! full committed record set is idempotent by journal position, so repair
//! restores the exact projected state — including a drop whose hole sits
//! BEHIND the projector's latest applied journal position, and a dropped
//! membership seed whose trial facts the unseeded projector refused.
//!
//! Provisional losses are never repaired this way (they have no journal
//! record); they stay drop-and-mark typed gaps.

#![cfg(feature = "test-util")]

use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::bounds;
use aiperf_eval::model::observe::envelope::EnvelopeDraft;
use aiperf_eval::model::observe::error::ObserveError;
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch, StreamSequence,
};
use aiperf_eval::model::observe::payload::{ObservationPayload, RetryCauseObservation};
use aiperf_eval::model::observe::reducer::{ApplyOutcome, Projector};
use aiperf_eval::model::observe::sink::{BoundedObservationQueue, ObservationSink};
use aiperf_eval::model::observe::snapshot::{AdmissionStatus, ObserveSnapshot};
use aiperf_eval::model::wire::trial::identity::RepetitionKey;

use crate::model_observe::harness::{
    Stream, TestClock, finished_payload, new_projector, repetition, scored, trial, trial_entity,
};

/// The committed record set of one two-trial run, as drafts the queue can
/// drop: seed, opened, both starts, both terminals, closed — journal
/// positions dense in generation 0.
fn run_drafts(run_id: &str, repetitions: &[RepetitionKey]) -> Vec<EnvelopeDraft> {
    let mut drafts = Vec::new();
    let mut seq = 0_u64;
    let mut committed = |entity_id: EntityId, payload: ObservationPayload| {
        let draft = EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id,
            entity_revision: EntityRevision(seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition { generation: 0, seq }),
            payload,
        };
        seq += 1;
        draft
    };
    drafts.push(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: repetitions.to_vec(),
            concurrency: 2,
        },
    });
    drafts.push(committed(
        EntityId::Run,
        ObservationPayload::GenerationOpened {
            generation: 0,
            plan_digest: "plan-digest".to_owned(),
            comparability_key: "comparability-key".to_owned(),
            aiperf: "aiperf 1.0".to_owned(),
        },
    ));
    for repetition in repetitions {
        let key = trial(repetition, 0);
        drafts.push(committed(
            trial_entity(&key),
            ObservationPayload::TrialStarted { verify_only: false },
        ));
    }
    for repetition in repetitions {
        let key = trial(repetition, 0);
        drafts.push(committed(
            trial_entity(&key),
            finished_payload(&key, scored(true), Some(1.0)),
        ));
    }
    drafts.push(committed(
        EntityId::Run,
        ObservationPayload::GenerationClosed { complete: true },
    ));
    drafts
}

/// The projected-state parity between a repaired projector and a reference
/// that never dropped: every state dimension the journal carries. Transport
/// positions (revisions, stream boundaries, window bounds) legitimately
/// differ — the repaired projector applied the hole at a later projection
/// revision — and are not state.
fn assert_state_parity(repaired: &ObserveSnapshot, reference: &ObserveSnapshot) {
    assert_eq!(repaired.aggregates, reference.aggregates, "aggregates");
    assert_eq!(repaired.repetitions, reference.repetitions, "trial rows");
    assert_eq!(
        repaired.live_trials, reference.live_trials,
        "live repetitions"
    );
    assert_eq!(
        repaired.live_trials_coverage, reference.live_trials_coverage,
        "live coverage"
    );
    assert_eq!(repaired.execution, reference.execution, "execution");
    assert_eq!(repaired.admission, reference.admission, "admission");
    assert_eq!(
        repaired.latest_generation_complete, reference.latest_generation_complete,
        "generation completeness"
    );
    assert_eq!(repaired.journal, reference.journal, "journal watermark");
    assert_eq!(
        repaired.unprojected_lifecycle_records, reference.unprojected_lifecycle_records,
        "unprojected records"
    );
}

/// Emits every draft through the real bounded queue, dropping the draft at
/// `drop_index` under a held queue lock (the contended-`try_lock` path), and
/// applies the drained survivors to a fresh projector.
fn project_with_drop(
    run_id: &str,
    clock: &std::sync::Arc<TestClock>,
    drafts: &[EnvelopeDraft],
    drop_index: usize,
) -> (Projector, BoundedObservationQueue) {
    let queue = BoundedObservationQueue::new();
    for (index, draft) in drafts.iter().cloned().enumerate() {
        if index == drop_index {
            let held = queue.hold_queue_lock_for_probe();
            queue.emit(draft);
            drop(held);
        } else {
            queue.emit(draft);
        }
    }
    assert_eq!(queue.dropped_count(), 1);
    assert_eq!(
        queue.committed_dropped_count(),
        1,
        "the dropped draft is committed lifecycle: the repair trigger"
    );
    let mut projector = new_projector(run_id, clock);
    for envelope in queue.drain() {
        // Like the serving drain, identity-inconsistent refuse-to-apply
        // outcomes are not fatal here; the seed-drop probe asserts them.
        let _ = projector.apply(&envelope);
    }
    (projector, queue)
}

/// Emits every draft through the real bounded queue, dropping the drafts at
/// `drop_indices` under a held queue lock (the contended-`try_lock` path),
/// and applies the drained survivors to a fresh projector.
fn project_with_drops(
    run_id: &str,
    clock: &std::sync::Arc<TestClock>,
    drafts: &[EnvelopeDraft],
    drop_indices: &[usize],
) -> (Projector, BoundedObservationQueue) {
    let queue = BoundedObservationQueue::new();
    for (index, draft) in drafts.iter().cloned().enumerate() {
        if drop_indices.contains(&index) {
            let held = queue.hold_queue_lock_for_probe();
            queue.emit(draft);
            drop(held);
        } else {
            queue.emit(draft);
        }
    }
    assert_eq!(
        queue.committed_dropped_count(),
        drop_indices.len() as u64,
        "every dropped draft is committed lifecycle: the repair trigger"
    );
    let mut projector = new_projector(run_id, clock);
    for envelope in queue.drain() {
        let _ = projector.apply(&envelope);
    }
    (projector, queue)
}

/// A reference projector that applied the full record set with nothing
/// dropped.
fn reference_projector(
    run_id: &str,
    clock: &std::sync::Arc<TestClock>,
    drafts: &[EnvelopeDraft],
) -> Projector {
    let mut projector = new_projector(run_id, clock);
    for (sequence, draft) in drafts.iter().cloned().enumerate() {
        assert_eq!(
            projector
                .apply(&draft.into_envelope(StreamSequence(sequence as u64)))
                .expect("the reference stream satisfies the run's identity"),
            ApplyOutcome::Applied
        );
    }
    projector
}

/// A committed terminal dropped under queue contention leaves the trial
/// stale-active — and the hole sits BEHIND the projector's latest applied
/// journal position, because later committed records still drained.
/// Re-applying the full committed record set (journal replay) restores the
/// exact state: the dropped terminal is the only envelope that re-applies;
/// every other record is a duplicate or stale no-op under its
/// journal-position guard.
#[test]
fn a_dropped_committed_terminal_behind_the_watermark_is_repaired() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let drafts = run_drafts("run-repair-terminal", &repetitions);
    // Seed, opened, started, started, FINISHED(task-1) — the drop.
    let drop_index = 4;
    assert!(matches!(
        drafts[drop_index].payload,
        ObservationPayload::TrialFinished { .. }
    ));

    let reference = reference_projector("run-repair-terminal", &clock, &drafts);
    let (mut holed, queue) = project_with_drop("run-repair-terminal", &clock, &drafts, drop_index);

    // Before repair the loss is real state damage: the dropped terminal
    // leaves its trial stale-active, and the projection's journal watermark
    // has already advanced PAST the hole — a repair filtered by the
    // watermark would never find it.
    let stale = holed.snapshot();
    assert_eq!(stale.aggregates.finished_repetitions, 1);
    assert_eq!(stale.aggregates.active_trials, 1);
    assert_eq!(
        stale.journal,
        Some(JournalPosition {
            generation: 0,
            seq: 5
        }),
        "the closed record applied after the dropped terminal"
    );

    // Repair: the full committed record set is re-stamped through the
    // queue's sequence authority and re-applied.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut applied = 0;
    for envelope in &repaired {
        if holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity")
            == ApplyOutcome::Applied
        {
            applied += 1;
        }
    }
    assert_eq!(
        applied, 1,
        "exactly the dropped record re-applies; the rest are guarded no-ops"
    );
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
    assert_eq!(
        holed.snapshot().aggregates.finished_repetitions,
        2,
        "the dropped terminal is restored"
    );
}

/// A dropped MembershipSeeded leaves the projector unseeded, and every
/// trial-scoped fact fails closed with IdentityMismatch (never a denominator
/// inference). Journal replay re-seeds the membership and the refused facts
/// then apply — the run recovers its full projected state.
#[test]
fn a_dropped_membership_seed_is_repaired_by_replay() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let drafts = run_drafts("run-repair-seed", &repetitions);
    assert!(matches!(
        drafts[0].payload,
        ObservationPayload::MembershipSeeded { .. }
    ));

    let reference = reference_projector("run-repair-seed", &clock, &drafts);
    let (mut holed, queue) = project_with_drop("run-repair-seed", &clock, &drafts, 0);

    // Unseeded: the requested membership was never inferred from rows.
    let stale = holed.snapshot();
    assert_eq!(stale.aggregates.requested_repetitions, 0);
    assert_eq!(
        stale.execution,
        aiperf_eval::model::observe::snapshot::ExecutionStatus::Preparing
    );

    // Repair: the replayed seed applies, then the previously refused trial
    // facts apply under it.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut applied = 0;
    for envelope in &repaired {
        match holed.apply(envelope) {
            Ok(ApplyOutcome::Applied) => applied += 1,
            Ok(_) => {}
            Err(err) => panic!("repair envelope refused: {err}"),
        }
    }
    // Seed + two starts + two terminals; opened and closed were applied
    // before the drop repair and come back as duplicates.
    assert_eq!(applied, 5);
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Fixture: one trial retried twice (verify-only retries reuse the trial
/// key) — seed, opened (seq 0), started (1), retry (2), verify-only re-start
/// (3), retry (4), verify-only re-start (5), terminal (6), closed (7): two
/// DISTINCT retry records under one trial key.
fn retry_run_drafts(run_id: &str, repetitions: &[RepetitionKey]) -> Vec<EnvelopeDraft> {
    let key = trial(&repetitions[0], 0);
    let mut drafts = Vec::new();
    let mut seq = 0_u64;
    let mut committed = |entity_id: EntityId, payload: ObservationPayload| {
        let draft = EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id,
            entity_revision: EntityRevision(seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition { generation: 0, seq }),
            payload,
        };
        seq += 1;
        draft
    };
    drafts.push(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: repetitions.to_vec(),
            concurrency: 1,
        },
    });
    drafts.push(committed(
        EntityId::Run,
        ObservationPayload::GenerationOpened {
            generation: 0,
            plan_digest: "plan-digest".to_owned(),
            comparability_key: "comparability-key".to_owned(),
            aiperf: "aiperf 1.0".to_owned(),
        },
    ));
    drafts.push(committed(
        trial_entity(&key),
        ObservationPayload::TrialStarted { verify_only: false },
    ));
    for _ in 0..2 {
        drafts.push(committed(
            trial_entity(&key),
            ObservationPayload::TrialRetry {
                cause: RetryCauseObservation::Infrastructure {
                    cause: InfrastructureCause::ContainerLost,
                },
                verify_only: true,
            },
        ));
        drafts.push(committed(
            trial_entity(&key),
            ObservationPayload::TrialStarted { verify_only: true },
        ));
    }
    drafts.push(committed(
        trial_entity(&key),
        finished_payload(&key, scored(true), Some(1.0)),
    ));
    drafts.push(committed(
        EntityId::Run,
        ObservationPayload::GenerationClosed { complete: true },
    ));
    drafts
}

/// The FIRST of two distinct retry records on one trial drops live, the
/// later one applies; the repair replay then re-applies the full record set
/// in journal order. The dropped earlier record is a distinct additional
/// execution, never a stale replay of the later one: it must apply and
/// count. A latest-wins guard would classify it stale and leave the trial's
/// retry count short.
#[test]
fn an_earlier_retry_restored_by_replay_is_not_stale_against_the_later_one() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = retry_run_drafts("run-repair-retry", &repetitions);
    // The first verify-only retry record is the drop.
    let drop_index = 3;
    assert!(matches!(
        drafts[drop_index].payload,
        ObservationPayload::TrialRetry { .. }
    ));
    let dropped_retry_position = drafts[drop_index].journal;

    let reference = reference_projector("run-repair-retry", &clock, &drafts);
    let (mut holed, queue) = project_with_drop("run-repair-retry", &clock, &drafts, drop_index);

    // Live, only the later retry record landed: the count is short by the
    // drop, and the later record holds the retry dimension's latest position.
    assert_eq!(holed.snapshot().aggregates.retry_trials, 1);
    assert_eq!(reference.snapshot().aggregates.retry_trials, 2);

    // Repair: re-apply the full committed record set. The dropped earlier
    // retry is a distinct record — it applies (never stale against the later
    // one); the later one dedupes exactly.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut restored = false;
    for envelope in &repaired {
        let outcome = holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity");
        if envelope.journal == dropped_retry_position {
            assert_eq!(
                outcome,
                ApplyOutcome::Applied,
                "the dropped earlier retry is a distinct record, never stale"
            );
            restored = true;
        }
    }
    assert!(restored, "the replay carried the dropped retry record");
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
    assert_eq!(
        holed.snapshot().aggregates.retry_trials,
        2,
        "the restored earlier retry counts"
    );

    // A repeated repair read stays exactly idempotent: every record dedupes.
    let again = queue.stamp_repair_block(drafts.clone());
    for envelope in &again {
        assert_ne!(
            holed
                .apply(envelope)
                .expect("repair envelopes satisfy identity"),
            ApplyOutcome::Applied,
            "a repeated replay re-applies nothing"
        );
    }
    assert_eq!(holed.snapshot().aggregates.retry_trials, 2);
}

/// Fixture: seed, opened (seq 0), then `MAX_UNPROJECTED_RECORD_KINDS +
/// extra_kinds` distinct unprojected record kinds at dense journal positions,
/// so exactly `extra_kinds` records fold into the overflow marker.
fn unprojected_overflow_drafts(
    run_id: &str,
    repetitions: &[RepetitionKey],
    extra_kinds: u64,
) -> Vec<EnvelopeDraft> {
    let mut drafts = Vec::new();
    let mut seq = 0_u64;
    let mut committed = |entity_id: EntityId, payload: ObservationPayload| {
        let draft = EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id,
            entity_revision: EntityRevision(seq),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition { generation: 0, seq }),
            payload,
        };
        seq += 1;
        draft
    };
    drafts.push(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(0),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::MembershipSeeded {
            repetitions: repetitions.to_vec(),
            concurrency: 1,
        },
    });
    drafts.push(committed(
        EntityId::Run,
        ObservationPayload::GenerationOpened {
            generation: 0,
            plan_digest: "plan-digest".to_owned(),
            comparability_key: "comparability-key".to_owned(),
            aiperf: "aiperf 1.0".to_owned(),
        },
    ));
    for index in 0..(bounds::MAX_UNPROJECTED_RECORD_KINDS as u64 + extra_kinds) {
        drafts.push(committed(
            EntityId::Run,
            ObservationPayload::LifecycleRecordUnprojected {
                record_kind: format!("kind-{index:04}"),
            },
        ));
    }
    drafts
}

/// The overflow marker's folded count from the snapshot presentation.
fn folded_count(snapshot: &ObserveSnapshot) -> usize {
    snapshot
        .unprojected_lifecycle_records
        .iter()
        .find(|record| {
            record
                .record_kind
                .starts_with("[unprojected record kinds capped:")
        })
        .map(|record| record.record_kind.clone())
        .unwrap_or_default()
        .strip_prefix("[unprojected record kinds capped: ")
        .and_then(|rest| rest.split(' ').next())
        .and_then(|count| count.parse::<usize>().ok())
        .unwrap_or_default()
}

/// A record folded past the retained-kind bound dedupes exactly by journal
/// position. Live, the first folded record drops; the repair replay must
/// restore it exactly once while re-applying the identical second folded
/// record as a duplicate — never double-counting the marker. A repeated
/// repair read stays exactly idempotent.
#[test]
fn folded_unprojected_records_dedupe_exactly_under_repair_replay() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-unprojected";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = unprojected_overflow_drafts(run_id, &repetitions, 2);
    // drafts: seed, opened, then the kinds — the first kind PAST the
    // retained-kind bound (the first fold) is the drop.
    let drop_index = 2 + bounds::MAX_UNPROJECTED_RECORD_KINDS;
    assert!(matches!(
        drafts[drop_index].payload,
        ObservationPayload::LifecycleRecordUnprojected { .. }
    ));
    let dropped_fold_position = drafts[drop_index].journal;

    let reference = reference_projector(run_id, &clock, &drafts);
    let (mut holed, queue) = project_with_drop(run_id, &clock, &drafts, drop_index);

    // Live, only the second folded record counted.
    assert_eq!(folded_count(&holed.snapshot()), 1);
    assert_eq!(folded_count(&reference.snapshot()), 2);

    // Repair: the dropped record folds in exactly once; the identical replay
    // of the record that already folded is a duplicate, never a second count.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut restored = false;
    for envelope in &repaired {
        let outcome = holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity");
        if envelope.journal == dropped_fold_position {
            assert_eq!(
                outcome,
                ApplyOutcome::Applied,
                "the dropped folded record counts exactly once"
            );
            restored = true;
        }
    }
    assert!(restored, "the replay carried the dropped folded record");
    assert_eq!(folded_count(&holed.snapshot()), 2);
    assert_state_parity(&holed.snapshot(), &reference.snapshot());

    // A repeated repair read re-folds nothing.
    let again = queue.stamp_repair_block(drafts.clone());
    for envelope in &again {
        assert_ne!(
            holed
                .apply(envelope)
                .expect("repair envelopes satisfy identity"),
            ApplyOutcome::Applied,
            "a repeated replay re-applies nothing"
        );
    }
    assert_eq!(folded_count(&holed.snapshot()), 2);
}

/// Fixture: an OPEN run — seed, opened (generation 0, seq 0), one start
/// (seq 1) — with no close record, so a live admission pause is the final
/// admission fact.
fn open_run_drafts(run_id: &str, repetitions: &[RepetitionKey]) -> Vec<EnvelopeDraft> {
    let key = trial(&repetitions[0], 0);
    vec![
        EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::MembershipSeeded {
                repetitions: repetitions.to_vec(),
                concurrency: 1,
            },
        },
        EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: 0,
                seq: 0,
            }),
            payload: ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "plan-digest".to_owned(),
                comparability_key: "comparability-key".to_owned(),
                aiperf: "aiperf 1.0".to_owned(),
            },
        },
        EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: trial_entity(&key),
            entity_revision: EntityRevision(1),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: 0,
                seq: 1,
            }),
            payload: ObservationPayload::TrialStarted { verify_only: false },
        },
    ]
}

/// Negative control: the committed generation open drops live; a live
/// admission pause applies after it (the projection pauses without ever
/// seeing the open); the journal repair replay then restores the open
/// record. The pause is the NEWER fact — its producer generation tag matches
/// the restored open's generation (the breaker trips only once that
/// generation's execution runs) — and the repaired open must not reset the
/// admission axis: admission stays Paused and the repaired projection
/// matches a reference that never dropped. The pause's retained revision
/// guard keeps a redelivery an exact duplicate rather than a restore.
#[test]
fn a_repaired_open_never_erases_a_newer_live_admission_pause() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = open_run_drafts(run_id, &repetitions);
    // Seed, OPENED — the drop —, started.
    let drop_index = 1;
    assert!(matches!(
        drafts[drop_index].payload,
        ObservationPayload::GenerationOpened { .. }
    ));

    // The reference sees the full record set, then the live pause.
    let mut reference = reference_projector(run_id, &clock, &drafts);
    let mut reference_stream = Stream::new(run_id);
    assert_eq!(
        reference
            .apply(&reference_stream.live(
                EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 0,
                },
            ))
            .expect("the reference stream satisfies the run's identity"),
        ApplyOutcome::Applied
    );
    assert_eq!(reference.snapshot().admission, AdmissionStatus::Paused);

    let (mut holed, queue) = project_with_drop(run_id, &clock, &drafts, drop_index);
    // Live, the pause lands after the lost open: the projection paused
    // without ever seeing the generation open — the hole sits at the
    // durable frontier, with the start already projected past it.
    let mut live_stream = Stream::new(run_id);
    let pause = live_stream.live(
        EntityId::Run,
        ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 0,
        },
    );
    assert_eq!(holed.apply(&pause).expect("applies"), ApplyOutcome::Applied);
    let stalled = holed.snapshot();
    assert_eq!(stalled.admission, AdmissionStatus::Paused);
    assert_eq!(
        stalled.journal,
        Some(JournalPosition {
            generation: 0,
            seq: 1
        }),
        "the start applied past the dropped open's hole"
    );

    // Repair: the full committed record set replays; only the lost open
    // re-applies — and it must not erase the newer pause.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut applied = 0;
    for envelope in &repaired {
        if holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity")
            == ApplyOutcome::Applied
        {
            applied += 1;
        }
    }
    assert_eq!(
        applied, 1,
        "exactly the dropped open re-applies; the rest are guarded no-ops"
    );
    assert_eq!(
        holed.snapshot().admission,
        AdmissionStatus::Paused,
        "the newer live pause survives the repaired open"
    );

    // The pause's retained revision guard makes a redelivery an exact
    // duplicate — the state was never clobbered, so nothing needs
    // restoring.
    assert_eq!(
        holed.apply(&pause).expect("applies"),
        ApplyOutcome::Duplicate
    );
    assert_eq!(holed.snapshot().admission, AdmissionStatus::Paused);

    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Minimal case: with only the journal-less seed applied, the open drops and
/// the pause is learned before ANY journaled record. The pause's generation
/// tag (the generation the producer was executing) matches the lost open's
/// generation, so the repair replay still must not reset the admission axis.
#[test]
fn a_repaired_open_preserves_a_pause_learned_before_any_journaled_record() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-frontierless";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    // Seed, OPENED — the drop — and nothing else: the pause is learned before
    // any journaled record projected.
    let drafts = open_run_drafts(run_id, &repetitions)[..2].to_vec();
    let drop_index = 1;
    assert!(matches!(
        drafts[drop_index].payload,
        ObservationPayload::GenerationOpened { .. }
    ));

    let mut reference = reference_projector(run_id, &clock, &drafts);
    let mut reference_stream = Stream::new(run_id);
    assert_eq!(
        reference
            .apply(&reference_stream.live(
                EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 0,
                },
            ))
            .expect("the reference stream satisfies the run's identity"),
        ApplyOutcome::Applied
    );
    assert_eq!(reference.snapshot().admission, AdmissionStatus::Paused);

    let (mut holed, queue) = project_with_drop(run_id, &clock, &drafts, drop_index);
    let mut live_stream = Stream::new(run_id);
    assert_eq!(
        holed
            .apply(&live_stream.live(
                EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 0,
                },
            ))
            .expect("applies"),
        ApplyOutcome::Applied
    );
    let stalled = holed.snapshot();
    assert_eq!(stalled.admission, AdmissionStatus::Paused);
    assert_eq!(
        stalled.journal, None,
        "no journaled record has projected: the journal watermark is unset"
    );

    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut applied = 0;
    for envelope in &repaired {
        if holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity")
            == ApplyOutcome::Applied
        {
            applied += 1;
        }
    }
    assert_eq!(
        applied, 1,
        "exactly the dropped open re-applies; the seed dedupes"
    );
    assert_eq!(
        holed.snapshot().admission,
        AdmissionStatus::Paused,
        "the pause learned before any journaled record survives the repaired open"
    );
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Two folded records of ONE kind inflate the folded set by two (the set
/// counts journal positions), so the marker must name folded RECORDS, never
/// kinds — the folded kinds themselves are not retained, and a "further
/// kinds" count would mislabel them.
#[test]
fn the_overflow_marker_counts_folded_records_not_kinds() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-overflow-marker";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    // Seed, opened, the retained-kind bound's worth of distinct kinds, then
    // one folded kind's first record...
    let mut drafts = unprojected_overflow_drafts(run_id, &repetitions, 1);
    // ...and a SECOND record of that same folded kind: the folded kind never
    // enters the retained map, so its second record folds too — two folded
    // records, one folded kind.
    let folded_seq = bounds::MAX_UNPROJECTED_RECORD_KINDS as u64 + 2;
    drafts.push(EnvelopeDraft {
        run_id: run_id.to_owned(),
        observation_epoch: ObservationEpoch(0),
        entity_id: EntityId::Run,
        entity_revision: EntityRevision(folded_seq),
        authority: Authority::CommittedLifecycle,
        observed_at_ns: 0,
        producer: None,
        journal: Some(JournalPosition {
            generation: 0,
            seq: folded_seq,
        }),
        payload: ObservationPayload::LifecycleRecordUnprojected {
            record_kind: format!("kind-{:04}", bounds::MAX_UNPROJECTED_RECORD_KINDS),
        },
    });

    let projector = reference_projector(run_id, &clock, &drafts);
    let snapshot = projector.snapshot();
    assert_eq!(
        folded_count(&snapshot),
        2,
        "two records of one kind folded past the bound"
    );
    let marker = &snapshot
        .unprojected_lifecycle_records
        .iter()
        .find(|record| {
            record
                .record_kind
                .starts_with("[unprojected record kinds capped:")
        })
        .expect("the overflow marker row is present")
        .record_kind;
    assert!(
        marker.contains("2 further records"),
        "the marker counts folded records, not kinds: {marker}"
    );
}

/// Fixture: seed; generation 0 opens (journal 0,0) and CLOSES (0,1);
/// generation 1 opens (1,0) — the drop — and one start lands in it (1,1). A
/// live admission pause then applies while the projection's admission axis
/// still presents Closed (the dropped open never arrived, so the prior
/// generation's close is the axis's latest fact).
fn closed_then_reopened_drafts(run_id: &str, repetitions: &[RepetitionKey]) -> Vec<EnvelopeDraft> {
    let key = trial(&repetitions[0], 0);
    let committed =
        |seq: u64, generation: u32, entity_id: EntityId, payload: ObservationPayload| {
            EnvelopeDraft {
                run_id: run_id.to_owned(),
                observation_epoch: ObservationEpoch(0),
                entity_id,
                entity_revision: EntityRevision(seq),
                authority: Authority::CommittedLifecycle,
                observed_at_ns: 0,
                producer: None,
                journal: Some(JournalPosition { generation, seq }),
                payload,
            }
        };
    vec![
        EnvelopeDraft {
            run_id: run_id.to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: None,
            payload: ObservationPayload::MembershipSeeded {
                repetitions: repetitions.to_vec(),
                concurrency: 1,
            },
        },
        committed(
            0,
            0,
            EntityId::Run,
            ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "plan-digest".to_owned(),
                comparability_key: "comparability-key".to_owned(),
                aiperf: "aiperf 1.0".to_owned(),
            },
        ),
        committed(
            1,
            0,
            EntityId::Run,
            ObservationPayload::GenerationClosed { complete: true },
        ),
        committed(
            0,
            1,
            EntityId::Run,
            ObservationPayload::GenerationOpened {
                generation: 1,
                plan_digest: "plan-digest".to_owned(),
                comparability_key: "comparability-key".to_owned(),
                aiperf: "aiperf 1.0".to_owned(),
            },
        ),
        committed(
            1,
            1,
            trial_entity(&key),
            ObservationPayload::TrialStarted { verify_only: false },
        ),
    ]
}

/// Negative control: prior generation closed → the next generation's open
/// dropped live → newer-generation activity and a live admission pause
/// applied (the pause's VALUE must be retained even while the closed
/// generation presents Closed) → the journal repair replay restores the
/// dropped open. The pause postdates the restored open — its producer
/// generation tag names the newer generation the start already projected
/// into — so the repaired projection presents Paused, never the stale reset
/// to Open a discarded pause value would select.
#[test]
fn a_repaired_open_preserves_a_pause_learned_while_closed() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-closed";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = closed_then_reopened_drafts(run_id, &repetitions);
    // Seed, opened(0), closed(0), OPENED(1) — the drop —, started(1).
    let drop_index = 3;
    assert!(matches!(
        drafts[drop_index].payload,
        ObservationPayload::GenerationOpened { generation: 1, .. }
    ));

    // The reference sees the full record set, then the live pause: the
    // generation-1 open resets the axis to Open and the pause then pauses.
    let mut reference = reference_projector(run_id, &clock, &drafts);
    let mut reference_stream = Stream::new(run_id);
    assert_eq!(
        reference
            .apply(&reference_stream.live(
                EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 1,
                },
            ))
            .expect("the reference stream satisfies the run's identity"),
        ApplyOutcome::Applied
    );
    assert_eq!(reference.snapshot().admission, AdmissionStatus::Paused);

    let (mut holed, queue) = project_with_drop(run_id, &clock, &drafts, drop_index);
    // Live, the pause lands while the axis presents Closed (the generation-0
    // close is its latest fact): the pause is retained — value and tag — but
    // a pause fact never reopens a closed generation's presentation.
    let mut live_stream = Stream::new(run_id);
    let pause = live_stream.live(
        EntityId::Run,
        ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 1,
        },
    );
    assert_eq!(holed.apply(&pause).expect("applies"), ApplyOutcome::Applied);
    let stalled = holed.snapshot();
    assert_eq!(stalled.admission, AdmissionStatus::Closed);
    assert_eq!(
        stalled.journal,
        Some(JournalPosition {
            generation: 1,
            seq: 1
        }),
        "the newer generation's start applied past the dropped open's hole"
    );

    // Repair: the full committed record set replays; only the lost
    // generation-1 open re-applies — and the retained pause is the newer
    // fact, so the restored open presents Paused.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut applied = 0;
    for envelope in &repaired {
        if holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity")
            == ApplyOutcome::Applied
        {
            applied += 1;
        }
    }
    assert_eq!(
        applied, 1,
        "exactly the dropped open re-applies; the rest are guarded no-ops"
    );
    assert_eq!(
        holed.snapshot().admission,
        AdmissionStatus::Paused,
        "the pause learned while Closed survives the repaired open"
    );
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Failing combination: generation 0 closes; generation 1 genuinely opens
/// and executes, but its open AND every later committed observation drop
/// before projection — so the live admission pause (the breaker tripped
/// while generation 1 ran) anchors its provisional frontier at the PRIOR
/// generation's close, the newest position the projection ever saw. The
/// repair replay restores generation 1's open BEYOND that anchor — and must
/// still preserve the pause: the pause carries the producer's generation
/// causality (it was learned while generation 1 executed), which makes it
/// the newer fact for that generation's restored open. The repaired
/// projection matches a reference that never dropped.
#[test]
fn a_repaired_open_preserves_a_pause_when_the_whole_newer_generation_dropped() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-whole-generation-drop";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = closed_then_reopened_drafts(run_id, &repetitions);
    // Seed, opened(0), closed(0), OPENED(1) + STARTED(1) — both dropped:
    // generation 1 leaves no committed trace in the live projection.
    let drop_indices = [3, 4];
    assert!(matches!(
        drafts[drop_indices[0]].payload,
        ObservationPayload::GenerationOpened { generation: 1, .. }
    ));
    assert!(matches!(
        drafts[drop_indices[1]].payload,
        ObservationPayload::TrialStarted { .. }
    ));

    // The reference sees the full record set, then the live pause: the
    // generation-1 open resets the axis to Open and the pause then pauses.
    let mut reference = reference_projector(run_id, &clock, &drafts);
    let mut reference_stream = Stream::new(run_id);
    assert_eq!(
        reference
            .apply(&reference_stream.live(
                EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 1,
                },
            ))
            .expect("the reference stream satisfies the run's identity"),
        ApplyOutcome::Applied
    );
    assert_eq!(reference.snapshot().admission, AdmissionStatus::Paused);

    let (mut holed, queue) = project_with_drops(run_id, &clock, &drafts, &drop_indices);
    // Live, the pause lands while the axis presents Closed (the generation-0
    // close is the newest committed fact the projection ever saw): the pause
    // is retained — tagged to the generation that was executing when the
    // breaker tripped — without reopening the closed presentation.
    let mut live_stream = Stream::new(run_id);
    let pause = live_stream.live(
        EntityId::Run,
        ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 1,
        },
    );
    assert_eq!(holed.apply(&pause).expect("applies"), ApplyOutcome::Applied);
    let stalled = holed.snapshot();
    assert_eq!(stalled.admission, AdmissionStatus::Closed);
    assert_eq!(
        stalled.journal,
        Some(JournalPosition {
            generation: 0,
            seq: 1
        }),
        "the projection's durable frontier is the PRIOR generation's close"
    );

    // Repair: the full committed record set replays; generation 1's open and
    // start re-apply — and the open must not erase the newer pause.
    let repaired = queue.stamp_repair_block(drafts.clone());
    let mut applied = 0;
    for envelope in &repaired {
        if holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity")
            == ApplyOutcome::Applied
        {
            applied += 1;
        }
    }
    assert_eq!(
        applied, 2,
        "exactly the dropped open and start re-apply; the rest are guarded no-ops"
    );
    assert_eq!(
        holed.snapshot().admission,
        AdmissionStatus::Paused,
        "the pause learned while generation 1 executed survives its repaired open"
    );
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Control (b): a pause retained from generation 0 must NOT survive a
/// genuinely newer generation's open — the replayed open of generation 1 is
/// newer than a generation-0 pause, so the axis resets to Open exactly as if
/// the run had never dropped.
#[test]
fn a_replayed_open_of_a_newer_generation_resets_a_retained_pause() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-newer-generation";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = closed_then_reopened_drafts(run_id, &repetitions);
    // Seed, opened(0), closed(0), OPENED(1) — the drop —, started(1).
    let drop_indices = [3];
    assert!(matches!(
        drafts[drop_indices[0]].payload,
        ObservationPayload::GenerationOpened { generation: 1, .. }
    ));

    // The reference sees the full record set and no pause at all.
    let reference = reference_projector(run_id, &clock, &drafts);

    let (mut holed, queue) = project_with_drops(run_id, &clock, &drafts, &drop_indices);
    // The pause was learned while generation 0 executed (its tag), retained
    // through the generation-0 close.
    let mut live_stream = Stream::new(run_id);
    let pause = live_stream.live(
        EntityId::Run,
        ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 0,
        },
    );
    assert_eq!(holed.apply(&pause).expect("applies"), ApplyOutcome::Applied);
    assert_eq!(holed.snapshot().admission, AdmissionStatus::Closed);

    // Repair restores the dropped generation-1 open: genuinely newer than
    // the retained generation-0 pause, so the axis resets to Open.
    let repaired = queue.stamp_repair_block(drafts.clone());
    for envelope in &repaired {
        let _ = holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity");
    }
    assert_eq!(
        holed.snapshot().admission,
        AdmissionStatus::Open,
        "a genuinely newer generation's open resets the older pause"
    );
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Control (c): a newer resume (is_paused false) tagged to the dropped
/// generation supersedes the earlier pause, so the repaired open presents
/// Open — the retained VALUE decides, never the pause's mere presence.
#[test]
fn a_repaired_open_presents_open_after_a_newer_resume() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-resumed";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = closed_then_reopened_drafts(run_id, &repetitions);
    let drop_indices = [3, 4];

    // The reference: full record set, then the pause, then the resume.
    let mut reference = reference_projector(run_id, &clock, &drafts);
    let mut reference_stream = Stream::new(run_id);
    for is_paused in [true, false] {
        assert_eq!(
            reference
                .apply(&reference_stream.live(
                    EntityId::Run,
                    ObservationPayload::AdmissionPaused {
                        is_paused,
                        reason: None,
                        generation: 1,
                    },
                ))
                .expect("the reference stream satisfies the run's identity"),
            ApplyOutcome::Applied
        );
    }
    assert_eq!(reference.snapshot().admission, AdmissionStatus::Open);

    let (mut holed, queue) = project_with_drops(run_id, &clock, &drafts, &drop_indices);
    let mut live_stream = Stream::new(run_id);
    for is_paused in [true, false] {
        assert_eq!(
            holed
                .apply(&live_stream.live(
                    EntityId::Run,
                    ObservationPayload::AdmissionPaused {
                        is_paused,
                        reason: None,
                        generation: 1,
                    },
                ))
                .expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let repaired = queue.stamp_repair_block(drafts.clone());
    for envelope in &repaired {
        let _ = holed
            .apply(envelope)
            .expect("repair envelopes satisfy identity");
    }
    assert_eq!(
        holed.snapshot().admission,
        AdmissionStatus::Open,
        "the newer resume lets the repaired open present Open"
    );
    assert_state_parity(&holed.snapshot(), &reference.snapshot());
}

/// Control (d): a delayed pause tagged to an OLDER generation must not pause
/// the newer generation presenting Open — the fact is retained under its
/// revision guard but never moves the newer generation's axis.
#[test]
fn a_delayed_older_generation_pause_never_pauses_a_newer_open_generation() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-delayed";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = closed_then_reopened_drafts(run_id, &repetitions);
    // Everything applies: generation 1 is open and running.
    let mut projector = reference_projector(run_id, &clock, &drafts);
    assert_eq!(projector.snapshot().admission, AdmissionStatus::Open);

    // A pause emitted back in generation 0 arrives only now.
    let mut live_stream = Stream::new(run_id);
    assert_eq!(
        projector
            .apply(&live_stream.live(
                EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 0,
                },
            ))
            .expect("applies under the revision guard"),
        ApplyOutcome::Applied
    );
    assert_eq!(
        projector.snapshot().admission,
        AdmissionStatus::Open,
        "the delayed older-generation pause never moves the newer generation's axis"
    );
}

/// With a NEWER generation's pause already retained, an admission fact
/// tagged to an OLDER generation must never overwrite the retained tag and
/// value — however high its revision. The tag is what orders a journal
/// repair replay that restores a dropped open against the retained pause, so
/// adopting the older tag before the stale-generation check would let that
/// restore erase the newer generation's admission state. The guard runs
/// before the value is adopted: the reordered (or foreign) fact is stale
/// outright — unlike control (d), where no admission fact is retained yet
/// and the delayed older-generation fact is legitimately adopted without
/// moving the presented axis.
#[test]
fn an_older_generation_admission_fact_never_overwrites_the_retained_tag() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let run_id = "run-repair-admission-tag-guard";
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let mut projector = new_projector(run_id, &clock);
    let mut stream = Stream::new(run_id);
    let key = trial(&repetitions[0], 0);

    // Seed, generation 0 opened, one start: the run is mid-execution.
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // The breaker trips during generation 1's execution: the live pause is
    // tagged to generation 1 (its open record has not projected — the
    // projection's journal high-water still sits on generation 0).
    let pause = stream.live(
        EntityId::Run,
        ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 1,
        },
    );
    assert_eq!(
        projector.apply(&pause).expect("applies"),
        ApplyOutcome::Applied
    );
    assert_eq!(projector.snapshot().admission, AdmissionStatus::Paused);

    // A reordered (or foreign) resume tagged to the OLDER generation 0
    // arrives with a HIGHER revision: stale outright — the retained tag and
    // value stay the newer generation-1 pause and the presented axis never
    // moves.
    let stale_resume = stream.live(
        EntityId::Run,
        ObservationPayload::AdmissionPaused {
            is_paused: false,
            reason: None,
            generation: 0,
        },
    );
    assert_eq!(
        projector.apply(&stale_resume).expect("applies"),
        ApplyOutcome::Stale,
        "an older-generation admission fact is stale whatever its revision"
    );
    assert_eq!(projector.snapshot().admission, AdmissionStatus::Paused);

    // The journal repair replay restores generation 1's dropped open: the
    // retained pause's tag matches the restored open's generation, so the
    // restore does not reset the axis — had the older fact's tag been
    // adopted, this restore would have erased the pause.
    let restored_open = stream.opened(1, 0);
    assert_eq!(
        projector.apply(&restored_open).expect("applies"),
        ApplyOutcome::Applied
    );
    assert_eq!(
        projector.snapshot().admission,
        AdmissionStatus::Paused,
        "the newer-generation pause survives the repaired open"
    );
}

/// The refused trial facts of the seed-drop probe fail closed with
/// IdentityMismatch, never a silently inferred membership: a dedicated
/// assertion on the exact error, so the repair proof above never masks a
/// fail-open regression.
#[test]
fn trial_facts_before_the_seed_fail_closed() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let drafts = run_drafts("run-repair-refused", &repetitions);
    let mut projector = new_projector("run-repair-refused", &clock);
    // Skip the seed; apply the first trial-scoped fact directly.
    let started = drafts
        .iter()
        .find(|draft| matches!(draft.payload, ObservationPayload::TrialStarted { .. }))
        .expect("the fixture carries a start")
        .clone()
        .into_envelope(StreamSequence(0));
    assert!(
        matches!(
            projector.apply(&started),
            Err(ObserveError::IdentityMismatch { .. })
        ),
        "a trial fact before the seed is an identity violation"
    );
}
