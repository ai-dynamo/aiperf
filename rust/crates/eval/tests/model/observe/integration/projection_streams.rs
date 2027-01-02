// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic projection streams: lifecycle semantics.
//!
//! Fixture streams 1–5: two profiles with
//! repetitions and hand-computed aggregates, a full infrastructure retry
//! keeping populations and identity, a verify-only rerun superseding under
//! one identity, a regrade generation boundary, and resume replay followed
//! by live appends without duplication.

use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::identity::{EntityId, JournalPosition, StreamSequence};
use aiperf_eval::model::observe::payload::{ObservationPayload, RetryCauseObservation};
use aiperf_eval::model::observe::reducer::ApplyOutcome;
use aiperf_eval::model::observe::snapshot::{
    AdmissionStatus, ExecutionStatus, RepetitionState, RunAggregates,
};
use aiperf_eval::model::report::classification::{
    ExclusionReason, TrialClassification, UnscoredReason,
};
use aiperf_eval::model::wire::trial::stage::TrialStage;

use crate::model_observe::harness::{
    Stream, TestClock, new_projector, repetition, scored, settled, trial, trial_entity, usage,
};

/// Fixture 1: two profiles × two tasks × two repetitions with hand-computed
/// aggregates, including a partial-reward scored-but-not-passed repetition.
#[test]
fn two_profiles_repetitions_hand_computed_aggregates() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-1", &clock);
    let mut stream = Stream::new("run-fixture-1");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-1", 1),
        repetition("profile-a", "task-2", 0),
        repetition("profile-a", "task-2", 1),
        repetition("profile-b", "task-1", 0),
        repetition("profile-b", "task-1", 1),
        repetition("profile-b", "task-2", 0),
        repetition("profile-b", "task-2", 1),
    ];
    let mut applied = Vec::new();
    let mut apply = |envelope: aiperf_eval::model::observe::envelope::ObservationEnvelope| {
        assert_eq!(
            projector
                .apply(&envelope)
                .expect("fixture envelopes are identity-consistent"),
            ApplyOutcome::Applied
        );
        applied.push(envelope.stream_sequence);
    };

    apply(stream.seed(&repetitions, 2));
    apply(stream.opened(0, 0));

    // profile-a / task-1 / rep 0: two known calls, scored pass.
    let a_t1_r0 = trial(&repetitions[0], 0);
    apply(stream.started(0, 1, &a_t1_r0, false));
    apply(stream.live(
        trial_entity(&a_t1_r0),
        ObservationPayload::TrialStageChanged {
            stage: TrialStage::Agent,
        },
    ));
    apply(stream.live(
        trial_entity(&a_t1_r0),
        settled(true, true, Some(usage(100, 50, 10))),
    ));
    apply(stream.live(
        trial_entity(&a_t1_r0),
        settled(true, true, Some(usage(200, 0, 20))),
    ));
    apply(stream.finished(0, 2, &a_t1_r0, scored(true), Some(1.0)));

    // profile-a / task-1 / rep 1: one issued call with unknown usage, then a
    // scored partial reward (0.5) that does not pass.
    let a_t1_r1 = trial(&repetitions[1], 0);
    apply(stream.started(0, 3, &a_t1_r1, false));
    apply(stream.live(trial_entity(&a_t1_r1), settled(true, false, None)));
    apply(stream.finished(0, 4, &a_t1_r1, scored(false), Some(0.5)));

    // profile-a / task-2 / rep 0: excluded.
    let a_t2_r0 = trial(&repetitions[2], 0);
    apply(stream.started(0, 5, &a_t2_r0, false));
    apply(stream.finished(
        0,
        6,
        &a_t2_r0,
        TrialClassification::Excluded {
            reason: ExclusionReason::AdmissionRefused,
        },
        None,
    ));

    // profile-b / task-1 / rep 0: unscored.
    let b_t1_r0 = trial(&repetitions[4], 0);
    apply(stream.started(0, 7, &b_t1_r0, false));
    apply(stream.finished(
        0,
        8,
        &b_t1_r0,
        TrialClassification::Unscored {
            reason: UnscoredReason::NoVerifierInput,
        },
        None,
    ));

    // profile-b / task-1 / rep 1: active with one known call.
    let b_t1_r1 = trial(&repetitions[5], 0);
    apply(stream.started(0, 9, &b_t1_r1, false));
    apply(stream.live(
        trial_entity(&b_t1_r1),
        settled(true, true, Some(usage(50, 10, 5))),
    ));
    apply(stream.live(
        trial_entity(&b_t1_r1),
        ObservationPayload::TrialStageChanged {
            stage: TrialStage::Agent,
        },
    ));

    let snapshot = projector.snapshot();
    assert_eq!(snapshot.snapshot_revision, 17);
    assert_eq!(snapshot.stream_boundary, Some(StreamSequence(16)));
    assert_eq!(
        snapshot.event_window.earliest,
        Some(StreamSequence(0)),
        "the default window retains the whole stream"
    );
    assert_eq!(snapshot.event_window.latest, Some(StreamSequence(16)));
    assert_eq!(
        snapshot.journal,
        Some(JournalPosition {
            generation: 0,
            seq: 9
        })
    );
    assert_eq!(snapshot.execution, ExecutionStatus::Running);
    assert_eq!(snapshot.admission, AdmissionStatus::Open);
    assert_eq!(snapshot.latest_generation_complete, None);
    assert_eq!(snapshot.admission_concurrency, Some(2));
    assert!(snapshot.gaps.is_empty());
    assert!(snapshot.next_cursor.is_none());

    let aggregates = snapshot.aggregates.clone();
    let expected = RunAggregates {
        requested_repetitions: 8,
        finished_repetitions: 4,
        active_trials: 1,
        pending_repetitions: 3,
        retry_trials: 0,
        scored: 2,
        excluded: 1,
        infrastructure_failed: 0,
        unscored: 1,
        harness_fault: 0,
        not_admitted_repetitions: 0,
        scoring_coverage: aiperf_eval::model::observe::capability::Coverage {
            known: 2,
            unknown: 6,
        },
        tasks_with_scored_coverage: 1,
        // task-1: 1 passed / 2 scored (the partial reward counts in the
        // denominator with passed=false); task-2 has no scored repetition.
        // Every terminal shares the native verified authority, so the plain
        // estimate carries the single-authority value.
        pass_at_1: Some(0.5),
        pass_at_1_by_authority: [(
            aiperf_eval::model::observe::snapshot::ScoreAuthority::AiperfVerified,
            0.5,
        )]
        .into_iter()
        .collect(),
        token_usage: aiperf_eval::model::observe::snapshot::TokenTotals {
            prompt_tokens: 350,
            cached_prompt_tokens: 60,
            completion_tokens: 35,
            calls_known: 3,
            calls_unknown: 1,
        },
    };
    assert_eq!(aggregates, expected);

    // The trial rows carry per-trial state under stable identities.
    let row = |profile: &str, task: &str, repetition_index: u32| {
        snapshot
            .repetitions
            .iter()
            .find(|row| row.repetition == repetition(profile, task, repetition_index))
            .expect("every member trial has a row")
            .clone()
    };
    assert_eq!(
        row("profile-a", "task-1", 0).state,
        RepetitionState::Finished {
            trial_index: 0,
            classification: scored(true),
            authority: Authority::CommittedLifecycle,
        }
    );
    assert_eq!(row("profile-a", "task-1", 0).settled_calls, 2);
    assert_eq!(
        row("profile-a", "task-1", 1).state,
        RepetitionState::Finished {
            trial_index: 0,
            classification: scored(false),
            authority: Authority::CommittedLifecycle,
        }
    );
    assert_eq!(
        row("profile-a", "task-2", 1).state,
        RepetitionState::Pending
    );
    assert_eq!(
        row("profile-b", "task-1", 1).state,
        RepetitionState::Active {
            trial_index: 0,
            stage: Some(TrialStage::Agent),
        }
    );

    // The one live trial row mirrors the trial's active trial.
    assert_eq!(snapshot.live_trials.len(), 1);
    assert_eq!(snapshot.live_trials[0].trial, b_t1_r1);
    assert_eq!(snapshot.live_trials[0].stage, Some(TrialStage::Agent));
    assert_eq!(snapshot.live_trials[0].settled_calls, 1);
    assert!(snapshot.live_trials[0].started_at_ns.is_some());

    // The injected clock stamps generation time; re-snapshotting without new
    // facts moves only `generated_at_ns`.
    let before = snapshot;
    clock.set(1_700_000_200_000_000_000);
    let after = projector.snapshot();
    assert_eq!(after.snapshot_revision, before.snapshot_revision);
    assert!(after.generated_at_ns > before.generated_at_ns);
    assert_eq!(after.aggregates, before.aggregates);
}

/// Fixture 2: a full infrastructure retry keeps the requested population and
/// the trial identity; the superseded trial's usage stays in the resource
/// totals.
#[test]
fn full_infra_retry_keeps_populations_and_identity() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-2", &clock);
    let mut stream = Stream::new("run-fixture-2");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-1", 1),
    ];
    for envelope in [stream.seed(&repetitions, 1), stream.opened(0, 0)] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let rep0 = trial(&repetitions[0], 0);
    for envelope in [
        stream.started(0, 1, &rep0, false),
        stream.live(
            trial_entity(&rep0),
            settled(true, true, Some(usage(10, 0, 1))),
        ),
        stream.finished(
            0,
            2,
            &rep0,
            TrialClassification::InfrastructureFailed {
                cause: InfrastructureCause::ContainerLost,
                trials: 1,
            },
            None,
        ),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // Mid-retry: the latest accepted terminal is the infrastructure failure.
    let mid = projector.snapshot().aggregates;
    assert_eq!(mid.requested_repetitions, 2);
    assert_eq!(mid.finished_repetitions, 1);
    assert_eq!(mid.infrastructure_failed, 1);
    assert_eq!(mid.pending_repetitions, 1);
    assert_eq!(mid.retry_trials, 0);

    let rep0_retry = trial(&repetitions[0], 1);
    let rep1 = trial(&repetitions[1], 0);
    for envelope in [
        stream.committed(
            0,
            3,
            trial_entity(&rep0),
            ObservationPayload::TrialRetry {
                cause: RetryCauseObservation::Infrastructure {
                    cause: InfrastructureCause::ContainerLost,
                },
                verify_only: false,
            },
        ),
        stream.started(0, 4, &rep0_retry, false),
        stream.live(
            trial_entity(&rep0_retry),
            settled(true, true, Some(usage(20, 0, 2))),
        ),
        stream.finished(0, 5, &rep0_retry, scored(true), Some(1.0)),
        stream.started(0, 6, &rep1, false),
        stream.finished(0, 7, &rep1, scored(true), Some(1.0)),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let snapshot = projector.snapshot();
    let aggregates = snapshot.aggregates;
    // The requested population and trial identities are unchanged by the
    // retry; the retry trial is a resource count, never a denominator.
    assert_eq!(aggregates.requested_repetitions, 2);
    assert_eq!(aggregates.finished_repetitions, 2);
    assert_eq!(aggregates.scored, 2);
    assert_eq!(aggregates.infrastructure_failed, 0);
    assert_eq!(aggregates.retry_trials, 1);
    assert_eq!(aggregates.active_trials, 0);
    assert_eq!(aggregates.pass_at_1, Some(1.0));
    // Resource usage includes the superseded trial's settled call.
    assert_eq!(aggregates.token_usage.prompt_tokens, 30);
    assert_eq!(aggregates.token_usage.completion_tokens, 3);
    assert_eq!(aggregates.token_usage.calls_known, 2);
    assert_eq!(aggregates.token_usage.calls_unknown, 0);

    let rep0_row = snapshot
        .repetitions
        .iter()
        .find(|row| row.repetition == repetitions[0])
        .expect("member trial row");
    assert_eq!(
        rep0_row.state,
        RepetitionState::Finished {
            trial_index: 1,
            classification: scored(true),
            authority: Authority::CommittedLifecycle,
        }
    );
}

/// Fixture 3: a verify-only rerun supersedes the earlier terminal under one
/// trial identity; the trial row is never duplicated.
#[test]
fn verify_only_rerun_supersedes_under_one_identity() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-3", &clock);
    let mut stream = Stream::new("run-fixture-3");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    let seed = stream.seed(&repetitions, 1);
    let opened = stream.opened(0, 0);
    let started = stream.started(0, 1, &key, false);
    let call = stream.live(
        trial_entity(&key),
        settled(true, true, Some(usage(5, 0, 1))),
    );
    let first_terminal = stream.finished(0, 2, &key, scored(false), Some(0.0));
    for envelope in [seed, opened, started, call, first_terminal.clone()] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let mid = projector.snapshot().aggregates;
    assert_eq!(mid.finished_repetitions, 1);
    assert_eq!(mid.scored, 1);
    // Zero with coverage: scored, passed=false over one task.
    assert_eq!(mid.pass_at_1, Some(0.0));

    let retry = stream.committed(
        0,
        3,
        trial_entity(&key),
        ObservationPayload::TrialRetry {
            cause: RetryCauseObservation::Provider {
                class: aiperf_core::model::agent::stop::ProviderFailureClass::Unavailable,
            },
            verify_only: true,
        },
    );
    let restarted = stream.started(0, 4, &key, true);
    for envelope in [retry, restarted] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    // The rerun re-opened the one trial: the trial is active again on the
    // execution axis, while the accepted terminal stays retained in the
    // durable counts until the rerun's own terminal supersedes it (matching
    // `eval-scheduler`'s `final_outcomes` fold).
    let rerun = projector.snapshot();
    assert_eq!(rerun.aggregates.finished_repetitions, 1);
    assert_eq!(rerun.aggregates.scored, 1);
    assert_eq!(rerun.aggregates.pass_at_1, Some(0.0));
    assert_eq!(rerun.aggregates.active_trials, 1);
    // A verify-only rerun reuses the trial key; the retry record still
    // counts as an additional execution under the original trial (never an
    // additional requested repetition).
    assert_eq!(rerun.aggregates.retry_trials, 1);
    assert_eq!(
        rerun.repetitions[0].state,
        RepetitionState::Active {
            trial_index: 0,
            stage: None,
        }
    );

    let second_terminal = stream.finished(0, 5, &key, scored(true), Some(1.0));
    assert_eq!(
        projector.apply(&second_terminal).expect("applies"),
        ApplyOutcome::Applied
    );

    let snapshot = projector.snapshot();
    assert_eq!(snapshot.repetitions.len(), 1, "one identity, one row");
    assert_eq!(
        snapshot.repetitions[0].state,
        RepetitionState::Finished {
            trial_index: 0,
            classification: scored(true),
            authority: Authority::CommittedLifecycle,
        }
    );
    assert_eq!(snapshot.aggregates.finished_repetitions, 1);
    assert_eq!(snapshot.aggregates.pass_at_1, Some(1.0));

    // Idempotency: the same terminal is a duplicate; the superseded terminal
    // is stale; neither moves the projection.
    let revision = projector.revision();
    assert_eq!(
        projector.apply(&second_terminal).expect("applies"),
        ApplyOutcome::Duplicate
    );
    assert_eq!(
        projector.apply(&first_terminal).expect("applies"),
        ApplyOutcome::Stale
    );
    assert_eq!(projector.revision(), revision);
    assert_eq!(projector.snapshot(), snapshot);
}

/// Fixture 4: a regrade generation's terminal wins across the generation
/// boundary even at the same dense sequence, and a stale-generation record
/// with a higher dense sequence is still stale.
#[test]
fn regrade_generation_boundary_latest_terminal_wins() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-4", &clock);
    let mut stream = Stream::new("run-fixture-4");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    for envelope in [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &key, false),
        stream.finished(0, 2, &key, scored(true), Some(1.0)),
        stream.closed(0, 3, true),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let closed = projector.snapshot();
    assert_eq!(closed.execution, ExecutionStatus::Finished);
    assert_eq!(closed.latest_generation_complete, Some(true));
    assert_eq!(closed.aggregates.pass_at_1, Some(1.0));

    // The regrade opens generation 1 and reruns verification only.
    for envelope in [
        stream.opened(1, 0),
        stream.started(1, 1, &key, true),
        stream.finished(1, 2, &key, scored(false), Some(0.0)),
        stream.closed(1, 3, true),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let snapshot = projector.snapshot();
    // (1, 2) supersedes (0, 2): the dense sequences tie and the generation
    // dominates, so the latest accepted terminal wins across generations.
    assert_eq!(
        snapshot.repetitions[0].state,
        RepetitionState::Finished {
            trial_index: 0,
            classification: scored(false),
            authority: Authority::CommittedLifecycle,
        }
    );
    assert_eq!(snapshot.aggregates.finished_repetitions, 1);
    assert_eq!(snapshot.aggregates.scored, 1);
    assert_eq!(snapshot.aggregates.pass_at_1, Some(0.0));
    assert_eq!(
        snapshot.journal,
        Some(JournalPosition {
            generation: 1,
            seq: 3
        })
    );
    assert_eq!(snapshot.execution, ExecutionStatus::Finished);

    // A stale-generation record is stale even when its dense sequence is
    // higher than the accepted terminal's.
    let stale = stream.finished(0, 9, &key, scored(true), Some(1.0));
    assert_eq!(
        projector.apply(&stale).expect("applies"),
        ApplyOutcome::Stale
    );
    assert_eq!(projector.snapshot(), snapshot);
}

/// Fixture 5: resume replays the committed journal, then live appends
/// continue without duplication; replaying the same history again is a
/// no-op.
#[test]
fn resume_replay_then_live_without_duplication() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-5", &clock);
    let mut stream = Stream::new("run-fixture-5");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-2", 0),
    ];
    let first = trial(&repetitions[0], 0);
    let second = trial(&repetitions[1], 0);

    // The replayed history.
    let replay = [
        stream.seed(&repetitions, 1),
        stream.opened(0, 0),
        stream.started(0, 1, &first, false),
        stream.finished(0, 2, &first, scored(true), Some(1.0)),
        stream.started(0, 3, &second, false),
    ];
    for envelope in &replay {
        assert_eq!(
            projector.apply(envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let resumed = projector.snapshot();
    assert_eq!(resumed.aggregates.requested_repetitions, 2);
    assert_eq!(resumed.aggregates.finished_repetitions, 1);
    assert_eq!(resumed.aggregates.active_trials, 1);
    let boundary_token = projector.subscription_token(None);

    // Live appends after the replay boundary.
    for envelope in [
        stream.live(
            trial_entity(&second),
            ObservationPayload::TrialStageChanged {
                stage: TrialStage::Verify,
            },
        ),
        stream.live(
            trial_entity(&second),
            settled(true, true, Some(usage(7, 3, 1))),
        ),
        stream.live(trial_entity(&second), settled(true, false, None)),
        stream.finished(0, 4, &second, scored(false), Some(0.0)),
    ] {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }

    let live = projector.snapshot();
    assert_eq!(live.aggregates.finished_repetitions, 2);
    assert_eq!(live.aggregates.scored, 2);
    assert_eq!(live.aggregates.pass_at_1, Some(0.5));
    assert_eq!(live.aggregates.token_usage.calls_known, 1);
    assert_eq!(live.aggregates.token_usage.calls_unknown, 1);
    assert_eq!(live.aggregates.token_usage.prompt_tokens, 7);
    assert_eq!(
        live.journal,
        Some(JournalPosition {
            generation: 0,
            seq: 4
        })
    );

    // Deltas above the replay boundary carry exactly the live appends.
    let deltas = projector
        .deltas_since(&boundary_token, None)
        .expect("the boundary is retained");
    assert_eq!(deltas.envelopes.len(), 4);
    assert_eq!(deltas.revision, projector.revision());

    // Replaying the same history again (a second resume) duplicates nothing.
    for envelope in &replay {
        assert_eq!(
            projector.apply(envelope).expect("applies"),
            ApplyOutcome::Duplicate
        );
    }
    assert_eq!(projector.snapshot(), live);
}

/// `RunSummaryObserved` is run-scoped. A summary arriving on any other
/// entity fails closed as an identity inconsistency, and an accepted summary
/// is window-only passthrough — it never creates or touches trial rows.
#[test]
fn run_summary_observed_is_run_scoped_and_never_touches_trial_rows() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-summary-entity", &clock);
    let mut stream = Stream::new("run-summary-entity");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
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
    let before = projector.snapshot();
    let revision = projector.revision();

    // A summary payload on a trial entity is an identity inconsistency
    // and fails closed; the refusal advances nothing and touches nothing.
    let wrong_entity = stream.live(trial_entity(&key), projector.summary_payload());
    assert!(
        matches!(
            projector.apply(&wrong_entity),
            Err(aiperf_eval::model::observe::error::ObserveError::IdentityMismatch { .. })
        ),
        "a summary on a non-run entity fails closed"
    );
    // A non-member trial entity fails the same closed gate, never
    // creating a stray trial row.
    let stranger = trial(&repetition("profile-a", "task-zzz", 0), 0);
    let stray = stream.live(trial_entity(&stranger), projector.summary_payload());
    assert!(matches!(
        projector.apply(&stray),
        Err(aiperf_eval::model::observe::error::ObserveError::IdentityMismatch { .. })
    ));
    assert_eq!(projector.revision(), revision, "refusals advance nothing");
    let after_refusals = projector.snapshot();
    assert_eq!(
        after_refusals.repetitions.len(),
        1,
        "no stray trial row from a refused summary"
    );
    assert_eq!(after_refusals.repetitions, before.repetitions);

    // A run-scoped summary applies as window-only passthrough and never
    // touches trial rows.
    let summary = stream.live(EntityId::Run, projector.summary_payload());
    assert_eq!(
        projector.apply(&summary).expect("applies"),
        ApplyOutcome::Applied
    );
    let after = projector.snapshot();
    assert_eq!(
        after.repetitions, before.repetitions,
        "a run summary never moves trial rows or their activity"
    );
}
