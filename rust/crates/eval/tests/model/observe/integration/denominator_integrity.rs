// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic projection streams: denominator integrity and incomplete
//! telemetry.
//!
//! Fixture streams: an aborted profile leaving its remaining repetitions
//! visibly not-admitted, the 100-requested / 5-infrastructure-lost run that is
//! never "complete", and unknown usage staying unknown beside explicit zeros.

use aiperf_core::model::agent::stop::InfrastructureCause;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::error::ObserveError;
use aiperf_eval::model::observe::identity::EntityId;
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::ApplyOutcome;
use aiperf_eval::model::observe::snapshot::{AdmissionStatus, ExecutionStatus, RepetitionState};
use aiperf_eval::model::report::classification::TrialClassification;
use aiperf_eval::model::wire::trial::stage::TrialStage;

use crate::model_observe::harness::{
    Stream, TestClock, new_projector, repetition, scored, settled, trial, trial_entity, usage,
};

/// Applies every envelope, asserting each is a fresh fact.
fn apply_all(
    projector: &mut aiperf_eval::model::observe::reducer::Projector,
    envelopes: impl IntoIterator<Item = aiperf_eval::model::observe::envelope::ObservationEnvelope>,
) {
    for envelope in envelopes {
        assert_eq!(
            projector.apply(&envelope).expect("applies"),
            ApplyOutcome::Applied
        );
    }
}

/// Fixture 6: a profile abort leaves its not-yet-started repetitions visibly
/// not-admitted — neither finished nor pending, never dropped from the
/// denominator — while admitted repetitions keep their own state.
#[test]
fn aborted_profile_leaves_remaining_trials_not_admitted() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-6", &clock);
    let mut stream = Stream::new("run-fixture-6");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-1", 1),
        repetition("profile-a", "task-1", 2),
        repetition("profile-b", "task-1", 0),
        repetition("profile-b", "task-1", 1),
    ];
    let a0 = trial(&repetitions[0], 0);
    let b0 = trial(&repetitions[3], 0);
    let b1 = trial(&repetitions[4], 0);

    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 2),
            stream.opened(0, 0),
            stream.started(0, 1, &a0, false),
            stream.live(
                trial_entity(&a0),
                ObservationPayload::TrialStageChanged {
                    stage: TrialStage::Agent,
                },
            ),
            stream.profile_aborted(0, 2, "profile-a", ProviderFailureClass::Auth),
            stream.started(0, 3, &b0, false),
            stream.finished(0, 4, &b0, scored(true), Some(1.0)),
            stream.started(0, 5, &b1, false),
            stream.live(
                trial_entity(&b1),
                ObservationPayload::TrialStageChanged {
                    stage: TrialStage::Provision,
                },
            ),
        ],
    );

    let snapshot = projector.snapshot();
    let row = |profile: &str, repetition_index: u32| {
        snapshot
            .repetitions
            .iter()
            .find(|row| row.repetition == repetition(profile, "task-1", repetition_index))
            .expect("member trial row")
            .clone()
    };
    // The trial admitted before the abort keeps running.
    assert_eq!(
        row("profile-a", 0).state,
        RepetitionState::Active {
            trial_index: 0,
            stage: Some(TrialStage::Agent),
        }
    );
    // The abort's remaining repetitions are visibly not-admitted.
    assert_eq!(
        row("profile-a", 1).state,
        RepetitionState::NotAdmitted {
            class: ProviderFailureClass::Auth,
        }
    );
    assert_eq!(
        row("profile-a", 2).state,
        RepetitionState::NotAdmitted {
            class: ProviderFailureClass::Auth,
        }
    );

    let aggregates = snapshot.aggregates;
    assert_eq!(aggregates.requested_repetitions, 5);
    assert_eq!(aggregates.finished_repetitions, 1);
    assert_eq!(aggregates.scored, 1);
    assert_eq!(aggregates.pending_repetitions, 0);
    assert_eq!(aggregates.not_admitted_repetitions, 2);
    assert_eq!(aggregates.active_trials, 2);
    assert_eq!(
        aggregates.scoring_coverage,
        aiperf_eval::model::observe::capability::Coverage {
            known: 1,
            unknown: 4,
        }
    );
    assert_eq!(aggregates.pass_at_1, Some(1.0));
    // A profile abort does not close run-wide admission.
    assert_eq!(snapshot.admission, AdmissionStatus::Open);
    assert_eq!(snapshot.admission_concurrency, Some(2));
}

/// Fixture 7: 100 requested repetitions with five hard tasks lost to
/// infrastructure after one full retry each: the run closes incomplete, the
/// missing coverage stays visible, and the score never claims 100-task
/// coverage. Also exercises trial pagination across the 100 rows.
#[test]
fn hundred_requested_five_infra_lost_never_complete() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-7", &clock);
    let mut stream = Stream::new("run-fixture-7");

    let repetitions: Vec<_> = (0..100)
        .map(|task| repetition("profile-a", &format!("task-{task:03}"), 0))
        .collect();
    let mut seq = 0_u64;
    let seed = stream.seed(&repetitions, 8);
    let opened = stream.opened(0, seq);
    seq += 1;
    apply_all(&mut projector, [seed, opened]);

    // 95 scored repetitions, alternating pass/fail: 48 passed, 47 failed.
    for (index, member) in repetitions.iter().take(95).enumerate() {
        let key = trial(member, 0);
        let passed = index % 2 == 0;
        let envelopes = [
            stream.started(0, seq, &key, false),
            stream.finished(
                0,
                seq + 1,
                &key,
                scored(passed),
                Some(if passed { 1.0 } else { 0.0 }),
            ),
        ];
        seq += 2;
        apply_all(&mut projector, envelopes);
    }
    // 5 repetitions lost to infrastructure after one full retry each.
    for member in repetitions.iter().skip(95) {
        let first = trial(member, 0);
        let second = trial(member, 1);
        let envelopes = [
            stream.started(0, seq, &first, false),
            stream.finished(
                0,
                seq + 1,
                &first,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 1,
                },
                None,
            ),
            stream.committed(
                0,
                seq + 2,
                trial_entity(&first),
                ObservationPayload::TrialRetry {
                    cause:
                        aiperf_eval::model::observe::payload::RetryCauseObservation::Infrastructure {
                            cause: InfrastructureCause::ContainerLost,
                        },
                    verify_only: false,
                },
            ),
            stream.started(0, seq + 3, &second, false),
            stream.finished(
                0,
                seq + 4,
                &second,
                TrialClassification::InfrastructureFailed {
                    cause: InfrastructureCause::ContainerLost,
                    trials: 2,
                },
                None,
            ),
        ];
        seq += 5;
        apply_all(&mut projector, envelopes);
    }
    let closed = stream.closed(0, seq, false);
    apply_all(&mut projector, [closed]);

    let snapshot = projector.snapshot();
    let aggregates = snapshot.aggregates;
    assert_eq!(aggregates.requested_repetitions, 100);
    assert_eq!(aggregates.finished_repetitions, 100);
    assert_eq!(aggregates.scored, 95);
    assert_eq!(aggregates.infrastructure_failed, 5);
    assert_eq!(aggregates.retry_trials, 5);
    assert_eq!(aggregates.pending_repetitions, 0);
    assert_eq!(aggregates.active_trials, 0);
    assert_eq!(aggregates.not_admitted_repetitions, 0);
    // Missing coverage stays visible: the score population is 95, never 100.
    assert_eq!(
        aggregates.scoring_coverage,
        aiperf_eval::model::observe::capability::Coverage {
            known: 95,
            unknown: 5,
        }
    );
    assert_eq!(aggregates.tasks_with_scored_coverage, 95);
    // 48 passed and 47 failed tasks, one scored repetition each: the
    // task-level mean is exact.
    assert_eq!(aggregates.pass_at_1, Some(48.0 / 95.0));
    // The generation closed without every trial reaching a
    // non-infrastructure terminal: finished, never "complete".
    assert_eq!(snapshot.execution, ExecutionStatus::Finished);
    assert_eq!(snapshot.latest_generation_complete, Some(false));

    // Pagination walks all 100 rows in the stable ordering without overlap.
    let first_page = projector.snapshot_with(40, None);
    assert_eq!(first_page.repetitions.len(), 40);
    let second = first_page.next_cursor.clone().expect("more rows remain");
    let second_page = projector
        .repetitions_page(&second, None, 40)
        .expect("the page token is bound");
    assert_eq!(second_page.repetitions.len(), 40);
    let third = second_page.next_cursor.clone().expect("more rows remain");
    let third_page = projector
        .repetitions_page(&third, None, 40)
        .expect("the page token is bound");
    assert_eq!(third_page.repetitions.len(), 20);
    assert!(third_page.next_cursor.is_none());

    let walked: Vec<_> = first_page
        .repetitions
        .iter()
        .chain(second_page.repetitions.iter())
        .chain(third_page.repetitions.iter())
        .map(|row| row.repetition.clone())
        .collect();
    assert_eq!(
        walked, repetitions,
        "pages tile the stable membership ordering"
    );
}

/// Fixture 9: incomplete telemetry — issued calls without provider usage
/// count as unknown (including a completed call over a connection-only
/// capture), explicit zero usage counts as known zero, pre-issue refusals
/// settle without entering the usage populations, and zero-with-coverage
/// stays distinguishable from no-coverage.
#[test]
fn incomplete_telemetry_unknown_stays_unknown() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-fixture-9", &clock);
    let mut stream = Stream::new("run-fixture-9");

    let repetitions = [
        repetition("profile-a", "task-1", 0),
        repetition("profile-a", "task-1", 1),
    ];
    let rep0 = trial(&repetitions[0], 0);
    let rep1 = trial(&repetitions[1], 0);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &rep0, false),
            // Issued, completed, provider-reported usage.
            stream.live(
                trial_entity(&rep0),
                settled(true, true, Some(usage(100, 40, 10))),
            ),
            // Issued failure: reached the endpoint, no usage reported.
            stream.live(trial_entity(&rep0), settled(true, false, None)),
            // Connection-only capture: completed, but usage stayed unknown.
            stream.live(trial_entity(&rep0), settled(true, true, None)),
            // Pre-issue refusal: settled, never reached the endpoint.
            stream.live(trial_entity(&rep0), settled(false, false, None)),
            // Explicit provider-reported zeros: known, not absent.
            stream.live(
                trial_entity(&rep0),
                settled(true, true, Some(usage(0, 0, 0))),
            ),
            stream.finished(0, 2, &rep0, scored(true), Some(1.0)),
            stream.started(0, 3, &rep1, false),
            stream.finished(0, 4, &rep1, scored(false), Some(0.0)),
        ],
    );

    let snapshot = projector.snapshot();
    let usage_totals = snapshot.aggregates.token_usage;
    // Unknown is never zero-filled: 100/40/10 known tokens over two known
    // calls (one of them an explicit zero), two unknown issued calls.
    assert_eq!(usage_totals.prompt_tokens, 100);
    assert_eq!(usage_totals.cached_prompt_tokens, 40);
    assert_eq!(usage_totals.completion_tokens, 10);
    assert_eq!(usage_totals.calls_known, 2);
    assert_eq!(usage_totals.calls_unknown, 2);

    let rep0_row = &snapshot.repetitions[0];
    assert_eq!(
        rep0_row.settled_calls, 5,
        "every settled observation counts"
    );
    assert_eq!(snapshot.repetitions[1].settled_calls, 0);
    assert_eq!(
        rep0_row.state,
        RepetitionState::Finished {
            trial_index: 0,
            classification: scored(true),
            authority: Authority::CommittedLifecycle,
        }
    );

    // One task, 1 passed / 2 scored: partial coverage with a value, distinct
    // from no coverage.
    assert_eq!(snapshot.aggregates.pass_at_1, Some(0.5));
    assert_eq!(snapshot.aggregates.tasks_with_scored_coverage, 1);
    assert_eq!(
        snapshot.aggregates.scoring_coverage,
        aiperf_eval::model::observe::capability::Coverage {
            known: 2,
            unknown: 0,
        }
    );

    // No coverage at all: an empty membership yields absent pass@1 and a
    // 0/0 coverage, distinguishable from a scored zero.
    let empty_clock = TestClock::new(1_700_000_100_000_000_000);
    let mut empty_projector = new_projector("run-fixture-9-empty", &empty_clock);
    let mut empty_stream = Stream::new("run-fixture-9-empty");
    let seed = empty_stream.seed(&[], 1);
    assert_eq!(
        empty_projector.apply(&seed).expect("applies"),
        ApplyOutcome::Applied
    );
    let empty = empty_projector.snapshot().aggregates;
    assert_eq!(empty.requested_repetitions, 0);
    assert_eq!(empty.pass_at_1, None);
    assert_eq!(empty.tasks_with_scored_coverage, 0);
    assert_eq!(
        empty.scoring_coverage,
        aiperf_eval::model::observe::capability::Coverage {
            known: 0,
            unknown: 0,
        }
    );
}

/// Span facts are trial-scoped observations: before the membership
/// seed the projection cannot validate a span's trial and fails closed,
/// exactly as the trial-scoped facts do. Emission order is seed-first —
/// the suite replays the seed before any trial runs — so a pre-seed span
/// arrives only through a lost seed: a queue drop of the committed seed
/// lets an already-queued span apply ahead of the repaired seed (the repair
/// block stamps after the queued batch). The drop itself arms the
/// committed-loss repair whose replay restores the seed and closes the
/// window; the refused provisional span follows the typed-gap rule
/// (typed gaps — spans are not in the journal and are never reconstructed),
/// never a membership bypass.
#[test]
fn span_facts_before_the_membership_seed_fail_closed() {
    let clock = TestClock::new(1_700_000_600_000_000_000);
    let mut projector = new_projector("run-span-pre-seed", &clock);
    let mut stream = Stream::new("run-span-pre-seed");
    let repetitions = [repetition("profile-a", "task-1", 0)];
    let member = trial(&repetitions[0], 0);
    let session_entity = EntityId::Session {
        trial: member.clone(),
        session: "[]".to_owned(),
    };

    // Before the seed the span is refused, and the refusal records no
    // revision guard: the same fact applies once membership is seeded.
    let pre_seed = stream.live(
        session_entity.clone(),
        ObservationPayload::SessionStarted {
            parent: None,
            session_uuid: Some("session-uuid-1".to_owned()),
        },
    );
    assert!(matches!(
        projector.apply(&pre_seed),
        Err(ObserveError::IdentityMismatch { .. })
    ));
    apply_all(&mut projector, [stream.seed(&repetitions, 1)]);
    let post_seed = stream.live(
        session_entity,
        ObservationPayload::SessionStarted {
            parent: None,
            session_uuid: Some("session-uuid-1".to_owned()),
        },
    );
    assert_eq!(
        projector.apply(&post_seed).expect("applies"),
        ApplyOutcome::Applied
    );

    // A span for a trial outside the seeded membership stays refused.
    let outsider = stream.live(
        EntityId::ToolInvocation {
            trial: trial(&repetition("profile-z", "task-9", 0), 0),
            session: "[]".to_owned(),
            invocation: "t1".to_owned(),
        },
        ObservationPayload::ToolInvocationStarted {
            tool: "bash".to_owned(),
        },
    );
    assert!(matches!(
        projector.apply(&outsider),
        Err(ObserveError::IdentityMismatch { .. })
    ));
}
