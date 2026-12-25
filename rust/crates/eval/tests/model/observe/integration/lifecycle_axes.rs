// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lifecycle-axis contracts:
//!
//! - an interrupted trial superseded by a later admission under the same
//!   repetition leaves the live population, labelled as superseded (the scheduler
//!   resume path admits the next trial index without any retry or terminal
//!   receipt for the interrupted execution);
//! - a re-opened trial retains its latest accepted terminal in the durable
//!   summary counts until a later terminal supersedes it — execution
//!   activity is a separate axis, never a deletion of the retained result;
//! - a generation (re)open resets the admission axis instead of leaving it
//!   closed while execution runs again;
//! - a sealed-but-still-verifying trial's live row carries the agent-stage
//!   seal's receipt time, so a client that reconnects during verification
//!   bounds the trial's native spans by it instead of inventing a
//!   settlement.

use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::reducer::ApplyOutcome;
use aiperf_eval::model::observe::snapshot::{AdmissionStatus, ExecutionStatus, RepetitionState};

use crate::model_observe::harness::{
    Stream, TestClock, new_projector, repetition, scored, trial, trial_entity,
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

/// The supported resume path (`eval-scheduler`'s scheduler admits the next
/// trial index when the prior execution has no terminal and no retry
/// receipt): the interrupted execution is superseded — labelled on the
/// trial and out of the live population — not left in-flight beside its
/// successor.
#[test]
fn a_later_admission_supersedes_the_trials_interrupted_execution() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-supersession", &clock);
    let mut stream = Stream::new("run-supersession");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let interrupted = trial(&repetitions[0], 0);
    let resumed = trial(&repetitions[0], 1);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &interrupted, false),
            // No terminal, no retry receipt: the process died mid-execution.
        ],
    );
    let before = projector.snapshot();
    assert_eq!(before.aggregates.active_trials, 1);
    assert_eq!(before.live_trials.len(), 1);
    assert_eq!(before.live_trials[0].trial, interrupted);

    apply_all(&mut projector, [stream.started(0, 2, &resumed, false)]);

    let snapshot = projector.snapshot();
    // Only the superseding execution is live; the interrupted one is
    // labelled superseded inside the projection, never silently dropped and
    // never counted as still running.
    assert_eq!(snapshot.aggregates.active_trials, 1);
    assert_eq!(snapshot.live_trials.len(), 1);
    assert_eq!(snapshot.live_trials[0].trial, resumed);
    assert_eq!(
        snapshot.repetitions[0].state,
        RepetitionState::Active {
            trial_index: 1,
            stage: None,
        }
    );

    // A late terminal for the interrupted execution still lands in journal
    // order: it ends that execution definitively and enters the durable
    // counts while the successor keeps running.
    apply_all(
        &mut projector,
        [stream.finished(0, 3, &interrupted, scored(false), Some(0.0))],
    );
    let snapshot = projector.snapshot();
    assert_eq!(snapshot.aggregates.finished_repetitions, 1);
    assert_eq!(snapshot.aggregates.active_trials, 1);
    assert_eq!(snapshot.live_trials.len(), 1);
    assert_eq!(snapshot.live_trials[0].trial, resumed);
}

/// An out-of-order replayed start of the interrupted trial must not
/// supersede the genuinely later execution: supersession follows journal
/// order, not arrival order.
#[test]
fn supersession_follows_journal_order_under_out_of_order_starts() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-supersession-order", &clock);
    let mut stream = Stream::new("run-supersession-order");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let interrupted = trial(&repetitions[0], 0);
    let resumed = trial(&repetitions[0], 1);
    // Deliver the later admission first, then the earlier start.
    let later = stream.started(0, 2, &resumed, false);
    let earlier = stream.started(0, 1, &interrupted, false);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            later,
            earlier,
        ],
    );

    let snapshot = projector.snapshot();
    // The earlier-journaled start was interrupted by the later admission;
    // arrival order must not invert that.
    assert_eq!(snapshot.aggregates.active_trials, 1);
    assert_eq!(snapshot.live_trials.len(), 1);
    assert_eq!(snapshot.live_trials[0].trial, resumed);
    assert_eq!(
        snapshot.repetitions[0].state,
        RepetitionState::Active {
            trial_index: 1,
            stage: None,
        }
    );
}

/// A new trial admitted after a terminal re-opens execution, but the
/// accepted terminal is the retained result until a LATER terminal
/// supersedes it (matching `eval-scheduler`'s `final_outcomes` fold): the
/// durable summary counts never drop the accepted terminal mid-rerun.
#[test]
fn a_reopened_trial_retains_its_accepted_terminal_in_the_durable_counts() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-retention", &clock);
    let mut stream = Stream::new("run-retention");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let first = trial(&repetitions[0], 0);
    let second = trial(&repetitions[0], 1);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &first, false),
            stream.finished(0, 2, &first, scored(true), Some(1.0)),
        ],
    );
    let classified = projector.snapshot();
    assert_eq!(classified.aggregates.finished_repetitions, 1);
    assert_eq!(classified.aggregates.scored, 1);
    assert_eq!(classified.aggregates.pass_at_1, Some(1.0));

    apply_all(&mut projector, [stream.started(0, 3, &second, false)]);

    let reopened = projector.snapshot();
    // Execution activity is its own axis: the trial row shows the new
    // execution and the live population counts it…
    assert_eq!(
        reopened.repetitions[0].state,
        RepetitionState::Active {
            trial_index: 1,
            stage: None,
        }
    );
    assert_eq!(reopened.aggregates.active_trials, 1);
    // …while the retained terminal keeps the durable counts and estimate:
    // nothing vanishes mid-rerun.
    assert_eq!(reopened.aggregates.finished_repetitions, 1);
    assert_eq!(reopened.aggregates.scored, 1);
    assert_eq!(reopened.aggregates.pass_at_1, Some(1.0));

    // The rerun's terminal supersedes the retained one in journal order.
    apply_all(
        &mut projector,
        [stream.finished(0, 4, &second, scored(false), Some(0.0))],
    );
    let rerun = projector.snapshot();
    assert_eq!(rerun.aggregates.finished_repetitions, 1);
    assert_eq!(rerun.aggregates.scored, 1);
    assert_eq!(rerun.aggregates.pass_at_1, Some(0.0));
    assert_eq!(rerun.aggregates.active_trials, 0);
    assert_eq!(
        rerun.repetitions[0].state,
        RepetitionState::Finished {
            trial_index: 1,
            classification: scored(false),
            authority: aiperf_eval::model::observe::authority::Authority::CommittedLifecycle,
        }
    );
}

/// A generation (re)open resets the admission axis: after a close, a new
/// generation's open means admission is open while execution runs again —
/// never "closed forever beside a running execution".
#[test]
fn a_generation_reopen_resets_the_admission_axis() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-reopen", &clock);
    let mut stream = Stream::new("run-reopen");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.closed(0, 1, true),
        ],
    );
    let closed = projector.snapshot();
    assert_eq!(closed.admission, AdmissionStatus::Closed);
    assert_eq!(closed.execution, ExecutionStatus::Finished);
    assert_eq!(closed.latest_generation_complete, Some(true));

    // A regrade opens generation 1.
    apply_all(&mut projector, [stream.opened(1, 0)]);
    let reopened = projector.snapshot();
    assert_eq!(reopened.admission, AdmissionStatus::Open);
    assert_eq!(reopened.execution, ExecutionStatus::Running);
    assert_eq!(reopened.latest_generation_complete, None);

    // A stale replay of the earlier close never re-closes admission.
    let stale_close = stream.closed(0, 1, true);
    assert_eq!(
        projector.apply(&stale_close).expect("applies"),
        ApplyOutcome::Stale
    );
    assert_eq!(projector.snapshot(), reopened);

    // The new generation closes admission again with its own close record.
    apply_all(&mut projector, [stream.closed(1, 1, false)]);
    let reclosed = projector.snapshot();
    assert_eq!(reclosed.admission, AdmissionStatus::Closed);
    assert_eq!(reclosed.execution, ExecutionStatus::Finished);
    assert_eq!(reclosed.latest_generation_complete, Some(false));
}

/// A pause fact after the close never reopens admission, but a reopen after
/// the close resets it — and a fresh pause after the reopen re-pauses under
/// its own revision guard.
#[test]
fn admission_pause_never_reopens_a_closed_generation_but_a_reopen_resets_it() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-reopen-pause", &clock);
    let mut stream = Stream::new("run-reopen-pause");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.closed(0, 1, true),
            // A pause fact after the close is retained but never reopens.
            stream.live(
                aiperf_eval::model::observe::identity::EntityId::Run,
                ObservationPayload::AdmissionPaused {
                    is_paused: true,
                    reason: None,
                    generation: 0,
                },
            ),
        ],
    );
    assert_eq!(projector.snapshot().admission, AdmissionStatus::Closed);

    apply_all(&mut projector, [stream.opened(1, 0)]);
    assert_eq!(projector.snapshot().admission, AdmissionStatus::Open);

    apply_all(
        &mut projector,
        [stream.live(
            aiperf_eval::model::observe::identity::EntityId::Run,
            ObservationPayload::AdmissionPaused {
                is_paused: true,
                reason: None,
                // Learned while generation 1 executes (after its reopen).
                generation: 1,
            },
        )],
    );
    assert_eq!(projector.snapshot().admission, AdmissionStatus::Paused);
}

/// A trial's own verify-only restart clears a prior supersession label:
/// the new execution of the same key is the trial's live execution.
#[test]
fn a_same_key_restart_clears_supersession() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-supersession-restart", &clock);
    let mut stream = Stream::new("run-supersession-restart");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key0 = trial(&repetitions[0], 0);
    let key1 = trial(&repetitions[0], 1);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &key0, false),
            // A later admission of a sibling trial supersedes trial 0…
            stream.started(0, 2, &key1, false),
        ],
    );
    assert_eq!(projector.snapshot().live_trials.len(), 1);

    // …and a verify-only restart of trial 0 itself is a new execution:
    // trial 1 is superseded in turn and trial 0 is live again.
    apply_all(&mut projector, [stream.started(0, 3, &key0, true)]);
    let snapshot = projector.snapshot();
    assert_eq!(snapshot.aggregates.active_trials, 1);
    assert_eq!(snapshot.live_trials.len(), 1);
    assert_eq!(snapshot.live_trials[0].trial, key0);
    assert_eq!(
        snapshot.repetitions[0].state,
        RepetitionState::Active {
            trial_index: 0,
            stage: None,
        }
    );
}

/// Stage observations for the superseded trial still land on its own
/// revision dimension without resurrecting it into the live population.
#[test]
fn provisional_facts_for_a_superseded_attempt_do_not_resurrect_it() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-supersession-stage", &clock);
    let mut stream = Stream::new("run-supersession-stage");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let interrupted = trial(&repetitions[0], 0);
    let resumed = trial(&repetitions[0], 1);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &interrupted, false),
            stream.started(0, 2, &resumed, false),
            stream.live(
                trial_entity(&interrupted),
                ObservationPayload::TrialStageChanged {
                    stage: aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
                },
            ),
        ],
    );
    let snapshot = projector.snapshot();
    assert_eq!(snapshot.aggregates.active_trials, 1);
    assert_eq!(snapshot.live_trials.len(), 1);
    assert_eq!(snapshot.live_trials[0].trial, resumed);
}

/// A sealed-but-still-verifying trial stays live, and its live row
/// carries the agent-stage seal's receipt time as a first-class fact: a
/// client that reconnects during verification and missed the seal envelope
/// (and the session stops and settlements before it) bounds the trial's
/// native spans by the seal without inventing a settlement or a duration.
/// The unstamped sentinel never surfaces as a timestamp, and a terminal
/// moves the trial out of the live population as before.
#[test]
fn a_sealed_attempts_live_row_carries_the_seal_receipt_time() {
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-seal-live-row", &clock);
    let mut stream = Stream::new("run-seal-live-row");

    let repetitions = [repetition("profile-a", "task-1", 0)];
    let key = trial(&repetitions[0], 0);
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &key, false),
            stream.live(
                trial_entity(&key),
                ObservationPayload::TrialStageChanged {
                    stage: aiperf_eval::model::wire::trial::stage::TrialStage::Verify,
                },
            ),
        ],
    );

    // Unsealed: the live row carries no seal fact and omits it on the wire.
    let unsealed = projector.snapshot();
    assert_eq!(unsealed.live_trials.len(), 1);
    assert_eq!(unsealed.live_trials[0].agent_stage_sealed_at_ns, None);
    let wire = serde_json::to_value(&unsealed.live_trials[0]).expect("serializes");
    assert!(
        wire.get("agent_stage_sealed_at_ns").is_none(),
        "an unsealed live row omits the seal field"
    );

    // The seal lands while verification is still pending: the trial is
    // still live (no terminal), and the row carries the seal's receipt time.
    let sealed = stream.sealed(0, 2, &key, "abc123");
    let sealed_at = sealed.observed_at_ns;
    apply_all(&mut projector, [sealed]);
    let snapshot = projector.snapshot();
    assert_eq!(snapshot.live_trials.len(), 1);
    let row = &snapshot.live_trials[0];
    assert_eq!(
        row.stage,
        Some(aiperf_eval::model::wire::trial::stage::TrialStage::Verify)
    );
    assert_eq!(row.agent_stage_sealed_at_ns, Some(sealed_at));
    let wire = serde_json::to_value(row).expect("serializes");
    assert_eq!(
        wire.get("agent_stage_sealed_at_ns"),
        Some(&serde_json::Value::from(sealed_at)),
        "the seal receipt time is a first-class snapshot fact"
    );

    // The trial page's active row names the same trial and carries the
    // same seal fact (the live-row cap keeps some live repetitions reachable
    // only through the trial pages).
    let trial_row = &snapshot.repetitions[0];
    assert!(matches!(trial_row.state, RepetitionState::Active { .. }));
    assert_eq!(trial_row.agent_stage_sealed_at_ns, Some(sealed_at));

    // The terminal moves the trial out of the live population as before;
    // the finished trial row keeps the seal fact of the trial it names.
    apply_all(
        &mut projector,
        [stream.finished(0, 3, &key, scored(true), Some(1.0))],
    );
    let finished = projector.snapshot();
    assert!(finished.live_trials.is_empty());
    assert!(matches!(
        finished.repetitions[0].state,
        RepetitionState::Finished { .. }
    ));
    assert_eq!(
        finished.repetitions[0].agent_stage_sealed_at_ns,
        Some(sealed_at)
    );

    // An unstamped seal (the in-process sentinel) never surfaces as a
    // timestamp, exactly like an unstamped start.
    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = new_projector("run-seal-unstamped", &clock);
    let mut stream = Stream::new("run-seal-unstamped");
    apply_all(
        &mut projector,
        [
            stream.seed(&repetitions, 1),
            stream.opened(0, 0),
            stream.started(0, 1, &key, false),
        ],
    );
    let mut unstamped = stream.sealed(0, 2, &key, "abc123");
    unstamped.observed_at_ns = 0;
    apply_all(&mut projector, [unstamped]);
    let unstamped_snapshot = projector.snapshot();
    assert_eq!(
        unstamped_snapshot.live_trials[0].agent_stage_sealed_at_ns,
        None
    );
    assert_eq!(
        unstamped_snapshot.repetitions[0].agent_stage_sealed_at_ns,
        None
    );
}
