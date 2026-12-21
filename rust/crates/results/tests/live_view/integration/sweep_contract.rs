// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep contract: the projection must stay honest about what the controller
//! actually observed.

use std::collections::BTreeMap;

use aiperf_results::live_view::envelope::{LiveFrame, SnapshotPart, SnapshotPayload};
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::sweep::{
    BestTrial, BoundarySummary, CellStat, HostObservedBest, PlannerVerdict, SlaFilter, SweepMeta,
    SweepObservation, SweepPhase, SweepReducer, SweepRunOutcome, SweepRunState, SweepSpec,
    SweepView,
};
use aiperf_results::live_view::value::{DecimalI64, DecimalU64};

fn identity() -> LiveIdentity {
    LiveIdentity {
        subject: SubjectKind::Sweep,
        id: "sweep-1".to_owned(),
        incarnation: DecimalU64(1),
    }
}

fn headline(tag: &str, value: f64) -> BTreeMap<String, f64> {
    BTreeMap::from([(tag.to_owned(), value)])
}

fn plan(reducer: &mut SweepReducer) {
    reducer.apply(&SweepObservation::Plan {
        params: vec!["concurrency".to_owned()],
        order: Some("independent".to_owned()),
        trials_per_cell: Some(2),
    });
    reducer.apply(&SweepObservation::Cell {
        index: 0,
        label: "concurrency=8".to_owned(),
        values: BTreeMap::from([("concurrency".to_owned(), "8".to_owned())]),
        trials_planned: 2,
    });
}

#[test]
fn a_cancellation_request_is_not_a_cancellation() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialExecuting {
        id: "t0".to_owned(),
        started_at_ns: Some(1_100),
    });
    reducer.apply(&SweepObservation::TrialCancelRequested {
        id: "t0".to_owned(),
    });

    let trial = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(trial.state, SweepRunState::CancelRequested);
    assert_eq!(trial.outcome, None, "no terminal is confirmed yet");
    assert!(!reducer.view().all_trials_terminal());

    // Only the controller's confirmed terminal ends it.
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Cancelled,
        ended_at_ns: Some(1_900),
    });
    let trial = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(trial.state, SweepRunState::Terminal);
    assert_eq!(trial.outcome, Some(SweepRunOutcome::Cancelled));
}

#[test]
fn a_terminal_for_an_unseen_trial_is_recorded_not_dropped() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    // The child was never seen admitted, but its terminal names the cell it
    // belongs to, so the outcome is a fact the view can hold.
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t9".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });

    let trial = reducer.view().trials.get("t9").expect("trial row exists");
    assert_eq!(trial.state, SweepRunState::Terminal);
    // No admission was invented for it.
    assert_eq!(trial.started_at_ns, None);
    assert_eq!(trial.ended_at_ns, None);
    assert!(trial.summary_pending, "terminal without a summary yet");
}

#[test]
fn a_late_executing_report_cannot_reopen_a_terminal() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: Some(2_000),
    });
    reducer.apply(&SweepObservation::TrialExecuting {
        id: "t0".to_owned(),
        started_at_ns: Some(500),
    });

    let trial = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(trial.state, SweepRunState::Terminal);
    assert_eq!(trial.outcome, Some(SweepRunOutcome::Succeeded));
}

#[test]
fn authoritative_and_provisional_statistics_are_never_pooled() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    // One confirmed-successful trial with a summary.
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: Some(1_000),
    });
    reducer.apply(&SweepObservation::TrialHeadline {
        id: "t0".to_owned(),
        values: headline("output_token_throughput", 100.0),
    });
    // One still in flight, with a much higher figure. A trial is admitted
    // before it executes: the projection attributes a trial to its cell from
    // the admission, never by guessing.
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t1".to_owned(),
        cell_index: 0,
        trial: 1,
    });
    reducer.apply(&SweepObservation::TrialExecuting {
        id: "t1".to_owned(),
        started_at_ns: Some(1_100),
    });
    reducer.apply(&SweepObservation::TrialHeadline {
        id: "t1".to_owned(),
        values: headline("output_token_throughput", 900.0),
    });

    let cell = reducer.view().cells.get("0").expect("cell row");
    assert_eq!(cell.trials_completed, 1);
    assert_eq!(
        cell.authoritative
            .get("output_token_throughput")
            .expect("authoritative")
            .value,
        100.0,
        "the in-flight trial must not move the measured result"
    );
    assert_eq!(
        cell.provisional
            .get("output_token_throughput")
            .expect("provisional")
            .value,
        900.0
    );
    assert_eq!(cell.authoritative.len(), 1);
}

#[test]
fn a_sweep_with_no_observed_trials_is_not_complete() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::Finished);
    assert!(reducer.view().finished);
    assert!(
        !reducer.view().all_trials_terminal(),
        "absence of observation is not evidence of completion"
    );
}

#[test]
fn failed_and_cancelled_trials_are_counted_apart_and_never_as_completions() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    // Both trials are admitted first, so each row already carries the cell its
    // terminal will name.
    for id in ["t0", "t1"] {
        reducer.apply(&SweepObservation::TrialAdmitted {
            id: id.to_owned(),
            cell_index: 0,
            trial: 0,
        });
    }
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Failed,
        ended_at_ns: None,
    });
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t1".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Cancelled,
        ended_at_ns: None,
    });

    let cell = reducer.view().cells.get("0").expect("cell row");
    assert_eq!(cell.trials_completed, 0);
    // A cancellation the operator requested is not a failure of the sweep, so
    // the two are counted apart rather than pooled into one non-success count.
    assert_eq!(cell.trials_failed, 1, "the failed trial is a failure");
    assert_eq!(
        cell.trials_cancelled, 1,
        "the cancelled trial is a cancellation, not a failure"
    );
    // Neither contributes a measured value.
    assert!(cell.authoritative.is_empty());
}

#[test]
fn the_projection_revision_advances_once_per_observation() {
    let mut reducer = SweepReducer::new(identity());
    assert_eq!(reducer.revision(), 0);
    plan(&mut reducer);
    assert_eq!(reducer.revision(), 2);
    reducer.apply(&SweepObservation::Finished);
    assert_eq!(reducer.revision(), 3);
}

#[test]
fn the_sweep_identity_is_the_projections_own() {
    let mut reducer = SweepReducer::new(identity());
    // A producer that names a different sweep is describing a different
    // projection; the view keeps its own identity rather than adopting one.
    reducer.apply(&SweepObservation::Meta {
        meta: Box::new(SweepMeta {
            sweep_id: "some-other-sweep".to_owned(),
            model: Some("m".to_owned()),
            phase: SweepPhase::Running,
            started_at_ns: Some(DecimalI64(10)),
            finished_at_ns: None,
            source: None,
            total_variations: Some(4),
            runs_planned: Some(8),
        }),
    });
    let meta = &reducer.view().meta;
    assert_eq!(meta.sweep_id, "sweep-1", "the projection's own identity");
    assert_eq!(meta.model.as_deref(), Some("m"));
    assert_eq!(meta.phase, SweepPhase::Running);
    assert_eq!(meta.total_variations, Some(4));
    assert_eq!(meta.runs_planned, Some(8));
    assert_eq!(
        meta.source, None,
        "a local sweep has one source and invents no provenance"
    );
}

#[test]
fn a_planner_verdict_is_absent_until_one_is_published() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    assert!(
        reducer.view().verdict.is_none(),
        "no verdict may be synthesized from trial rows"
    );

    reducer.apply(&SweepObservation::Verdict {
        verdict: Box::new(PlannerVerdict {
            best_trials: vec![BestTrial {
                iteration: 3,
                values: BTreeMap::from([("concurrency".to_owned(), "8".to_owned())]),
                objectives: BTreeMap::from([("output_token_throughput.avg".to_owned(), 900.0)]),
                feasible: Some(true),
                feasible_count: Some(2),
            }],
            best_trials_truncated: false,
            sla_filter_count: Some(1),
            stop_kind: Some("converged".to_owned()),
            convergence_reason: Some("plateau".to_owned()),
            iteration_count: Some(7),
            boundary: None,
        }),
    });
    let verdict = reducer
        .view()
        .verdict
        .as_ref()
        .expect("a published verdict");
    assert_eq!(verdict.best_trials.len(), 1);
    assert_eq!(verdict.best_trials[0].iteration, 3);
    assert_eq!(verdict.iteration_count, Some(7));
    assert!(verdict.boundary.is_none(), "absent stays absent");
}

#[test]
fn cell_statistics_carry_their_own_dispersion_and_count() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    for (id, value) in [("t0", 10.0), ("t1", 20.0)] {
        reducer.apply(&SweepObservation::TrialAdmitted {
            id: id.to_owned(),
            cell_index: 0,
            trial: 0,
        });
        reducer.apply(&SweepObservation::TrialTerminal {
            id: id.to_owned(),
            cell_index: 0,
            trial: 0,
            outcome: SweepRunOutcome::Succeeded,
            ended_at_ns: None,
        });
        reducer.apply(&SweepObservation::TrialHeadline {
            id: id.to_owned(),
            values: headline("request_throughput.avg", value),
        });
    }

    let stat = reducer
        .view()
        .cells
        .get("0")
        .and_then(|cell| cell.authoritative.get("request_throughput.avg"))
        .expect("a statistic");
    assert_eq!(stat.value, 15.0);
    assert_eq!(stat.n, Some(2), "the count that produced the mean");
    // The sample deviation is carried, not left for a renderer to derive.
    let std = stat.std.expect("a sample deviation");
    assert!((std - 50.0_f64.sqrt()).abs() < 1e-9, "sample std was {std}");
}

#[test]
fn trial_progress_and_vitals_are_carried_and_absent_stays_absent() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });

    let trial = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(
        trial.progress_percent, None,
        "a trial whose progress was never observed has no progress, never zero"
    );
    assert_eq!(trial.workers_ready, None);

    reducer.apply(&SweepObservation::TrialProgress {
        id: "t0".to_owned(),
        progress_percent: 42.0,
    });
    reducer.apply(&SweepObservation::TrialVitals {
        id: "t0".to_owned(),
        workers_ready: Some(3),
        workers_total: Some(4),
        model: Some("m".to_owned()),
    });

    let trial = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(trial.progress_percent, Some(42.0));
    assert_eq!(trial.workers_ready, Some(3));
    assert_eq!(trial.workers_total, Some(4));
    assert_eq!(trial.model.as_deref(), Some("m"));
}

#[test]
fn profiling_and_processing_are_in_flight_not_measured() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialExecuting {
        id: "t0".to_owned(),
        started_at_ns: None,
    });
    reducer.apply(&SweepObservation::TrialHeadline {
        id: "t0".to_owned(),
        values: headline("request_throughput.avg", 5.0),
    });

    assert_eq!(
        reducer.view().trials.get("t0").expect("trial row").state,
        SweepRunState::Executing
    );
    let cell = reducer.view().cells.get("0").expect("cell row");
    assert!(
        cell.authoritative.is_empty(),
        "an executing trial contributes no authoritative value"
    );
    assert_eq!(
        cell.provisional
            .get("request_throughput.avg")
            .map(|stat| stat.value),
        Some(5.0),
        "it contributes a provisional value instead"
    );
}

#[test]
fn a_failed_terminal_is_not_waiting_for_a_summary() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Failed,
        ended_at_ns: None,
    });
    let trial = reducer.view().trials.get("t0").expect("trial row");
    assert!(
        !trial.summary_pending,
        "a failed trial will never publish a summary, so it is not pending one"
    );

    // A successful terminal with no headline yet IS still waiting.
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t1".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });
    assert!(
        reducer
            .view()
            .trials
            .get("t1")
            .expect("trial row")
            .summary_pending,
        "a successful trial whose summary has not arrived is pending"
    );
}

#[test]
fn an_admission_is_not_a_start_and_does_not_consume_the_start_slot() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    // The scheduler admits the trial, then it begins executing. The admission
    // carries no instant at all, so there is none to mistake for a start.
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    assert_eq!(
        reducer
            .view()
            .trials
            .get("t0")
            .expect("trial row")
            .started_at_ns,
        None,
        "an admission is not a start"
    );

    reducer.apply(&SweepObservation::TrialExecuting {
        id: "t0".to_owned(),
        started_at_ns: Some(2_000),
    });
    assert_eq!(
        reducer
            .view()
            .trials
            .get("t0")
            .expect("trial row")
            .started_at_ns
            .map(|ns| ns.get()),
        Some(2_000),
        "the observed execution start is the start, not the admission instant"
    );
}

#[test]
fn a_terminal_is_credited_to_the_cell_it_names_not_to_cell_zero() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    // A second cell, so "credited to cell 0" and "credited to its own cell"
    // are different answers rather than the same one.
    reducer.apply(&SweepObservation::Cell {
        index: 1,
        label: "concurrency=16".to_owned(),
        values: BTreeMap::from([("concurrency".to_owned(), "16".to_owned())]),
        trials_planned: 1,
    });
    // The child was never seen admitted, so cell 0 is the coordinate a default
    // would have invented for it — and, because a row's headline pools into
    // whatever cell the row names, its measurements would have been folded
    // into cell 0's statistics along with the count.
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "never-admitted".to_owned(),
        cell_index: 1,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });
    reducer.apply(&SweepObservation::TrialHeadline {
        id: "never-admitted".to_owned(),
        values: headline("request_throughput.avg", 900.0),
    });

    let trial = reducer
        .view()
        .trials
        .get("never-admitted")
        .expect("the terminal is recorded");
    assert_eq!(trial.state, SweepRunState::Terminal);
    assert_eq!(trial.outcome, Some(SweepRunOutcome::Succeeded));
    assert_eq!(
        trial.cell_index, 1,
        "the row is placed where the terminal says its child ran"
    );

    let own = reducer.view().cells.get("1").expect("cell 1 row");
    assert_eq!(own.trials_completed, 1);
    let stat = own
        .authoritative
        .get("request_throughput.avg")
        .expect("cell 1 carries the measurement");
    assert_eq!(stat.value, 900.0);
    assert_eq!(stat.n, Some(1));

    let cell_zero = reducer.view().cells.get("0").expect("cell 0 row");
    assert_eq!(
        cell_zero.trials_completed, 0,
        "cell 0 never ran this child, so it is not credited with it"
    );
    assert!(
        cell_zero.authoritative.is_empty(),
        "and the child's measurements are not folded into cell 0 either"
    );
}

#[test]
fn a_cooldown_is_present_only_while_one_is_in_force() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    assert_eq!(
        reducer.view().cooldown_seconds,
        None,
        "a host that never declared one has no cooldown"
    );

    reducer.apply(&SweepObservation::Cooldown { seconds: 30.0 });
    assert_eq!(reducer.view().cooldown_seconds, Some(30.0));

    reducer.apply(&SweepObservation::CooldownEnded);
    assert_eq!(
        reducer.view().cooldown_seconds,
        None,
        "a finished cooldown must not linger as if it were still running"
    );
}

#[test]
fn a_cooldown_is_never_inferred_from_trials_still_executing() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    // One trial executing while another is terminal: a renderer must not read
    // that as a global cooldown, so the view carries none.
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialExecuting {
        id: "t0".to_owned(),
        started_at_ns: None,
    });
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t1".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });

    assert_eq!(reducer.view().cooldown_seconds, None);
}

#[test]
fn a_repeated_terminal_does_not_re_decide_the_child() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: Some(2_000),
    });
    // A second terminal for the same child that disagrees with the first. Both
    // producers dedupe, so this is a transport or producer fault rather than a
    // normal sequence — but the projection is the contract owner, and adopting
    // the later outcome would leave the row saying "failed" while the cell,
    // whose counters moved for the first outcome, still counted a completion.
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Failed,
        ended_at_ns: Some(3_000),
    });

    let row = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(
        row.outcome,
        Some(SweepRunOutcome::Succeeded),
        "the first confirmed outcome stands"
    );
    assert_eq!(
        row.ended_at_ns,
        Some(DecimalI64(2_000)),
        "a contradicting repeat does not move the end the confirmed terminal carried"
    );
    let cell = reducer.view().cells.get("0").expect("cell row");
    assert_eq!(cell.trials_completed, 1);
    assert_eq!(
        cell.trials_failed, 0,
        "the cell counters must agree with the outcome the row reports"
    );
}

#[test]
fn a_repeated_succeeded_terminal_does_not_cancel_a_pending_summary() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });
    assert!(reducer.view().trials["t0"].summary_pending);

    // A contradicting repeat must not clear the flag either: the confirmed
    // outcome is still the successful one, and its summary is still owed.
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
        outcome: SweepRunOutcome::Failed,
        ended_at_ns: None,
    });
    assert!(
        reducer.view().trials["t0"].summary_pending,
        "a contradicted repeat cannot retract a summary the confirmed outcome still owes"
    );
}

#[test]
fn a_terminal_that_contradicts_the_rows_coordinate_keeps_the_count_with_the_row() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::Cell {
        index: 1,
        label: "concurrency=16".to_owned(),
        values: BTreeMap::from([("concurrency".to_owned(), "16".to_owned())]),
        trials_planned: 1,
    });
    // Admitted at cell 0, terminal naming cell 1. Both producers build the two
    // frames from the same per-trial key, so this is a producer fault rather
    // than a sequence — but a fault must not be able to credit the count to one
    // cell while the row's headline pools into another.
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "t0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialTerminal {
        id: "t0".to_owned(),
        cell_index: 1,
        trial: 0,
        outcome: SweepRunOutcome::Succeeded,
        ended_at_ns: None,
    });
    reducer.apply(&SweepObservation::TrialHeadline {
        id: "t0".to_owned(),
        values: headline("request_throughput.avg", 100.0),
    });

    let row = reducer.view().trials.get("t0").expect("trial row");
    assert_eq!(
        row.cell_index, 0,
        "the row keeps the coordinate it was admitted at"
    );

    let own = reducer.view().cells.get("0").expect("cell 0 row");
    assert_eq!(own.trials_completed, 1);
    assert_eq!(
        own.authoritative["request_throughput.avg"].n,
        Some(1),
        "the count and the statistics stay in the same cell"
    );

    let other = reducer.view().cells.get("1").expect("cell 1 row");
    assert_eq!(
        other.trials_completed, 0,
        "a coordinate the row does not hold is not credited with it"
    );
    assert!(other.authoritative.is_empty());
}

/// One cell's authoritative and provisional statistics.
type CellStatistics = (BTreeMap<String, CellStat>, BTreeMap<String, CellStat>);

/// The cell statistics an unconditional rebuild produces: every trial in the
/// sweep re-bucketed by its state, then summarized per cell.
///
/// This is a from-scratch reference for the reducer's incremental rebuild, so
/// the two can be compared after every observation.
fn reference_cells(view: &SweepView) -> BTreeMap<String, CellStatistics> {
    let mut authoritative: BTreeMap<u32, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    let mut provisional: BTreeMap<u32, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    for trial in view.trials.values() {
        let bucket = match trial.state {
            SweepRunState::Terminal if trial.outcome == Some(SweepRunOutcome::Succeeded) => {
                &mut authoritative
            }
            SweepRunState::Terminal => continue,
            SweepRunState::Planned | SweepRunState::Unknown => continue,
            SweepRunState::Admitted
            | SweepRunState::Profiling
            | SweepRunState::Processing
            | SweepRunState::Executing
            | SweepRunState::CancelRequested => &mut provisional,
        };
        let entry = bucket.entry(trial.cell_index).or_default();
        for (tag, value) in &trial.headline {
            if value.is_finite() {
                entry.entry(tag.clone()).or_default().push(*value);
            }
        }
    }
    let mut out = BTreeMap::new();
    for (key, cell) in &view.cells {
        out.insert(
            key.clone(),
            (
                summarize_reference(authoritative.get(&cell.index)),
                summarize_reference(provisional.get(&cell.index)),
            ),
        );
    }
    out
}

fn summarize_reference(values: Option<&BTreeMap<String, Vec<f64>>>) -> BTreeMap<String, CellStat> {
    let mut out = BTreeMap::new();
    let Some(values) = values else {
        return out;
    };
    for (tag, samples) in values {
        if samples.is_empty() {
            continue;
        }
        let count = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / count;
        let (std, cv) = if samples.len() > 1 {
            let variance = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (count - 1.0);
            let std = variance.sqrt();
            let cv = if mean == 0.0 {
                None
            } else {
                Some(std / mean.abs())
            };
            (Some(std), cv)
        } else {
            (None, None)
        };
        out.insert(
            tag.clone(),
            CellStat {
                value: mean,
                cv,
                std,
                n: u32::try_from(samples.len()).ok(),
            },
        );
    }
    out
}

fn assert_cells_match_reference(reducer: &SweepReducer, step: usize) {
    let view = reducer.view();
    let expected = reference_cells(view);
    for (key, cell) in &view.cells {
        let (authoritative, provisional) = expected
            .get(key)
            .expect("the reference covers every cell the view holds");
        assert_eq!(
            &cell.authoritative, authoritative,
            "authoritative statistics drifted from a full rebuild at step {step} (cell {key})"
        );
        assert_eq!(
            &cell.provisional, provisional,
            "provisional statistics drifted from a full rebuild at step {step} (cell {key})"
        );
    }
}

/// The reducer rebuilds a cell only when an observation can change it. This
/// replays a scripted sequence that exercises every observation variant —
/// including ones that cannot touch an aggregate — and checks the cells
/// against a full rebuild after every single step.
#[test]
fn gated_recomputation_matches_a_full_rebuild_after_every_observation() {
    let mut reducer = SweepReducer::new(identity());
    let script = vec![
        SweepObservation::Plan {
            params: vec!["concurrency".to_owned()],
            order: Some("independent".to_owned()),
            trials_per_cell: Some(2),
        },
        SweepObservation::Cell {
            index: 0,
            label: "concurrency=8".to_owned(),
            values: BTreeMap::from([("concurrency".to_owned(), "8".to_owned())]),
            trials_planned: 2,
        },
        SweepObservation::Cell {
            index: 1,
            label: "concurrency=16".to_owned(),
            values: BTreeMap::from([("concurrency".to_owned(), "16".to_owned())]),
            trials_planned: 2,
        },
        // Observations that cannot change an aggregate.
        SweepObservation::Meta {
            meta: Box::new(SweepMeta::new("sweep-1".to_owned())),
        },
        SweepObservation::Spec {
            spec: Box::default(),
        },
        SweepObservation::Verdict {
            verdict: Box::default(),
        },
        SweepObservation::HostObservedBest {
            best: Box::new(aiperf_results::live_view::sweep::HostObservedBest {
                values: BTreeMap::from([("concurrency".to_owned(), "8".to_owned())]),
                objectives: BTreeMap::from([("tps.avg".to_owned(), 110.0)]),
            }),
        },
        SweepObservation::Cooldown { seconds: 1.5 },
        SweepObservation::CooldownEnded,
        // Cell 0, trial 0: a headline while still in flight, then a terminal,
        // then the summary that a successful terminal still owes.
        SweepObservation::TrialAdmitted {
            id: "a0".to_owned(),
            cell_index: 0,
            trial: 0,
        },
        SweepObservation::TrialExecuting {
            id: "a0".to_owned(),
            started_at_ns: Some(10),
        },
        SweepObservation::TrialProgress {
            id: "a0".to_owned(),
            progress_percent: 50.0,
        },
        SweepObservation::TrialVitals {
            id: "a0".to_owned(),
            workers_ready: Some(1),
            workers_total: Some(2),
            model: Some("m".to_owned()),
        },
        SweepObservation::TrialHeadline {
            id: "a0".to_owned(),
            values: headline("tps", 100.0),
        },
        SweepObservation::TrialTerminal {
            id: "a0".to_owned(),
            cell_index: 0,
            trial: 0,
            outcome: SweepRunOutcome::Succeeded,
            ended_at_ns: Some(20),
        },
        SweepObservation::TrialHeadline {
            id: "a0".to_owned(),
            values: BTreeMap::from([("tps".to_owned(), 110.0), ("ttft".to_owned(), 0.5)]),
        },
        // Cell 0, trial 1: terminal first (the summary is still owed), then the
        // headline that fills it in.
        SweepObservation::TrialTerminal {
            id: "a1".to_owned(),
            cell_index: 0,
            trial: 1,
            outcome: SweepRunOutcome::Succeeded,
            ended_at_ns: Some(30),
        },
        SweepObservation::TrialHeadline {
            id: "a1".to_owned(),
            values: headline("tps", 200.0),
        },
        // Cell 1: a cancelled trial whose in-flight headline must leave the
        // provisional bucket when the terminal lands.
        SweepObservation::TrialAdmitted {
            id: "b0".to_owned(),
            cell_index: 1,
            trial: 0,
        },
        SweepObservation::TrialHeadline {
            id: "b0".to_owned(),
            values: headline("tps", 300.0),
        },
        SweepObservation::TrialCancelRequested {
            id: "b0".to_owned(),
        },
        SweepObservation::TrialTerminal {
            id: "b0".to_owned(),
            cell_index: 1,
            trial: 0,
            outcome: SweepRunOutcome::Cancelled,
            ended_at_ns: None,
        },
        SweepObservation::TrialTerminal {
            id: "b1".to_owned(),
            cell_index: 1,
            trial: 1,
            outcome: SweepRunOutcome::Failed,
            ended_at_ns: None,
        },
        // A repeated, contradicting terminal does not re-decide the row.
        SweepObservation::TrialTerminal {
            id: "a0".to_owned(),
            cell_index: 0,
            trial: 0,
            outcome: SweepRunOutcome::Failed,
            ended_at_ns: Some(40),
        },
        // A headline for a child the projection never saw changes nothing.
        SweepObservation::TrialHeadline {
            id: "ghost".to_owned(),
            values: headline("tps", 1.0),
        },
        // A cell row that appears after a trial already names it.
        SweepObservation::TrialTerminal {
            id: "c0".to_owned(),
            cell_index: 2,
            trial: 0,
            outcome: SweepRunOutcome::Succeeded,
            ended_at_ns: None,
        },
        SweepObservation::TrialHeadline {
            id: "c0".to_owned(),
            values: headline("tps", 9.0),
        },
        SweepObservation::Cell {
            index: 2,
            label: "concurrency=32".to_owned(),
            values: BTreeMap::from([("concurrency".to_owned(), "32".to_owned())]),
            trials_planned: 1,
        },
        SweepObservation::CellConverged { index: 1 },
        SweepObservation::Finished,
    ];

    for (step, observation) in script.iter().enumerate() {
        reducer.apply(observation);
        assert_cells_match_reference(&reducer, step);
    }

    // The comparison is not vacuous: the script produced measured statistics
    // in more than one cell, and a cell that appeared late still got them.
    let cell0 = reducer.view().cells.get("0").expect("cell 0 row");
    // Both cell-0 trials are confirmed successful, and both published a
    // summary: the later headline for `a0`, and the one `a1` owed after its
    // terminal.
    assert_eq!(cell0.authoritative["tps"].value, 155.0);
    assert_eq!(cell0.authoritative["tps"].n, Some(2));
    assert_eq!(cell0.authoritative["ttft"].value, 0.5);
    assert!(cell0.provisional.is_empty());

    let cell1 = reducer.view().cells.get("1").expect("cell 1 row");
    assert!(cell1.authoritative.is_empty());
    assert!(cell1.provisional.is_empty());

    let cell2 = reducer.view().cells.get("2").expect("cell 2 row");
    assert_eq!(cell2.authoritative["tps"].value, 9.0);
    assert_eq!(cell2.authoritative["tps"].n, Some(1));
}

#[test]
fn non_finite_sweep_observations_drop_only_the_offending_field() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    reducer.apply(&SweepObservation::TrialAdmitted {
        id: "a0".to_owned(),
        cell_index: 0,
        trial: 0,
    });
    reducer.apply(&SweepObservation::TrialProgress {
        id: "a0".to_owned(),
        progress_percent: f64::NAN,
    });
    reducer.apply(&SweepObservation::Cooldown {
        seconds: f64::INFINITY,
    });
    reducer.apply(&SweepObservation::TrialHeadline {
        id: "a0".to_owned(),
        values: BTreeMap::from([("bad".to_owned(), f64::NAN), ("good".to_owned(), 100.0)]),
    });
    reducer.apply(&SweepObservation::Spec {
        spec: Box::new(SweepSpec {
            sla_filters: vec![
                SlaFilter {
                    tag: "bad".to_owned(),
                    stat: "avg".to_owned(),
                    op: "lt".to_owned(),
                    threshold: f64::NAN,
                },
                SlaFilter {
                    tag: "good".to_owned(),
                    stat: "avg".to_owned(),
                    op: "lt".to_owned(),
                    threshold: 10.0,
                },
            ],
            ..SweepSpec::default()
        }),
    });
    reducer.apply(&SweepObservation::Verdict {
        verdict: Box::new(PlannerVerdict {
            best_trials: vec![BestTrial {
                iteration: 0,
                values: BTreeMap::new(),
                objectives: BTreeMap::from([
                    ("bad".to_owned(), f64::INFINITY),
                    ("good".to_owned(), 100.0),
                ]),
                feasible: None,
                feasible_count: None,
            }],
            boundary: Some(BoundarySummary {
                feasible_max: Some(f64::NAN),
                infeasible_min: Some(2.0),
                ..BoundarySummary::default()
            }),
            ..PlannerVerdict::default()
        }),
    });
    reducer.apply(&SweepObservation::HostObservedBest {
        best: Box::new(HostObservedBest {
            values: BTreeMap::new(),
            objectives: BTreeMap::from([("bad".to_owned(), f64::NAN), ("good".to_owned(), 100.0)]),
        }),
    });

    let trial = &reducer.view().trials["a0"];
    assert_eq!(trial.progress_percent, None);
    assert!(!trial.headline.contains_key("bad"));
    assert_eq!(trial.headline["good"], 100.0);
    assert_eq!(reducer.view().cooldown_seconds, None);
    assert_eq!(reducer.view().spec.sla_filters.len(), 1);
    assert_eq!(reducer.view().spec.sla_filters[0].tag, "good");
    let verdict = reducer.view().verdict.as_ref().expect("verdict");
    assert_eq!(verdict.best_trials[0].objectives.len(), 1);
    assert_eq!(verdict.best_trials[0].objectives["good"], 100.0);
    let boundary = verdict.boundary.as_ref().expect("boundary");
    assert_eq!(boundary.feasible_max, None);
    assert_eq!(boundary.infeasible_min, Some(2.0));
    let best = reducer.view().host_observed_best.as_ref().expect("best");
    assert_eq!(best.objectives.len(), 1);
    assert_eq!(best.objectives["good"], 100.0);

    let frame = LiveFrame::SnapshotPart(SnapshotPart {
        index: 0,
        payload: SnapshotPayload::Sweep {
            view: Box::new(reducer.view().clone()),
        },
    });
    frame
        .encode()
        .expect("one bad peer field must not reject the whole snapshot");
}

#[test]
fn non_finite_derived_cell_statistics_do_not_poison_the_snapshot() {
    let mut reducer = SweepReducer::new(identity());
    plan(&mut reducer);
    for (id, trial) in [("a0", 0), ("a1", 1)] {
        reducer.apply(&SweepObservation::TrialTerminal {
            id: id.to_owned(),
            cell_index: 0,
            trial,
            outcome: SweepRunOutcome::Succeeded,
            ended_at_ns: None,
        });
        reducer.apply(&SweepObservation::TrialHeadline {
            id: id.to_owned(),
            values: BTreeMap::from([("good".to_owned(), 5.0), ("overflow".to_owned(), f64::MAX)]),
        });
    }

    let cell = &reducer.view().cells["0"];
    assert_eq!(cell.authoritative["good"].value, 5.0);
    assert!(!cell.authoritative.contains_key("overflow"));
    let frame = LiveFrame::SnapshotPart(SnapshotPart {
        index: 0,
        payload: SnapshotPayload::Sweep {
            view: Box::new(reducer.view().clone()),
        },
    });
    frame
        .encode()
        .expect("a derived overflow must not reject the whole snapshot");
}
