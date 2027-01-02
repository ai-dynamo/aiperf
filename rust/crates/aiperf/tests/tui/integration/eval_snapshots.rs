// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reviewed native snapshots of the evaluation page across deterministic
//! scenarios: preparation, a SWE-bench-scale A/B suite mid-run, admission
//! paused while cancelling, completion, an untrusted journal, a narrow
//! terminal, and maximized panels.
//!
//! The oracle has no evaluation dashboard, so these snapshots are reviewed and
//! blessed (`AIPERF_TUI_BLESS=1`), not captured from it.

use crate::tui_integration::snapshot;

use aiperf::tui::eval::model::{
    Activity, Budget, EvalEvent, EvalPlan, ImageProgress, Outcome, PrepPhase, RepetitionPlanRow,
    Retry, Stage, TrialEnd, TrialRowLocation, TrialStart,
};
use aiperf::tui::keymap::Key;
use aiperf::tui::shell::Shell;

const DIR: &str = "eval_snapshots";

/// Tasks in the large suite (SWE-bench-style names).
const TASKS: usize = 125;
/// Repetitions per task.
const REPETITIONS: u32 = 2;
/// Profiles compared.
const PROFILES: [&str; 2] = ["baseline", "candidate"];
/// Trial concurrency.
const CONCURRENCY: usize = 32;

fn task(index: usize) -> String {
    let repos = [
        "django__django",
        "astropy__astropy",
        "sympy__sympy",
        "scikit-learn__scikit-learn",
        "sphinx-doc__sphinx",
    ];
    format!("{}-{}", repos[index % repos.len()], 11_000 + index * 37)
}

fn plan() -> EvalPlan {
    let mut repetitions = Vec::new();
    for profile in 0..PROFILES.len() {
        for index in 0..TASKS {
            for repetition in 0..REPETITIONS {
                repetitions.push(RepetitionPlanRow {
                    task: task(index),
                    profile,
                    repetition,
                });
            }
        }
    }
    EvalPlan {
        profiles: PROFILES.iter().map(|p| (*p).to_owned()).collect(),
        repetitions,
        concurrency: CONCURRENCY,
        is_regrade: false,
    }
}

/// A deterministic outcome for finished trial `n`: the candidate passes more.
fn outcome(n: usize, profile: usize) -> (Outcome, Option<f64>, &'static str) {
    let roll = (n * 7_919 + profile * 104_729) % 100;
    let pass_rate = if profile == 0 { 38 } else { 52 };
    match roll {
        r if r < pass_rate => (Outcome::Passed, Some(1.0), "submitted"),
        r if r < 88 => (Outcome::Failed, Some(0.0), "submitted"),
        r if r < 92 => (
            Outcome::Unscored("no_patch".into()),
            None,
            "limit_reached(model_calls)",
        ),
        r if r < 95 => (
            Outcome::Excluded("invalid_measurement".into()),
            None,
            "provider_failed(unavailable)",
        ),
        r if r < 99 => (
            Outcome::Infrastructure("environment_open".into()),
            None,
            "submitted",
        ),
        _ => (
            Outcome::HarnessFault("trajectory_write".into()),
            None,
            "submitted",
        ),
    }
}

const fn at(repetition_row_index: usize, trial_index: u32) -> TrialRowLocation {
    TrialRowLocation {
        repetition_row_index,
        trial_index,
    }
}

fn start(shell: &mut Shell, at: TrialRowLocation, mono: f64) {
    shell.on_eval_event(
        EvalEvent::Started(TrialStart {
            at,
            is_verify_only: false,
            is_replayed: false,
        }),
        mono,
    );
}

fn preparing(images: usize) -> Shell {
    let mut shell = Shell::new("NVIDIA AIPerf");
    shell.on_eval_event(
        EvalEvent::Subtitle("swebench-verified · baseline vs candidate".into()),
        0.0,
    );
    for (mono, phase) in [
        (0.2, PrepPhase::Resolve),
        (1.0, PrepPhase::Sources),
        (9.0, PrepPhase::Preflight),
        (11.0, PrepPhase::Images),
    ] {
        shell.on_eval_event(EvalEvent::Phase(phase), mono);
    }
    shell.on_eval_event(
        EvalEvent::Images(ImageProgress {
            settled: images,
            reused: images / 2,
            failed: 1,
            total: TASKS,
        }),
        40.0,
    );
    shell
}

/// The large A/B suite about ten minutes in: 300 trials finished (with a few
/// retries), 32 trials live across stages, half-way through their budgets.
fn running() -> Shell {
    let mut shell = preparing(TASKS - 1);
    shell.on_eval_event(EvalEvent::Phase(PrepPhase::Trials), 60.0);
    shell.on_eval_event(EvalEvent::Plan(plan()), 60.0);
    let per_profile = TASKS * REPETITIONS as usize;
    let mut mono = 60.0;
    // Finish trials in admission order, alternating profiles.
    for n in 0..300 {
        let profile = n % 2;
        let trial = profile * per_profile + n / 2;
        mono += 2.0;
        start(
            &mut shell,
            at(trial, 0),
            mono - 95.0 - (n % 13) as f64 * 7.0,
        );
        shell.on_eval_event(
            EvalEvent::Activity(
                at(trial, 0),
                Activity {
                    calls: 12 + (n % 17) as u32,
                    failed_calls: u32::from(n % 23 == 0),
                    input_tokens: 180_000 + (n as u64 % 31) * 9_000,
                    output_tokens: 6_000 + (n as u64 % 11) * 700,
                    last_latency_s: Some(2.0 + (n % 9) as f64 * 0.4),
                },
            ),
            mono - 1.0,
        );
        let (outcome, reward, stop) = outcome(n, profile);
        let is_infrastructure = matches!(outcome, Outcome::Infrastructure(_));
        shell.on_eval_event(
            EvalEvent::Finished(TrialEnd {
                at: at(trial, 0),
                outcome,
                reward,
                stop: Some(stop.into()),
                is_replayed: false,
            }),
            mono,
        );
        if is_infrastructure {
            shell.on_eval_event(
                EvalEvent::Retry(Retry {
                    at: at(trial, 0),
                    cause: "environment_open".into(),
                    is_verify_only: false,
                }),
                mono,
            );
            start(&mut shell, at(trial, 1), mono);
            mono += 1.0;
            shell.on_eval_event(
                EvalEvent::Finished(TrialEnd {
                    at: at(trial, 1),
                    outcome: Outcome::Passed,
                    reward: Some(1.0),
                    stop: Some("submitted".into()),
                    is_replayed: false,
                }),
                mono,
            );
        }
    }
    // 32 live trials, staggered across stages.
    let stages = [
        Stage::Provision,
        Stage::Agent,
        Stage::Agent,
        Stage::Agent,
        Stage::Agent,
        Stage::Freeze,
        Stage::Verify,
        Stage::Verify,
    ];
    for k in 0..CONCURRENCY {
        let profile = k % 2;
        let trial = profile * per_profile + 150 + k / 2;
        let begun = mono - 30.0 - (k as f64) * 41.0;
        start(&mut shell, at(trial, 0), begun);
        shell.on_eval_event(
            EvalEvent::Budget(
                at(trial, 0),
                Budget {
                    model_calls: Some(100),
                    wall_s: Some(1_800.0),
                },
            ),
            begun,
        );
        shell.on_eval_event(
            EvalEvent::Stage(at(trial, 0), stages[k % stages.len()]),
            begun + 20.0 + (k as f64) * 3.0,
        );
        shell.on_eval_event(
            EvalEvent::Activity(
                at(trial, 0),
                Activity {
                    calls: (k as u32 * 3) % 97,
                    failed_calls: u32::from(k == 5),
                    input_tokens: 12_000 * k as u64,
                    output_tokens: 400 * k as u64,
                    last_latency_s: (k % 4 != 0).then_some(1.5 + (k % 7) as f64 * 0.6),
                },
            ),
            mono,
        );
    }
    shell
}

/// The monotonic time every running snapshot renders at.
fn now() -> f64 {
    60.0 + 300.0 * 2.0 + 20.0
}

#[test]
fn preparing_images() {
    let mut shell = preparing(57);
    snapshot::check(DIR, "preparing_120x40", &mut shell, (120, 40), 42.0);
}

#[test]
fn a_large_ab_suite_mid_run() {
    let mut shell = running();
    snapshot::check(DIR, "running_240x100", &mut shell, (240, 100), now());
    snapshot::check(DIR, "running_200x50", &mut shell, (200, 50), now());
    snapshot::check(DIR, "running_narrow_80x24", &mut shell, (80, 24), now());
}

#[test]
fn maximized_trial_map_and_active_trials() {
    let mut shell = running();
    shell.on_key(Key::Char('3'), now());
    snapshot::check(DIR, "trial_map_200x50", &mut shell, (200, 50), now());
    shell.on_key(Key::Char('2'), now());
    snapshot::check(DIR, "active_trials_200x50", &mut shell, (200, 50), now());
}

#[test]
fn admission_paused_while_cancelling() {
    let mut shell = running();
    shell.on_eval_event(EvalEvent::AdmissionPaused(true), now());
    shell.on_cancel_requested(now());
    snapshot::check(
        DIR,
        "paused_cancelling_160x45",
        &mut shell,
        (160, 45),
        now() + 1.0,
    );
}

#[test]
fn complete_and_untrusted() {
    let mut shell = running();
    shell.on_eval_event(EvalEvent::Closed { is_complete: false }, now());
    snapshot::check(
        DIR,
        "closed_incomplete_200x50",
        &mut shell,
        (200, 50),
        now() + 30.0,
    );
    let mut shell = running();
    shell.on_eval_event(
        EvalEvent::Unavailable("journal state mismatch".into()),
        now(),
    );
    snapshot::check(DIR, "unavailable_120x40", &mut shell, (120, 40), now());
}
