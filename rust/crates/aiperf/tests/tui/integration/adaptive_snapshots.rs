// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reviewed native snapshots of the adaptive page across deterministic scenarios.
//!
//! The oracle has no adaptive dashboard, so these snapshots are reviewed and
//! blessed (`AIPERF_TUI_BLESS=1`), not captured from it.

use crate::tui_integration::snapshot;

use aiperf::tui::adaptive::model::{
    ControllerPhase, MeasurementWindow, Outcome, SlaObservation, Verdict,
};
use aiperf::tui::keymap::Key;
use aiperf::tui::shell::Shell;

const DIR: &str = "adaptive_snapshots";

/// A saturating server: p95 latency grows with concurrency and crosses the
/// 100 ms SLA near 22; TTFT p95 is a third of it.
fn window(
    iteration: u64,
    concurrency: f64,
    stage: ControllerPhase,
    next: Option<f64>,
) -> MeasurementWindow {
    let p95 = 38.0 + 0.13 * concurrency * concurrency;
    let ttft = p95 / 3.0;
    let verdict = if p95 <= 100.0 && ttft <= 40.0 {
        Verdict::Pass
    } else {
        Verdict::Fail
    };
    #[allow(clippy::cast_precision_loss)]
    let elapsed_s = (iteration + 1) as f64 * 2.0;
    MeasurementWindow {
        phase_name: "profiling".into(),
        iteration,
        controller_phase: stage,
        elapsed_s,
        duration_s: 2.0,
        control_variable: "concurrency".into(),
        control_value: concurrency,
        next_control_value: next,
        verdict,
        rejection_reason: (verdict == Verdict::Fail).then(|| "sla_miss".to_owned()),
        slas: vec![
            SlaObservation {
                key: "request_latency:p95:le:100".into(),
                metric: "request_latency".into(),
                stat: "p95".into(),
                is_upper_bound: true,
                is_strict: false,
                threshold: 100.0,
                observed: Some(p95),
            },
            SlaObservation {
                key: "time_to_first_token:p95:le:40".into(),
                metric: "time_to_first_token".into(),
                stat: "p95".into(),
                is_upper_bound: true,
                is_strict: false,
                threshold: 40.0,
                observed: Some(ttft),
            },
        ],
        binding_sla: Some("request_latency:p95:le:100".into()),
        completed: (concurrency * 24.0) as u64,
        errors: 0,
        cancelled: 0,
        throughput_rps: Some(concurrency * 12.0 / (1.0 + concurrency / 40.0)),
        latency_p95_ms: Some(p95),
        ttft_p95_ms: Some(ttft),
        itl_p95_ms: Some(5.0 + concurrency * 0.05),
        last_passing_value: None,
        first_failing_value: None,
        outcome: None,
    }
}

/// Discover from 1 in steps of 3 until the first failure, then sustain at the
/// last pass for `sustain` windows.
fn ramp(shell: &mut Shell, through: f64, sustain: u64) -> u64 {
    let mut iteration = 0;
    let mut value = 1.0;
    let mut last_pass = None;
    loop {
        let mut w = window(iteration, value, ControllerPhase::Discover, None);
        let passed = w.verdict == Verdict::Pass;
        if passed {
            last_pass = Some(value);
        }
        w.last_passing_value = last_pass;
        w.first_failing_value = (!passed).then_some(value);
        w.next_control_value = Some(if passed { value + 3.0 } else { value - 3.0 });
        shell.on_adaptive_window(w);
        iteration += 1;
        if !passed || value >= through {
            break;
        }
        value += 3.0;
    }
    let failing = value;
    for _ in 0..sustain {
        let mut w = window(iteration, failing - 3.0, ControllerPhase::Sustain, None);
        w.last_passing_value = Some(failing - 3.0);
        w.first_failing_value = Some(failing);
        shell.on_adaptive_window(w);
        iteration += 1;
    }
    iteration
}

#[test]
fn discovering_mid_ramp() {
    let mut shell = Shell::new("NVIDIA AIPerf");
    ramp(&mut shell, 13.0, 0);
    snapshot::check(
        DIR,
        "adaptive_discover_240x100",
        &mut shell,
        (240, 100),
        30.0,
    );
    snapshot::check(DIR, "adaptive_discover_200x50", &mut shell, (200, 50), 30.0);
}

#[test]
fn boundary_found_and_sustained() {
    let mut shell = Shell::new("NVIDIA AIPerf");
    let iteration = ramp(&mut shell, 100.0, 3);
    // One inconclusive window, then the terminal sustain window.
    let mut quiet = window(iteration, 19.0, ControllerPhase::Sustain, None);
    quiet.verdict = Verdict::Inconclusive;
    quiet.rejection_reason = Some("insufficient_samples".into());
    quiet.completed = 0;
    quiet.slas.iter_mut().for_each(|s| s.observed = None);
    quiet.latency_p95_ms = None;
    quiet.ttft_p95_ms = None;
    quiet.last_passing_value = Some(19.0);
    quiet.first_failing_value = Some(22.0);
    shell.on_adaptive_window(quiet);
    let mut last = window(iteration + 1, 19.0, ControllerPhase::Complete, None);
    last.last_passing_value = Some(19.0);
    last.first_failing_value = Some(22.0);
    last.outcome = Some((Outcome::Completed, "sustain_duration_completed".into()));
    shell.on_adaptive_window(last);
    snapshot::check(
        DIR,
        "adaptive_complete_240x100",
        &mut shell,
        (240, 100),
        60.0,
    );
    // `s` plots the TTFT SLA instead.
    shell.on_key(Key::Char('s'), 60.0);
    snapshot::check(
        DIR,
        "adaptive_complete_ttft_200x50",
        &mut shell,
        (200, 50),
        60.0,
    );
}

#[test]
fn no_sustainable_value_and_the_run_page() {
    let mut shell = Shell::new("NVIDIA AIPerf");
    let mut w = window(0, 30.0, ControllerPhase::Complete, None);
    w.first_failing_value = Some(30.0);
    w.outcome = Some((Outcome::Failed, "no_sustainable_concurrency_found".into()));
    shell.on_adaptive_window(w);
    snapshot::check(DIR, "adaptive_failed_160x45", &mut shell, (160, 45), 5.0);
    // `tab` returns to the run page, which now names the adaptive page.
    shell.on_key(Key::Tab, 5.0);
    snapshot::check(
        DIR,
        "run_page_with_adaptive_200x50",
        &mut shell,
        (200, 50),
        5.0,
    );
}
