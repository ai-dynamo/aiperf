// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measurement windows per adaptive phase of each run; the phase that
//! received the latest window is shown.

use std::collections::VecDeque;

use super::model::{MeasurementWindow, Verdict};

/// Windows kept per phase (a window per second for over two hours).
pub const MAX_WINDOWS: usize = 8192;

/// Phases kept across a sweep's runs (the oldest are dropped).
pub const MAX_PHASES: usize = 16;

/// One adaptive phase's windows within one run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhaseWindows {
    /// The run the phase belongs to (`Run 3 · concurrency=8`) when the screen
    /// spans several runs; `None` for a single run.
    pub run: Option<String>,
    /// Phase name.
    pub phase_name: String,
    /// Windows in arrival order (bounded; the oldest drop first).
    pub windows: VecDeque<MeasurementWindow>,
    /// Windows dropped by the bound.
    pub dropped: usize,
    /// Unique per phase opened on this page (never reused, unlike its slot
    /// or address once older phases are dropped).
    pub id: u64,
}

impl PhaseWindows {
    /// The latest window.
    #[must_use]
    pub fn latest(&self) -> Option<&MeasurementWindow> {
        self.windows.back()
    }

    /// Windows with `verdict`.
    #[must_use]
    pub fn count(&self, verdict: Verdict) -> usize {
        self.windows.iter().filter(|w| w.verdict == verdict).count()
    }

    /// `profiling`, or `Run 3 · concurrency=8 · profiling` within a sweep.
    #[must_use]
    pub fn title(&self) -> String {
        match &self.run {
            Some(run) => format!("{run} · {}", self.phase_name),
            None => self.phase_name.clone(),
        }
    }
}

/// Adaptive state across runs and phases.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AdaptiveState {
    /// Phases in first-seen order.
    pub phases: Vec<PhaseWindows>,
    latest: Option<usize>,
    next_id: u64,
}

impl AdaptiveState {
    /// Record a window of `run`'s phase, opening the phase on first sight.
    /// Windows of different runs never share a phase: each run restarts its
    /// elapsed time and controller.
    pub fn push(&mut self, run: Option<&str>, window: MeasurementWindow) {
        let index = match self
            .phases
            .iter()
            .position(|p| p.phase_name == window.phase_name && p.run.as_deref() == run)
        {
            Some(index) => index,
            None => {
                // Only the latest phase is shown: earlier runs' phases are
                // bounded (oldest dropped) so a long sweep cannot grow them.
                if self.phases.len() == MAX_PHASES {
                    self.phases.remove(0);
                }
                self.next_id += 1;
                self.phases.push(PhaseWindows {
                    run: run.map(str::to_owned),
                    phase_name: window.phase_name.clone(),
                    id: self.next_id,
                    ..PhaseWindows::default()
                });
                self.phases.len() - 1
            }
        };
        let phase = &mut self.phases[index];
        if phase.windows.len() == MAX_WINDOWS {
            phase.windows.pop_front();
            phase.dropped += 1;
        }
        phase.windows.push_back(window);
        self.latest = Some(index);
    }

    /// The phase shown: the one that received the latest window.
    #[must_use]
    pub fn current(&self) -> Option<&PhaseWindows> {
        self.phases.get(self.latest?)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tui::adaptive::model::{ControllerPhase, SlaObservation};

    pub(crate) fn window(
        iteration: u64,
        value: f64,
        verdict: Verdict,
        p95: f64,
    ) -> MeasurementWindow {
        #[allow(clippy::cast_precision_loss)]
        let elapsed_s = (iteration + 1) as f64 * 2.0;
        MeasurementWindow {
            phase_name: "profiling".into(),
            iteration,
            controller_phase: ControllerPhase::Discover,
            elapsed_s,
            duration_s: 2.0,
            control_variable: "concurrency".into(),
            control_value: value,
            next_control_value: (verdict == Verdict::Pass).then_some(value + 3.0),
            verdict,
            rejection_reason: (verdict == Verdict::Fail).then(|| "sla_miss".to_owned()),
            slas: vec![SlaObservation {
                key: "request_latency:p95:le:100".into(),
                metric: "request_latency".into(),
                stat: "p95".into(),
                is_upper_bound: true,
                is_strict: false,
                threshold: 100.0,
                observed: Some(p95),
            }],
            binding_sla: Some("request_latency:p95:le:100".into()),
            completed: 200,
            errors: 0,
            cancelled: 0,
            throughput_rps: Some(value * 5.0),
            latency_p95_ms: Some(p95),
            ttft_p95_ms: Some(p95 / 3.0),
            itl_p95_ms: Some(5.0),
            last_passing_value: None,
            first_failing_value: None,
            outcome: None,
        }
    }

    #[test]
    fn windows_group_by_phase_and_stay_bounded() {
        let mut state = AdaptiveState::default();
        state.push(None, window(0, 1.0, Verdict::Pass, 40.0));
        let mut other = window(0, 1.0, Verdict::Fail, 140.0);
        other.phase_name = "second".into();
        state.push(None, other);
        assert_eq!(state.phases.len(), 2);
        assert_eq!(
            state.current().map(|p| p.phase_name.as_str()),
            Some("second")
        );
        for i in 0..MAX_WINDOWS as u64 {
            state.push(None, window(i, 1.0, Verdict::Pass, 40.0));
        }
        assert_eq!(state.phases[0].windows.len(), MAX_WINDOWS);
        assert_eq!(state.phases[0].dropped, 1);
        assert_eq!(state.phases[0].count(Verdict::Pass), MAX_WINDOWS);
    }

    #[test]
    fn each_run_keeps_its_own_windows() {
        let mut state = AdaptiveState::default();
        state.push(
            Some("Run 1 · concurrency=1"),
            window(0, 1.0, Verdict::Pass, 40.0),
        );
        state.push(
            Some("Run 2 · concurrency=2"),
            window(0, 4.0, Verdict::Pass, 50.0),
        );
        state.push(
            Some("Run 2 · concurrency=2"),
            window(1, 7.0, Verdict::Fail, 140.0),
        );
        assert_eq!(state.phases.len(), 2);
        assert_eq!(state.phases[0].windows.len(), 1);
        let current = state.current().expect("a phase");
        assert_eq!(current.windows.len(), 2);
        assert_eq!(current.title(), "Run 2 · concurrency=2 · profiling");
    }

    #[test]
    fn sla_labels_and_margins_follow_the_bound_direction() {
        let w = window(0, 1.0, Verdict::Pass, 80.0);
        assert_eq!(w.slas[0].label(), "request_latency p95 ≤ 100");
        assert_eq!(w.slas[0].short_label(), "Latency p95");
        assert_eq!(w.slas[0].margin(), Some(0.2));
        let mut lower = w.slas[0].clone();
        lower.is_upper_bound = false;
        lower.threshold = 0.1;
        lower.observed = Some(0.05);
        assert_eq!(lower.label(), "request_latency p95 ≥ 0.1");
        assert_eq!(lower.margin(), Some(-0.5));
        // A strict bound fails at equality and says so.
        let mut strict = w.slas[0].clone();
        strict.is_strict = true;
        assert_eq!(strict.label(), "request_latency p95 < 100");
        assert!(!strict.passes(100.0));
        assert!(w.slas[0].passes(100.0));
    }
}
