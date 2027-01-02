// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-supplied adaptive-scale measurement windows.

/// A window's SLA verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every SLA passed.
    Pass,
    /// An SLA failed.
    Fail,
    /// Too few completions to judge.
    Inconclusive,
}

/// The adaptive controller's stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerPhase {
    /// Stepping the control value up until an SLA fails.
    Discover,
    /// Holding the last passing value.
    Sustain,
    /// Done.
    Complete,
}

/// How the adaptive phase ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Boundary found and sustained.
    Completed,
    /// The maximum passed without saturation.
    Incomplete,
    /// No sustainable value.
    Failed,
}

/// One SLA's window observation.
#[derive(Clone, Debug, PartialEq)]
pub struct SlaObservation {
    /// Stable key.
    pub key: String,
    /// Metric tag (`request_latency`).
    pub metric: String,
    /// Statistic (`p95`).
    pub stat: String,
    /// Whether the threshold is an upper bound (`le`/`lt`).
    pub is_upper_bound: bool,
    /// Whether equality fails (`lt`/`gt`).
    pub is_strict: bool,
    /// Threshold in the metric's unit.
    pub threshold: f64,
    /// Observed value, when the window had one.
    pub observed: Option<f64>,
}

impl SlaObservation {
    /// `request_latency p95 ≤ 100`.
    #[must_use]
    pub fn label(&self) -> String {
        let op = match (self.is_upper_bound, self.is_strict) {
            (true, true) => "<",
            (true, false) => "≤",
            (false, true) => ">",
            (false, false) => "≥",
        };
        format!(
            "{} {} {op} {}",
            self.metric,
            self.stat,
            crate::tui::format::grouped(self.threshold, threshold_decimals(self.threshold))
        )
    }

    /// A compact column name (`TTFT p95`, `Latency p95`).
    #[must_use]
    pub fn short_label(&self) -> String {
        let metric = match self.metric.as_str() {
            "request_latency" => "Latency",
            "time_to_first_token" | "ttft" => "TTFT",
            "inter_token_latency" | "itl" => "ITL",
            "output_token_throughput" => "Output tok/s",
            "request_throughput" => "req/s",
            "error_rate" => "Error %",
            other => other,
        };
        format!("{metric} {}", self.stat)
    }

    /// Whether `observed` meets this SLA, as the controller judges it.
    #[must_use]
    pub fn passes(&self, observed: f64) -> bool {
        match (self.is_upper_bound, self.is_strict) {
            (true, true) => observed < self.threshold,
            (true, false) => observed <= self.threshold,
            (false, true) => observed > self.threshold,
            (false, false) => observed >= self.threshold,
        }
    }

    /// Headroom to the threshold as a fraction of it (negative when violated).
    #[must_use]
    pub fn margin(&self) -> Option<f64> {
        let observed = self.observed?;
        if self.threshold == 0.0 {
            return None;
        }
        let margin = if self.is_upper_bound {
            self.threshold - observed
        } else {
            observed - self.threshold
        };
        Some(margin / self.threshold.abs())
    }
}

/// Decimals that show a threshold without noise (`100`, `0.1`, `2.5`).
fn threshold_decimals(value: f64) -> usize {
    (0..4)
        .find(|d| {
            let scale = 10f64.powi(*d);
            ((value * scale).round() - value * scale).abs() < 1e-9
        })
        .map_or(4, |d| usize::try_from(d).unwrap_or(4))
}

/// One completed measurement window.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasurementWindow {
    /// Benchmark phase name.
    pub phase_name: String,
    /// Window number within the phase.
    pub iteration: u64,
    /// Controller stage.
    pub controller_phase: ControllerPhase,
    /// Seconds from the phase's first window start to this window's end.
    pub elapsed_s: f64,
    /// Window length in seconds.
    pub duration_s: f64,
    /// Control variable (`concurrency`).
    pub control_variable: String,
    /// The value measured.
    pub control_value: f64,
    /// The next window's value, when it changed.
    pub next_control_value: Option<f64>,
    /// Verdict.
    pub verdict: Verdict,
    /// Why a window did not pass (`sla_miss`, `insufficient_samples`, ...).
    pub rejection_reason: Option<String>,
    /// Every SLA's observation.
    pub slas: Vec<SlaObservation>,
    /// The tightest SLA's key.
    pub binding_sla: Option<String>,
    /// Successful requests.
    pub completed: u64,
    /// Failed requests.
    pub errors: u64,
    /// Cancelled requests.
    pub cancelled: u64,
    /// Completed requests per second, when measured.
    pub throughput_rps: Option<f64>,
    /// Request latency p95 (ms).
    pub latency_p95_ms: Option<f64>,
    /// TTFT p95 (ms).
    pub ttft_p95_ms: Option<f64>,
    /// ITL p95 (ms).
    pub itl_p95_ms: Option<f64>,
    /// Last passing control value so far.
    pub last_passing_value: Option<f64>,
    /// First failing control value so far.
    pub first_failing_value: Option<f64>,
    /// Set on the window that ended the phase, with its reason.
    pub outcome: Option<(Outcome, String)>,
}
