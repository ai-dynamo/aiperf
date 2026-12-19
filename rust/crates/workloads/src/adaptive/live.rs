// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live publication of completed measurement windows as protocol-v2
//! `adaptive_window` payloads, for hosts that plot a same-run adaptive phase.

use std::rc::Rc;

use aiperf_core::protocol::runner_v2::event::{
    AdaptiveControllerPhaseV2, AdaptiveOutcomeV2, AdaptiveSlaOpV2, AdaptiveSlaV2,
    AdaptiveVerdictV2, AdaptiveWindowV2, RunEventKindV2,
};

use crate::adaptive::artifacts::{AdaptiveCandidate, CorrelationContext};
use crate::adaptive::controller::{AssessmentOutcome, ControllerEventKind, ControllerPhase};
use crate::adaptive::sla::{DefaultSlaEvaluator, SlaEvaluator, SlaFilter, SlaOp};

/// Where completed windows go. The publisher stamps `sequence` and
/// `benchmark_id`; the payload carries zero and an empty id.
pub type LiveWindowSink = Rc<dyn Fn(AdaptiveWindowV2)>;

/// A live-window subscription for one adaptive phase.
#[derive(Clone)]
pub struct LiveWindows {
    /// Receives each window.
    pub sink: LiveWindowSink,
    /// Control variable name (`concurrency`, ...).
    pub control_variable: &'static str,
    /// The phase's SLA filters, for thresholds next to observed values.
    pub sla_filters: Vec<SlaFilter>,
}

impl std::fmt::Debug for LiveWindows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveWindows")
            .field("control_variable", &self.control_variable)
            .field("sla_filters", &self.sla_filters)
            .finish_non_exhaustive()
    }
}

const fn phase(phase: ControllerPhase) -> AdaptiveControllerPhaseV2 {
    match phase {
        ControllerPhase::Discover => AdaptiveControllerPhaseV2::Discover,
        ControllerPhase::Sustain => AdaptiveControllerPhaseV2::Sustain,
        ControllerPhase::Complete => AdaptiveControllerPhaseV2::Complete,
    }
}

/// Finite values only: the wire carries absent rather than NaN.
fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// The `adaptive_window` payload for one assessed window, or `None` when the
/// outcome assessed no window or the window's control value is not finite (the
/// control value identifies the window, so it is never fabricated).
pub(crate) fn window_payload(
    live: &LiveWindows,
    outcome: &AssessmentOutcome,
    candidate: &AdaptiveCandidate,
    correlation: &CorrelationContext,
    first_window_start_ns: i64,
    runtime_window: std::ops::Range<i64>,
) -> Option<AdaptiveWindowV2> {
    let window = outcome
        .events
        .iter()
        .find(|event| event.kind == ControllerEventKind::AdaptiveWindow)?;
    // A step up/down, or the step back to the boundary on entering sustain.
    let decision = outcome
        .events
        .iter()
        .filter(|event| {
            matches!(
                event.kind,
                ControllerEventKind::AdaptiveDecision | ControllerEventKind::SustainStarted
            )
        })
        .find(|event| event.control_after != event.control_before);
    let terminal = outcome.events.iter().find_map(|event| {
        let outcome = match event.kind {
            ControllerEventKind::AdaptiveComplete => AdaptiveOutcomeV2::Completed,
            ControllerEventKind::AdaptiveIncomplete => AdaptiveOutcomeV2::Incomplete,
            ControllerEventKind::AdaptiveFailed => AdaptiveOutcomeV2::Failed,
            _ => return None,
        };
        Some((outcome, event.reason.clone()))
    });
    let last = outcome.events.last().unwrap_or(window);
    let evaluator = DefaultSlaEvaluator;
    let slas = live
        .sla_filters
        .iter()
        .map(|filter| {
            let key = evaluator.key(filter);
            AdaptiveSlaV2 {
                observed: window.sla_values.get(&key).copied().and_then(finite),
                key,
                metric: filter.metric_tag.clone(),
                stat: filter.stat.to_string(),
                op: match filter.op {
                    SlaOp::Lt => AdaptiveSlaOpV2::Lt,
                    SlaOp::Le => AdaptiveSlaOpV2::Le,
                    SlaOp::Gt => AdaptiveSlaOpV2::Gt,
                    SlaOp::Ge => AdaptiveSlaOpV2::Ge,
                },
                threshold: filter.threshold,
            }
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let elapsed_s = (runtime_window.end - first_window_start_ns).max(0) as f64 / 1e9;
    // A window without successes has no latency, not a zero latency.
    let latency = |value: f64| {
        (candidate.success_count > 0)
            .then(|| finite(value))
            .flatten()
    };
    Some(AdaptiveWindowV2 {
        protocol_version: 2,
        event: RunEventKindV2::AdaptiveWindow,
        sequence: 0,
        benchmark_id: String::new(),
        phase_index: correlation
            .phase_index
            .and_then(|index| u32::try_from(index).ok()),
        phase_name: correlation
            .phase_name
            .clone()
            .unwrap_or_else(|| correlation.phase_id.clone()),
        iteration: outcome.adaptive_iteration,
        controller_phase: phase(window.phase),
        window_start_ns: runtime_window.start,
        window_end_ns: runtime_window.end,
        elapsed_s,
        control_variable: live.control_variable.to_owned(),
        // The control value is the window's identity, not an optional
        // measurement, so a non-finite one yields no live row at all rather
        // than a fabricated number. Supported actuators keep it finite, and the
        // persisted candidate is unaffected.
        control_value: finite(candidate.candidate_value)?,
        next_control_value: decision.and_then(|event| finite(event.control_after)),
        verdict: match window.passed {
            Some(true) => AdaptiveVerdictV2::Pass,
            Some(false) => AdaptiveVerdictV2::Fail,
            None => AdaptiveVerdictV2::Inconclusive,
        },
        rejection_reason: candidate.rejection_reason.map(str::to_owned),
        slas,
        binding_sla: window.binding_sla.clone(),
        completed: u64::try_from(candidate.success_count).unwrap_or(u64::MAX),
        errors: u64::try_from(candidate.error_count).unwrap_or(u64::MAX),
        cancelled: u64::try_from(candidate.cancelled).unwrap_or(u64::MAX),
        throughput_rps: finite(candidate.throughput_rps),
        latency_p50_ms: latency(candidate.latency_p50_ms),
        latency_p95_ms: latency(candidate.latency_p95_ms),
        latency_p99_ms: latency(candidate.latency_p99_ms),
        ttft_p95_ms: latency(candidate.ttft_p95_ms),
        itl_p95_ms: latency(candidate.itl_p95_ms),
        last_passing_value: last.last_passing_value.and_then(finite),
        first_failing_value: last.first_failing_value.and_then(finite),
        outcome: terminal.as_ref().map(|(outcome, _)| *outcome),
        outcome_reason: terminal.map(|(_, reason)| reason),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::actuator::ControlSnapshot;
    use crate::adaptive::controller::ControllerEvent;
    use crate::adaptive::sla::SlaValues;

    fn candidate() -> AdaptiveCandidate {
        AdaptiveCandidate {
            adaptive_iteration: 0,
            candidate_value: 1.0,
            control_value: 1.0,
            start_ts: None,
            end_ts: None,
            start_ns: 0,
            end_ns: 1_000_000_000,
            duration_s: 1.0,
            request_count: 1,
            error_count: 0,
            cancelled: 0,
            success_count: 1,
            success_rate: 1.0,
            throughput_rps: 1.0,
            latency_p50_ms: 1.0,
            latency_p95_ms: 1.0,
            latency_p99_ms: 1.0,
            ttft_p50_ms: 1.0,
            ttft_p95_ms: 1.0,
            ttft_p99_ms: 1.0,
            itl_p50_ms: 1.0,
            itl_p95_ms: 1.0,
            itl_p99_ms: 1.0,
            accepted: true,
            rejection_reason: None,
            latency_avg_ms: 1.0,
        }
    }

    fn event(kind: ControllerEventKind) -> ControllerEvent {
        ControllerEvent {
            kind,
            phase: ControllerPhase::Discover,
            reason: "test window".to_owned(),
            sla_value: None,
            sla_values: SlaValues::new(),
            binding_sla: None,
            throughput: 1.0,
            sample_count: 1,
            error_count: 0,
            cancelled_count: 0,
            control_before: 1.0,
            control_after: 1.0,
            control_snapshot: ControlSnapshot {
                target_value: 1.0,
                actual_value: 1.0,
                active_users: None,
                retiring_users: None,
                cancelled: None,
            },
            boundary_value: None,
            last_passing_value: None,
            first_failing_value: None,
            passed: Some(true),
            step_size: None,
        }
    }

    fn live() -> LiveWindows {
        LiveWindows {
            sink: Rc::new(|_| {}),
            control_variable: "concurrency",
            sla_filters: Vec::new(),
        }
    }

    #[test]
    fn live_bounds_use_runtime_not_the_persisted_wall_epoch() {
        let outcome = AssessmentOutcome {
            adaptive_iteration: 0,
            events: vec![event(ControllerEventKind::AdaptiveWindow)],
            candidate: None,
            stop_sending: false,
        };
        let mut persisted = candidate();
        persisted.start_ns = 1_700_000_000_000_000_123;
        persisted.end_ns = persisted.start_ns + 1_000_000_000;
        let payload = window_payload(
            &live(),
            &outcome,
            &persisted,
            &CorrelationContext::default(),
            123,
            1_000_000_123..2_000_000_123,
        )
        .unwrap();
        assert_eq!(payload.window_start_ns, 1_000_000_123);
        assert_eq!(payload.window_end_ns, 2_000_000_123);
        assert_eq!(payload.elapsed_s, 2.0);
    }

    #[test]
    fn non_finite_required_control_value_drops_the_window() {
        let outcome = AssessmentOutcome {
            adaptive_iteration: 0,
            events: vec![event(ControllerEventKind::AdaptiveWindow)],
            candidate: None,
            stop_sending: false,
        };
        let mut candidate = candidate();
        candidate.candidate_value = f64::NAN;

        assert!(
            window_payload(
                &live(),
                &outcome,
                &candidate,
                &CorrelationContext::default(),
                0,
                0..1_000_000_000,
            )
            .is_none()
        );
    }

    #[test]
    fn non_finite_optional_control_values_are_absent() {
        let mut decision = event(ControllerEventKind::AdaptiveDecision);
        decision.control_after = f64::INFINITY;
        decision.last_passing_value = Some(f64::NAN);
        decision.first_failing_value = Some(f64::INFINITY);
        let outcome = AssessmentOutcome {
            adaptive_iteration: 0,
            events: vec![event(ControllerEventKind::AdaptiveWindow), decision],
            candidate: None,
            stop_sending: false,
        };

        let payload = window_payload(
            &live(),
            &outcome,
            &candidate(),
            &CorrelationContext::default(),
            0,
            0..1_000_000_000,
        )
        .expect("a finite required control value retains the window");
        assert_eq!(payload.control_value, 1.0);
        assert_eq!(payload.next_control_value, None);
        assert_eq!(payload.last_passing_value, None);
        assert_eq!(payload.first_failing_value, None);
    }
}
