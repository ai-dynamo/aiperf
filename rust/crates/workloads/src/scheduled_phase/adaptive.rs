// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral adaptive phase policy and scheduled runtime extension.

use std::{cell::RefCell, path::Path, rc::Rc};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::{RequestObserver, TurnRecordProcessor};
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::protocol::protocol_dto::{
    AdaptiveControlVariableSpec, AdaptiveStepPolicySpec, PhaseSpec,
};
use anyhow::{Result, anyhow, ensure};
use async_trait::async_trait;

use crate::adaptive::{
    AdaptiveControlVariable, AdaptiveRunConfig, AdaptiveStepConfig, AdaptiveTerminalRecordSource,
    CorrelationContext, LiveWindows, SharedWindowSampler, SlaFilter, SlotPool, UserTarget,
    positive_seconds_to_ns,
};
use crate::phase_decision::ramp::AdaptiveScheduledPhaseController;
use crate::scheduled_phase::runtime::{ScheduledRuntimeExtension, ScheduledRuntimeExtensionParts};
use crate::scheduling::adaptive::build_adaptive_with_origins;
use crate::scheduling::scheduled::IssuanceGate;
use crate::timing::ScheduledPhaseController;

/// Native or hosted live-window publication, injected without a concrete backend owner.
pub type AdaptiveLiveWindowsFactory = Rc<dyn Fn(&AdaptiveRunConfig) -> LiveWindows>;

/// Feed terminal worker records into the adaptive sampler on the online path.
pub struct AdaptiveSamplerRecordProcessor {
    /// Terminal-record source owning worker-local adaptive sampling facts.
    pub source: Rc<dyn AdaptiveTerminalRecordSource>,
    /// Window sampler fed once per terminal record.
    pub sampler: SharedWindowSampler,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for AdaptiveSamplerRecordProcessor {
    fn on_issue(&self, credit: &IssuedCredit) {
        self.source.on_adaptive_issue(credit);
    }

    async fn process(&self, credit: &IssuedCredit, outcome: &TurnDispatchOutcome) -> Result<()> {
        if let Some((started_ns, sample)) = self.source.take_terminal_sample(credit, outcome) {
            self.sampler
                .borrow_mut()
                .on_sample(started_ns, outcome.terminal, sample);
        }
        Ok(())
    }
}

/// Compose the adaptive runtime extension over the caller's phase and live owners.
#[allow(clippy::too_many_arguments)]
pub fn adaptive_runtime_extension(
    phase: &PhaseSpec,
    benchmark_id: &str,
    artifact_dir: &Path,
    phase_index: Option<usize>,
    profiling_index: Option<usize>,
    run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    session_slots: Option<Rc<SlotPool>>,
    prefill_slots: Option<Rc<SlotPool>>,
    user_target: Option<Rc<dyn UserTarget>>,
    record_source: Option<Rc<dyn AdaptiveTerminalRecordSource>>,
    live: Option<AdaptiveLiveWindowsFactory>,
) -> Result<Option<Rc<AdaptiveRuntimeExtension>>> {
    let Some(mut config) = adaptive_run_config(
        phase,
        benchmark_id,
        artifact_dir,
        phase_index,
        profiling_index,
    )?
    else {
        return Ok(None);
    };
    // Adaptive event/window stamps use raw Clock coordinates, not the
    // transport observer's run-relative origin. Retain the captured pair.
    if let Some(anchor) = run_utc_anchor {
        config.correlation.runtime_origin_ns = Some(anchor.monotonic_ns);
        config.correlation.wall_clock_origin_ns = Some(anchor.utc_ns);
    }
    match config.control_variable {
        AdaptiveControlVariable::Concurrency => {
            ensure!(
                session_slots.is_some(),
                "adaptive concurrency requires session admission"
            );
            ensure!(
                phase.common().concurrency_ramp.is_none(),
                "adaptive concurrency cannot be combined with concurrency_ramp"
            );
        }
        AdaptiveControlVariable::PrefillConcurrency => {
            ensure!(
                !matches!(phase, PhaseSpec::UserCentric { .. }),
                "adaptive prefill control is not exposed on user_centric phases"
            );
            ensure!(
                prefill_slots.is_some(),
                "adaptive prefill_concurrency requires prefill admission"
            );
            ensure!(
                phase.common().prefill_ramp.is_none(),
                "adaptive prefill_concurrency cannot be combined with prefill_ramp"
            );
            let session_target = phase.concurrency().ok_or_else(|| {
                anyhow!("adaptive prefill_concurrency requires a session concurrency cap")
            })?;
            ensure!(
                config.maximum <= session_target as f64,
                "adaptive prefill_concurrency maximum must be <= concurrency"
            );
        }
        AdaptiveControlVariable::RequestRate => {
            ensure!(
                matches!(
                    phase,
                    PhaseSpec::Poisson { .. }
                        | PhaseSpec::NeymanScott { .. }
                        | PhaseSpec::BartlettLewis { .. }
                        | PhaseSpec::Cox { .. }
                        | PhaseSpec::Gamma { .. }
                        | PhaseSpec::Constant { .. }
                ),
                "adaptive request_rate requires a rate-controlled phase"
            );
            ensure!(
                phase.common().rate_ramp.is_none() && phase.common().rate_series.is_none(),
                "adaptive request_rate cannot be combined with rate_ramp or rate_series"
            );
        }
        AdaptiveControlVariable::Users => {
            ensure!(
                matches!(phase, PhaseSpec::UserCentric { .. }) && user_target.is_some(),
                "adaptive users requires a user_centric phase"
            );
        }
    }
    Ok(Some(Rc::new(AdaptiveRuntimeExtension {
        config,
        intervals,
        session_slots,
        prefill_slots,
        user_target,
        session_target: phase.concurrency(),
        prefill_target: phase.common().prefill_concurrency,
        record_source,
        live,
    })))
}

pub fn adaptive_run_config(
    phase: &PhaseSpec,
    benchmark_id: &str,
    artifact_dir: &Path,
    phase_index: Option<usize>,
    profiling_index: Option<usize>,
) -> Result<Option<AdaptiveRunConfig>> {
    let Some(spec) = phase.common().adaptive_scale.as_ref() else {
        return Ok(None);
    };
    ensure!(
        !phase.common().exclude_from_results,
        "adaptive_scale is supported only on profiling phases"
    );
    ensure!(
        phase.common().duration.is_some(),
        "adaptive_scale requires a phase duration"
    );
    ensure!(
        !matches!(
            phase,
            PhaseSpec::FixedSchedule { .. }
                | PhaseSpec::AgenticReplay { .. }
                | PhaseSpec::SourcePaced { .. }
        ),
        "adaptive_scale is not defined for fixed_schedule, agentic_replay or source_paced phases"
    );
    let control_variable = match spec.control_variable {
        AdaptiveControlVariableSpec::Concurrency => AdaptiveControlVariable::Concurrency,
        AdaptiveControlVariableSpec::PrefillConcurrency => {
            AdaptiveControlVariable::PrefillConcurrency
        }
        AdaptiveControlVariableSpec::RequestRate => AdaptiveControlVariable::RequestRate,
        AdaptiveControlVariableSpec::Users => AdaptiveControlVariable::Users,
    };
    let step = match spec.step_policy {
        AdaptiveStepPolicySpec::SlaMargin => AdaptiveStepConfig::SlaMargin {
            base_step: spec.base_step,
            max_step_multiplier: spec.max_step_multiplier,
        },
        AdaptiveStepPolicySpec::FixedPercentStep => AdaptiveStepConfig::FixedPercent {
            percent: spec.step_percent,
        },
    };
    let sla_filters = spec
        .sla_filters
        .iter()
        .map(|filter| {
            SlaFilter::new(
                filter.metric_tag.clone(),
                filter.stat.parse()?,
                filter.op.parse()?,
                filter.threshold,
            )
            .map_err(Into::into)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(AdaptiveRunConfig {
        control_variable,
        minimum: spec.minimum_as_f64().map_err(anyhow::Error::msg)?,
        maximum: spec.maximum_as_f64().map_err(anyhow::Error::msg)?,
        assessment_period_ns: positive_seconds_to_ns(
            spec.assessment_period_seconds,
            "adaptive assessment period",
        )?,
        sustain_duration_ns: positive_seconds_to_ns(
            spec.sustain_duration_seconds,
            "adaptive sustain duration",
        )?,
        min_completed_requests: spec.min_completed_requests,
        sla_filters,
        step,
        artifact_dir: aiperf_core::model::metrics::phase_export_dir(
            artifact_dir,
            &phase.common().name,
        )?,
        correlation: CorrelationContext {
            run_id: Some(benchmark_id.to_string()),
            phase_id: phase.common().name.clone(),
            phase_name: Some(phase.common().name.clone()),
            phase_index,
            profiling_index,
            phase_kind: Some(match phase.common().semantic_role() {
                aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup => "warmup".to_string(),
                aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Profiling => {
                    "profiling".to_string()
                }
            }),
            ..CorrelationContext::default()
        },
    }))
}

pub struct AdaptiveRuntimeExtension {
    pub config: AdaptiveRunConfig,
    pub intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    pub session_slots: Option<Rc<SlotPool>>,
    pub prefill_slots: Option<Rc<SlotPool>>,
    pub user_target: Option<Rc<dyn UserTarget>>,
    pub session_target: Option<usize>,
    pub prefill_target: Option<usize>,
    /// Worker-record source feeding the sampler on the online path. `None` for
    /// dispatchers that feed the callback observer directly (offline), which
    /// keeps the sampler from being double-fed.
    pub record_source: Option<Rc<dyn AdaptiveTerminalRecordSource>>,
    /// Live `adaptive_window` publication, when the run streams events.
    pub live: Option<AdaptiveLiveWindowsFactory>,
}

impl ScheduledRuntimeExtension for AdaptiveRuntimeExtension {
    fn build(
        &self,
        clock: Rc<dyn Clock>,
        observer_origin_ns: i64,
        phase_start_ns: i64,
        delegate: Rc<dyn RequestObserver>,
        controller: Rc<dyn ScheduledPhaseController>,
    ) -> Result<ScheduledRuntimeExtensionParts> {
        if self.config.control_variable != AdaptiveControlVariable::Concurrency
            && let (Some(slots), Some(target)) = (&self.session_slots, self.session_target)
        {
            slots.set_limit(target);
        }
        if self.config.control_variable != AdaptiveControlVariable::PrefillConcurrency
            && let (Some(slots), Some(target)) = (&self.prefill_slots, self.prefill_target)
        {
            slots.set_limit(target);
        }
        let built = build_adaptive_with_origins(
            self.config.clone(),
            clock,
            observer_origin_ns,
            phase_start_ns,
            delegate.clone(),
            self.intervals.clone(),
            self.session_slots.clone(),
            self.prefill_slots.clone(),
            self.user_target.clone(),
        )?;
        if let Some(live) = &self.live {
            built.scale.set_live_windows(live(&self.config));
        }
        let gate: Rc<dyn IssuanceGate> = built.scale.clone();
        // On the online path the dispatcher records token/usage/terminal facts
        // worker-locally and discards the callback observer's token feed, so the
        // sampler must be fed each completed turn's finished record explicitly,
        // exactly as the graph phase runtime does. Offline supplies no source and
        // keeps the callback-observer feed built into `built.observer`.
        let record_processors: Vec<Rc<dyn TurnRecordProcessor>> =
            if let Some(source) = self.record_source.clone() {
                vec![Rc::new(AdaptiveSamplerRecordProcessor {
                    source,
                    sampler: built.scale.sampler().clone(),
                })]
            } else {
                Vec::new()
            };
        #[cfg(any(test, feature = "test-util"))]
        let sampler_witness = Some(built.scale.sampler().clone());
        let controller: Rc<dyn ScheduledPhaseController> = Rc::new(
            AdaptiveScheduledPhaseController::new(built.scale, controller),
        );
        Ok(ScheduledRuntimeExtensionParts {
            #[cfg(any(test, feature = "test-util"))]
            sampler_witness,
            // Online terminal records own the sampler feed, including scheduler
            // synthesized failures/cancellations. Never also feed callback terminals.
            observer: if self.record_source.is_some() {
                delegate
            } else {
                built.observer
            },
            issuance_gate: Some(gate),
            controller,
            record_processors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::{ClockAnchorError, UtcMonotonicAnchor};

    /// A raw runtime timeline that cannot sample UTC or start a timer.
    /// This fixture only constructs, starts and completes a scale synchronously;
    /// entering a reactor or the asynchronous assessment loop is an error.
    struct FixedClock {
        now_ns: i64,
        is_virtual: bool,
    }

    impl Clock for FixedClock {
        fn now_ns(&self) -> i64 {
            self.now_ns
        }

        fn is_virtual(&self) -> bool {
            self.is_virtual
        }

        fn sleep(
            self: Rc<Self>,
            _: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            panic!("composition must not sleep")
        }

        fn capture_utc_anchor(
            &self,
            _: Option<i64>,
            _: i64,
        ) -> std::result::Result<UtcMonotonicAnchor, ClockAnchorError> {
            panic!("adaptive construction must not recapture UTC")
        }

        fn drive(
            self: Rc<Self>,
            _: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            panic!("composition must not drive a reactor")
        }
    }

    #[test]
    fn scheduled_phases_reuse_the_run_anchor_and_preserve_absent_or_virtual_utc() {
        let anchor = UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 5_000_000, 2).unwrap();
        for (is_virtual, supplied_anchor) in
            [(false, Some(anchor)), (false, None), (true, Some(anchor))]
        {
            let directory = tempfile::tempdir().unwrap();
            for (index, now_ns) in [(0, 9_000_000), (3, 29_000_000)] {
                let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
                    "type": "concurrency", "name": format!("profiling-{index}"),
                    "exclude_from_results": false, "duration": 3.0, "concurrency": 2,
                    "adaptive_scale": {
                        "control_variable": "concurrency", "minimum": 1.0, "maximum": 2.0,
                        "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                        "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                        "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
                        "step_percent": 10.0,
                        "sla_filters": [{"metric_tag": "request_latency", "stat": "p95",
                            "op": "le", "threshold": 100.0}]
                    }
                }))
                .unwrap();
                let intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>> =
                    Rc::new(RefCell::new(Box::new(
                        crate::adaptive::intervals::Constant::new(1.0).unwrap(),
                    )));
                let slots = Rc::new(SlotPool::new(2));
                let extension = adaptive_runtime_extension(
                    &phase,
                    "anchor-run",
                    directory.path(),
                    Some(index),
                    Some(index),
                    supplied_anchor,
                    intervals.clone(),
                    Some(slots.clone()),
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap()
                .unwrap();
                let correlation = &extension.config.correlation;
                assert_eq!(
                    correlation.runtime_origin_ns,
                    supplied_anchor.map(|a| a.monotonic_ns)
                );
                assert_eq!(
                    correlation.wall_clock_origin_ns,
                    supplied_anchor.map(|a| a.utc_ns)
                );
                let clock: Rc<dyn Clock> = Rc::new(FixedClock { now_ns, is_virtual });
                let actuator =
                    crate::scheduling::actuator::ActuatorRegistry::with_builtin_actuators()
                        .unwrap()
                        .build(
                            "concurrency",
                            crate::adaptive::ActuatorBuildContext {
                                minimum: 1.0,
                                maximum: 2.0,
                                clock: clock.clone(),
                                intervals,
                                session_slots: Some(slots),
                                prefill_slots: None,
                                user_target: None,
                            },
                        )
                        .unwrap();
                let sampler: SharedWindowSampler = Rc::new(RefCell::new(Box::new(
                    crate::adaptive::TumblingWindowSampler::new(now_ns),
                )));
                let scale = crate::adaptive::build_adaptive_scale(
                    extension.config.clone(),
                    clock,
                    actuator,
                    sampler,
                )
                .unwrap();
                scale.start().unwrap();
                scale.complete_phase().unwrap();
                drop(scale);
                let raw = std::fs::read_to_string(
                    extension
                        .config
                        .artifact_dir
                        .join("adaptive_scale_events.jsonl"),
                )
                .unwrap();
                let events: Vec<serde_json::Value> = raw
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
                assert!(!events.is_empty());
                let has_utc = !is_virtual && supplied_anchor.is_some();
                let expected = if has_utc {
                    anchor.utc_ns_at(now_ns).unwrap()
                } else {
                    now_ns
                };
                for event in events {
                    assert_eq!(event["timestamp_ns"].as_i64(), Some(expected));
                    assert_eq!(event["timestamp_utc"].is_string(), has_utc);
                    assert_eq!(event["phase_index"].as_u64(), Some(index as u64));
                }
            }
        }
    }
}
