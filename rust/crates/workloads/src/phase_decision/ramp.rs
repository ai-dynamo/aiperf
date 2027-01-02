// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase ramp and adaptive-scale controller decisions.
//!
//! Builds the phase-owned controllers that pace a phase's admission limits and
//! arrival rate: concurrency, prefill and request-rate ramps, rate series, and
//! the adaptive-scale assessment loop wrapping them. They decide when limits
//! and rates change; the engine binds them to a live phase.

use std::{cell::RefCell, rc::Rc};

use aiperf_core::clock::Clock;
use aiperf_core::protocol::protocol_dto::{PhaseSpec, RampSpec, RampStrategySpec};
use aiperf_core::rng::RngRoot;
use anyhow::{Result, anyhow, bail, ensure};

use crate::adaptive::{AdaptiveScale, SlotPool};
use crate::scheduled_phase::RampScheduledPhaseController;
use crate::timing::{
    RATE_RAMP_UPDATE_INTERVAL_NS, RampDriver, RampStrategy, RamperConfig, ScheduledPhaseController,
};

/// Push a session-concurrency ramp driver that paces `session_slots`' admission
/// limit from 1 up to the phase concurrency target. `admission_msg` names the
/// missing admission pool in the error (scheduled vs graph wording). Shared by the
/// scheduled and graph ramp controllers.
pub fn push_concurrency_ramp_driver(
    drivers: &mut Vec<RampDriver>,
    spec: &PhaseSpec,
    ramp: &RampSpec,
    clock: &Rc<dyn Clock>,
    session_slots: &Option<Rc<SlotPool>>,
    rng_root: RngRoot,
    admission_msg: &'static str,
) -> Result<()> {
    let target = spec
        .concurrency()
        .ok_or_else(|| anyhow!("concurrency_ramp requires a concurrency target"))?;
    let slots = session_slots
        .clone()
        .ok_or_else(|| anyhow!(admission_msg))?;
    let strategy = ramp_strategy(ramp, 1.0, target as f64, false, rng_root)?;
    drivers.push(RampDriver::new(clock.clone(), strategy, move |value| {
        slots.set_limit(value.round() as usize)
    }));
    Ok(())
}

/// Push a request-rate ramp driver that paces `intervals`' rate from a
/// duration-derived start value up to `target_rate`. Shared by the scheduled and
/// graph ramp controllers.
pub fn push_rate_ramp_driver(
    drivers: &mut Vec<RampDriver>,
    ramp: &RampSpec,
    clock: Rc<dyn Clock>,
    intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    target_rate: Option<f64>,
    rng_root: RngRoot,
) -> Result<()> {
    let target = target_rate.ok_or_else(|| anyhow!("rate_ramp requires a rate phase"))?;
    let duration_ns = crate::scheduling::time_units::seconds_to_u64_ns(ramp.duration)?;
    // Oracle `timing/phase/runner.py` rate ramp: the ramp starts one update
    // interval's worth of the target rate, so the override moves the start.
    let start = target * rate_ramp_update_interval_ns()? as f64 / duration_ns as f64;
    let strategy = ramp_strategy(ramp, start, target, true, rng_root)?;
    drivers.push(RampDriver::new_checked(clock, strategy, move |value| {
        intervals.borrow_mut().set_rate(value)?;
        Ok(())
    }));
    Ok(())
}

pub fn ramp_controller(
    spec: &PhaseSpec,
    clock: Rc<dyn Clock>,
    intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    session_slots: Option<Rc<SlotPool>>,
    prefill_slots: Option<Rc<SlotPool>>,
    rng_root: RngRoot,
) -> Result<Rc<dyn ScheduledPhaseController>> {
    let common = spec.common();
    let target_rate = spec
        .request_arrival()
        .and_then(|(_, target_rate, _)| target_rate);
    let mut drivers = Vec::new();
    if let Some(ramp) = &common.concurrency_ramp {
        push_concurrency_ramp_driver(
            &mut drivers,
            spec,
            ramp,
            &clock,
            &session_slots,
            rng_root,
            "concurrency_ramp requires session admission",
        )?;
    }
    if let Some(ramp) = &common.prefill_ramp {
        let target = common
            .prefill_concurrency
            .ok_or_else(|| anyhow!("prefill_ramp requires prefill_concurrency"))?;
        let slots = prefill_slots
            .clone()
            .ok_or_else(|| anyhow!("prefill_ramp requires prefill admission"))?;
        let strategy = ramp_strategy(ramp, 1.0, target as f64, false, rng_root)?;
        drivers.push(RampDriver::new(clock.clone(), strategy, move |value| {
            slots.set_limit(value.round() as usize)
        }));
    }
    if let Some(ramp) = &common.rate_ramp {
        push_rate_ramp_driver(
            &mut drivers,
            ramp,
            clock.clone(),
            intervals.clone(),
            target_rate,
            rng_root,
        )?;
    }
    compose_rate_controllers(spec, clock, intervals, drivers)
}

/// Compose the shared ramp and rate-series drivers for scheduled and graph phases.
pub fn compose_rate_controllers(
    spec: &PhaseSpec,
    clock: Rc<dyn Clock>,
    intervals: Rc<RefCell<Box<dyn crate::adaptive::IntervalGenerator>>>,
    drivers: Vec<RampDriver>,
) -> Result<Rc<dyn ScheduledPhaseController>> {
    let common = spec.common();
    let rate_series_controller: Option<Rc<dyn ScheduledPhaseController>> =
        if let Some(series) = common.rate_series.as_ref() {
            let start_delay_ns = common
                .rate_ramp
                .as_ref()
                .map(|r| crate::scheduling::time_units::seconds_to_u64_ns(r.duration))
                .transpose()?
                .unwrap_or(0);
            // Hosted lowering renders this error with `to_string()`, which shows
            // an anyhow context without its cause; keep the phase, the point and
            // the violated rule in one message.
            let name = &common.name;
            let schedule = crate::timing::rate_series::RateSeriesSchedule::new(
                series.points.iter().map(|p| (p.time_s, p.qps)),
            )
            .map_err(|error| anyhow!("phase '{name}' rate_series is invalid: {error:#}"))?;
            Some(Rc::new(
                crate::timing::rate_series::RateSeriesScheduledPhaseController::new(
                    crate::timing::rate_series::RateSeriesDriver::new(
                        clock.clone(),
                        schedule,
                        intervals,
                        start_delay_ns,
                    ),
                ),
            ) as Rc<dyn ScheduledPhaseController>)
        } else {
            None
        };
    match (drivers.is_empty(), rate_series_controller) {
        (true, None) => Ok(Rc::new(
            crate::scheduled_phase::NoopScheduledPhaseController,
        )),
        (false, None) => Ok(Rc::new(RampScheduledPhaseController::new(drivers))),
        (true, Some(series)) => Ok(series),
        (false, Some(series)) => Ok(Rc::new(CombinedScheduledPhaseController {
            ramp: RampScheduledPhaseController::new(drivers),
            series,
        })),
    }
}

struct CombinedScheduledPhaseController {
    ramp: RampScheduledPhaseController,
    series: Rc<dyn ScheduledPhaseController>,
}

impl ScheduledPhaseController for CombinedScheduledPhaseController {
    fn start(&self) -> Result<()> {
        self.ramp.start()?;
        self.series.start()
    }

    fn stop(&self) -> crate::timing::LocalPhaseFuture<Result<()>> {
        let series = self.series.clone();
        let ramp_stop = self.ramp.stop();
        Box::pin(async move {
            ramp_stop.await?;
            series.stop().await
        })
    }

    fn wait_until_stop(&self) -> crate::timing::LocalPhaseFuture<()> {
        let series = self.series.clone();
        let ramp_wait = self.ramp.wait_until_stop();
        Box::pin(async move {
            ramp_wait.await;
            series.wait_until_stop().await;
        })
    }
}

pub fn integer_adaptive_bound(value: f64, label: &str) -> Result<usize> {
    ensure!(
        value.is_finite() && value >= 1.0 && value.fract() == 0.0 && value < usize::MAX as f64,
        "adaptive {label} must be an integer in the usize range"
    );
    Ok(value as usize)
}

pub struct AdaptiveScheduledPhaseController {
    pub scale: Rc<AdaptiveScale>,
    pub delegate: Rc<dyn ScheduledPhaseController>,
    pub assessment: RefCell<Option<tokio::task::JoinHandle<()>>>,
}

impl AdaptiveScheduledPhaseController {
    pub fn new(scale: Rc<AdaptiveScale>, delegate: Rc<dyn ScheduledPhaseController>) -> Self {
        Self {
            scale,
            delegate,
            assessment: RefCell::new(None),
        }
    }
}

impl ScheduledPhaseController for AdaptiveScheduledPhaseController {
    fn start(&self) -> Result<()> {
        ensure!(
            self.assessment.borrow().is_none(),
            "adaptive phase controller was already started"
        );
        self.delegate.start()?;
        self.scale.start()?;
        let scale = self.scale.clone();
        *self.assessment.borrow_mut() = Some(tokio::task::spawn_local(scale.assessment_loop()));
        Ok(())
    }

    fn stop(&self) -> crate::timing::LocalPhaseFuture<Result<()>> {
        self.scale.deactivate();
        let assessment = self.assessment.borrow_mut().take();
        let scale = self.scale.clone();
        let delegate = self.delegate.clone();
        Box::pin(async move {
            let mut errors = Vec::new();
            if let Some(assessment) = assessment {
                assessment.abort();
                if let Err(error) = assessment.await
                    && !error.is_cancelled()
                {
                    errors.push(format!("adaptive assessment task: {error}"));
                }
            }
            if !scale.is_complete()
                && let Err(error) = scale.assess_once()
            {
                errors.push(format!("final adaptive assessment: {error}"));
                if let Err(failure) = scale.fail_assessment(&error.to_string()) {
                    errors.push(format!("failing final adaptive assessment: {failure}"));
                }
            }
            if let Err(error) = scale.complete_phase() {
                errors.push(format!("completing adaptive phase: {error}"));
            }
            if let Some(error) = scale.last_error() {
                errors.push(format!("adaptive assessment failed: {error}"));
            }
            if let Err(error) = delegate.stop().await {
                errors.push(format!("stopping delegated phase controller: {error:#}"));
            }
            if errors.is_empty() {
                Ok(())
            } else {
                bail!(errors.join("; "))
            }
        })
    }

    fn wait_until_stop(&self) -> crate::timing::LocalPhaseFuture<()> {
        let scale = self.scale.clone();
        Box::pin(async move { scale.wait_until_stop_sending().await })
    }
}

/// The continuous request-rate ramp cadence: the oracle's public
/// `AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL` override when set (hard-erroring
/// with the variable named), else [`RATE_RAMP_UPDATE_INTERVAL_NS`] — the
/// 100ms default matching the oracle (`RamperConfig.update_interval` fed from
/// `Environment.TIMING.RATE_RAMP_UPDATE_INTERVAL`).
fn rate_ramp_update_interval_ns() -> Result<u64> {
    Ok(crate::timing::rate_ramp_update_interval_override_ns()?
        .unwrap_or(RATE_RAMP_UPDATE_INTERVAL_NS))
}

pub fn ramp_strategy(
    ramp: &RampSpec,
    start: f64,
    target: f64,
    continuous: bool,
    rng_root: RngRoot,
) -> Result<Box<dyn RampStrategy>> {
    let mut config = RamperConfig::from_seconds(start, target, ramp.duration)?;
    if continuous {
        config = config.with_update_interval_ns(rate_ramp_update_interval_ns()?)?;
    }
    let curve = match ramp.strategy {
        RampStrategySpec::Linear => crate::timing::RampCurve::Linear,
        RampStrategySpec::Exponential => crate::timing::RampCurve::Exponential,
        RampStrategySpec::Poisson => crate::timing::RampCurve::Poisson,
    };
    Ok(crate::timing::ramp_strategy(curve, config, rng_root)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_rate_series_names_the_phase_and_keeps_the_point_rule() {
        let spec: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "constant",
            "name": "profiling",
            "exclude_from_results": false,
            "rate": 5.0,
            "rate_series": {"points": [
                {"time_s": 0.0, "qps": 2.0},
                {"time_s": 5.0, "qps": 0.0}
            ]}
        }))
        .expect("phase decodes");
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let intervals = Rc::new(RefCell::new(
            crate::adaptive::make_interval_generator(
                aiperf_core::protocol::protocol_dto::ArrivalPattern::Constant,
                Some(5.0),
                None,
                RngRoot::new(Some(0)),
            )
            .expect("constant generator"),
        ));
        let error = match compose_rate_controllers(&spec, clock, intervals, Vec::new()) {
            Ok(_) => panic!("an invalid rate series must not compose"),
            Err(error) => error,
        };
        // The plain display is what hosted lowering reports.
        let message = error.to_string();
        for expected in [
            "phase 'profiling' rate_series is invalid",
            "point 1",
            "qps must be greater than 0",
        ] {
            assert!(
                message.contains(expected),
                "missing {expected:?}: {message}"
            );
        }
    }
}
