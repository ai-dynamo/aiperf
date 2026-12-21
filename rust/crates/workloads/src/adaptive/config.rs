// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive configuration types and scale construction.
//!
//! These are the transport-neutral configuration vocabulary and the shared
//! controller runtime builder. Actuator construction (which requires
//! `crate::timing`) stays in `aiperf-engine`.

use std::path::PathBuf;
use std::rc::Rc;
use std::str::FromStr;

use anyhow::{Context, Result, bail};

use crate::adaptive::{
    AdaptiveScale, AdaptiveScaleOptions, ControlActuator, CorrelationContext, DefaultSlaEvaluator,
    FileArtifactSink, FixedPercentStep, RampUntilFailController, RampUntilFailOptions,
    SharedArtifactSink, SharedWindowSampler, SlaFilter, SlaMarginStep, SlaOp, SlaStat, StepPolicy,
};

/// Adaptive control variable selected by the CLI/config layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdaptiveControlVariable {
    /// Concurrent single-turn sessions.
    Concurrency,
    /// Requests awaiting first token.
    PrefillConcurrency,
    /// Mean request issue rate.
    RequestRate,
    /// Active target for a user-centric workload.
    Users,
}

impl FromStr for AdaptiveControlVariable {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "concurrency" => Ok(Self::Concurrency),
            "prefill_concurrency" | "prefill-concurrency" => Ok(Self::PrefillConcurrency),
            "request_rate" | "request-rate" => Ok(Self::RequestRate),
            "users" => Ok(Self::Users),
            other => bail!(
                "unknown adaptive control variable {other:?} (expected concurrency|prefill_concurrency|request_rate|users)"
            ),
        }
    }
}

/// Adaptive step-policy configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AdaptiveStepConfig {
    /// Tightest-SLA-margin-scaled increments.
    SlaMargin {
        /// Minimum increment.
        base_step: usize,
        /// Maximum base-step multiplier.
        max_step_multiplier: usize,
    },
    /// A fixed percentage of the current value.
    FixedPercent {
        /// Positive percentage.
        percent: f64,
    },
}

/// Fully lowered adaptive settings for one online phase.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveRunConfig {
    /// Controlled load variable.
    pub control_variable: AdaptiveControlVariable,
    /// Inclusive minimum control value.
    pub minimum: f64,
    /// Inclusive maximum control value.
    pub maximum: f64,
    /// Assessment window period in nanoseconds.
    pub assessment_period_ns: i64,
    /// Sustain hold duration in nanoseconds.
    pub sustain_duration_ns: i64,
    /// Minimum successful completions for a conclusive window.
    pub min_completed_requests: usize,
    /// Conjunctive SLA filters.
    pub sla_filters: Vec<SlaFilter>,
    /// Ramp step policy.
    pub step: AdaptiveStepConfig,
    /// Directory receiving schema-v2 event and summary artifacts.
    pub artifact_dir: PathBuf,
    /// Run/phase correlation fields.
    pub correlation: CorrelationContext,
}

/// Parse `metric:stat:op:threshold` into a validated SLA filter.
pub fn parse_sla_filter(value: &str) -> Result<SlaFilter> {
    let parts: Vec<&str> = value.split(':').collect();
    if parts.len() != 4 {
        bail!("adaptive SLA must be metric:stat:op:threshold, got {value:?}");
    }
    let stat = parts[1].parse::<SlaStat>().map_err(anyhow::Error::new)?;
    let op = parts[2].parse::<SlaOp>().map_err(anyhow::Error::new)?;
    let threshold = parts[3]
        .parse::<f64>()
        .with_context(|| format!("invalid adaptive SLA threshold in {value:?}"))?;
    SlaFilter::new(parts[0], stat, op, threshold).map_err(anyhow::Error::new)
}

/// Convert positive seconds to a bounded integer-nanosecond duration.
pub fn positive_seconds_to_ns(value: f64, flag: &str) -> Result<i64> {
    if !value.is_finite() || value <= 0.0 {
        bail!("{flag} must be positive and finite, got {value}");
    }
    let nanoseconds = value * 1_000_000_000.0;
    if nanoseconds >= i64::MAX as f64 {
        bail!("{flag} is outside the i64 nanosecond range");
    }
    let nanoseconds = nanoseconds.round_ties_even() as i64;
    if nanoseconds == 0 {
        bail!("{flag} is below one nanosecond after rounding");
    }
    Ok(nanoseconds)
}

/// Build the controller runtime over an explicitly injected actuator and
/// terminal-record sampler.
///
/// Callers may inject placement-backed actuators and feed the sampler from
/// completed native records without changing the controller or artifact contract.
///
/// Every adaptive builder (scheduled, graph and the distributed controller)
/// reaches the artifacts through this function, so it alone stamps the
/// correlation origins through the shared origin-stamping helper.
pub fn build_adaptive_scale(
    mut config: AdaptiveRunConfig,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    actuator: Rc<dyn ControlActuator>,
    sampler: SharedWindowSampler,
) -> Result<Rc<AdaptiveScale>> {
    let clock_is_virtual = clock.is_virtual();
    stamp_correlation_origins(&mut config.correlation, clock_is_virtual, clock.now_ns())?;
    if actuator.variable() != control_variable_name(config.control_variable) {
        bail!(
            "adaptive actuator variable {:?} does not match configured {:?}",
            actuator.variable(),
            control_variable_name(config.control_variable)
        );
    }
    let step: Box<dyn StepPolicy> = match config.step {
        AdaptiveStepConfig::SlaMargin {
            base_step,
            max_step_multiplier,
        } => Box::new(SlaMarginStep::new(base_step, max_step_multiplier)?),
        AdaptiveStepConfig::FixedPercent { percent } => Box::new(FixedPercentStep::new(percent)?),
    };
    let controller = RampUntilFailController::new(
        actuator,
        Box::new(DefaultSlaEvaluator),
        step,
        config.sla_filters,
        RampUntilFailOptions {
            min_completed_requests: config.min_completed_requests,
            sustain_duration_ns: config.sustain_duration_ns,
        },
    )?;
    let artifacts: SharedArtifactSink = Rc::new(std::cell::RefCell::new(Box::new(
        FileArtifactSink::new(&config.artifact_dir)?,
    )));
    let scale = Rc::new(AdaptiveScale::new(
        clock.clone(),
        sampler.clone(),
        Box::new(controller),
        artifacts,
        AdaptiveScaleOptions {
            assessment_period_ns: config.assessment_period_ns,
            sustain_duration_ns: config.sustain_duration_ns,
            correlation: config.correlation,
        },
    )?);
    Ok(scale)
}

/// Fill the artifact correlation origins a builder was not given.
///
/// Real-clock callers provide both paired origins or neither; partial supplied
/// pairs are rejected before mutation rather than labelled as correlated UTC.
/// The owning run supplies its already captured UTC anchor as that exact pair.
/// Without one, retain runtime coordinates and absent UTC; never sample a fresh
/// wall clock here, which could skew the pair or change projection across phases.
/// A virtual clock has no honest UTC projection, so its wall origin is
/// always cleared — including a placeholder a hosted diagnostic supplied — and
/// the artifacts omit wall time rather than relabel the simulated timeline.
pub(crate) fn stamp_correlation_origins(
    correlation: &mut crate::adaptive::artifacts::CorrelationContext,
    clock_is_virtual: bool,
    runtime_now_ns: i64,
) -> Result<()> {
    if !clock_is_virtual
        && correlation.runtime_origin_ns.is_some() != correlation.wall_clock_origin_ns.is_some()
    {
        bail!("adaptive real-clock correlation requires runtime and wall origins together");
    }
    if correlation.runtime_origin_ns.is_none() {
        correlation.runtime_origin_ns = Some(runtime_now_ns);
    }
    if clock_is_virtual {
        correlation.wall_clock_origin_ns = None;
    }
    Ok(())
}

/// Map a control-variable discriminant to the name an actuator registers under.
pub fn control_variable_name(variable: AdaptiveControlVariable) -> &'static str {
    match variable {
        AdaptiveControlVariable::Concurrency => "concurrency",
        AdaptiveControlVariable::PrefillConcurrency => "prefill_concurrency",
        AdaptiveControlVariable::RequestRate => "request_rate",
        AdaptiveControlVariable::Users => "users",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::artifacts::CorrelationContext;

    #[test]
    fn a_real_clock_keeps_the_run_anchor_or_leaves_utc_absent() {
        let mut missing = CorrelationContext::default();
        stamp_correlation_origins(&mut missing, false, 7).unwrap();
        assert_eq!(missing.runtime_origin_ns, Some(7));
        assert_eq!(missing.wall_clock_origin_ns, None);

        let mut supplied = CorrelationContext {
            runtime_origin_ns: Some(1),
            wall_clock_origin_ns: Some(2),
            ..Default::default()
        };
        stamp_correlation_origins(&mut supplied, false, 7).unwrap();
        assert_eq!(supplied.runtime_origin_ns, Some(1));
        assert_eq!(supplied.wall_clock_origin_ns, Some(2));
    }

    #[test]
    fn a_real_clock_rejects_partial_supplied_origins_without_mutation() {
        for (runtime_origin_ns, wall_clock_origin_ns) in [(Some(1), None), (None, Some(2))] {
            let mut partial = CorrelationContext {
                runtime_origin_ns,
                wall_clock_origin_ns,
                ..Default::default()
            };
            let error = stamp_correlation_origins(&mut partial, false, 7).unwrap_err();
            assert!(error.to_string().contains("origins together"));
            assert_eq!(partial.runtime_origin_ns, runtime_origin_ns);
            assert_eq!(partial.wall_clock_origin_ns, wall_clock_origin_ns);
        }
    }

    #[test]
    fn a_virtual_clock_never_keeps_a_wall_origin() {
        let mut placeholder = CorrelationContext {
            runtime_origin_ns: Some(0),
            wall_clock_origin_ns: Some(0),
            ..Default::default()
        };
        stamp_correlation_origins(&mut placeholder, true, 123).unwrap();
        assert_eq!(placeholder.runtime_origin_ns, Some(0));
        assert_eq!(placeholder.wall_clock_origin_ns, None);

        let mut missing = CorrelationContext::default();
        stamp_correlation_origins(&mut missing, true, 123).unwrap();
        assert_eq!(missing.runtime_origin_ns, Some(123));
        assert_eq!(missing.wall_clock_origin_ns, None);
    }

    #[test]
    fn parses_compact_sla_filter() {
        let filter = parse_sla_filter("request_latency:p95:le:100").unwrap();
        assert_eq!(filter.metric_tag, "request_latency");
        assert_eq!(filter.stat, SlaStat::P95);
        assert_eq!(filter.op, SlaOp::Le);
        assert_eq!(filter.threshold, 100.0);
    }

    #[test]
    fn compact_sla_rejects_bad_shape_and_non_finite_threshold() {
        assert!(parse_sla_filter("bad").is_err());
        assert!(parse_sla_filter("ttft:p95:le:inf").is_err());
    }

    #[test]
    fn control_variable_aliases_are_accepted() {
        assert_eq!(
            "prefill-concurrency"
                .parse::<AdaptiveControlVariable>()
                .unwrap(),
            AdaptiveControlVariable::PrefillConcurrency
        );
        assert_eq!(
            "request_rate".parse::<AdaptiveControlVariable>().unwrap(),
            AdaptiveControlVariable::RequestRate
        );
    }

    #[test]
    fn positive_seconds_must_survive_nanosecond_rounding() {
        assert_eq!(
            positive_seconds_to_ns(1.5, "duration").unwrap(),
            1_500_000_000
        );
        assert!(positive_seconds_to_ns(0.1e-9, "duration").is_err());
    }
}
