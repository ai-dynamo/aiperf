// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Semantic switches and backend-neutral authored-phase policy.

use crate::scheduling::scheduled::ScheduledAncillaryPolicies;
use crate::timing::{
    BernoulliFixedDelay, CancellationPolicy, GracePeriod, PhaseConfig, PhaseKind,
    RoundRobinUrlSelector, StopConfig, UrlSelector,
};
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::model::metrics::Phase as MetricsPhase;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::rng::RngRoot;
use anyhow::{Result, ensure};

/// Semantic switches controlling scheduled phase execution and retention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduledPhasePolicy {
    /// Whether phase stop bounds control issuance.
    pub is_stop_enforced: bool,
    /// Whether new agent roots reserve budget for started sessions' owed turns.
    pub needs_agent_request_reservation: bool,
    /// Whether compatibility records retain export-only request detail.
    pub needs_performance_records: bool,
    /// Whether the compatibility collector observes the request stream.
    pub needs_performance_summary: bool,
    /// Whether native records retain exporter/join-only row identities.
    pub needs_native_record_dimensions: bool,
    /// Whether full per-turn timing rows are retained in the report.
    pub needs_timing_records: bool,
    /// Whether those rows carry the conversation and session identities.
    pub needs_timing_record_identities: bool,
    /// Whether post-drain reductions may share the bounded reduction pool.
    pub needs_parallel_report_reduction: bool,
    /// Whether issued turns route as out-of-band returned credits.
    pub is_credit_dispatch_enabled: bool,
    /// Whether the phase's own collector and native metrics are skipped.
    pub is_local_measurement_discarded: bool,
}

impl Default for ScheduledPhasePolicy {
    fn default() -> Self {
        Self {
            is_stop_enforced: true,
            needs_agent_request_reservation: false,
            needs_performance_records: true,
            needs_performance_summary: true,
            needs_native_record_dimensions: true,
            needs_timing_records: true,
            needs_timing_record_identities: true,
            needs_parallel_report_reduction: false,
            is_credit_dispatch_enabled: false,
            is_local_measurement_discarded: false,
        }
    }
}

pub fn credit_phase(spec: &PhaseSpec) -> aiperf_core::model::exchange::credit::CreditPhase {
    if spec.common().is_warmup() {
        aiperf_core::model::exchange::credit::CreditPhase::Warmup
    } else {
        aiperf_core::model::exchange::credit::CreditPhase::Profiling
    }
}

pub fn metrics_phase(spec: &PhaseSpec) -> Result<MetricsPhase> {
    if spec.common().is_warmup() {
        Ok(MetricsPhase::Warmup)
    } else {
        Ok(MetricsPhase::Profiling)
    }
}

/// Resolve the current phase's outbound handoff from authored phase order.
// Config v2 authors `seamless` on the subsequent phase, while the native
// PhaseConfig owns the current -> next handoff. Preserve that direction once
// at the adapter seam.
pub fn phase_seamless_to_next(phases: &[PhaseSpec], phase_index: usize) -> bool {
    phases
        .get(phase_index + 1)
        .is_some_and(|next| next.common().seamless)
}

pub fn phase_config(spec: &PhaseSpec, seamless_to_next: bool) -> Result<PhaseConfig> {
    let common = spec.common();
    // A finite pass and an authored stop bound are different
    // contracts. Refuse the combination at the public engine entry rather
    // than silently running whichever bound happens to win.
    if let PhaseSpec::AgenticReplay {
        finite_replay: true,
        ..
    } = spec
    {
        ensure!(
            common.sessions.is_none() && common.requests.is_none() && common.duration.is_none(),
            "agentic_replay finite_replay cannot be combined with an authored \
             sessions/requests/duration cutoff; a finite pass runs each selected \
             root once and ends at drain"
        );
    }
    let kind = if common.is_warmup() {
        PhaseKind::Warmup
    } else {
        PhaseKind::Profiling
    };
    // Every trajectory warmup owns drain/finalize, including baseline primers.
    // An outer count stop can drop execution before it publishes the UUID/cursor
    // handoff. Keep common.requests only for dispatch ordinal reservation.
    let is_agentic_warmup = matches!(spec, PhaseSpec::AgenticReplay { .. }) && common.is_warmup();
    let stop = StopConfig {
        total_expected_requests: if is_agentic_warmup {
            None
        } else {
            common.requests
        },
        expected_num_sessions: common.sessions.and_then(PhaseSessions::count),
        expected_duration_ns: common
            .duration
            .map(crate::scheduling::time_units::seconds_to_ns)
            .transpose()?,
    };
    let arrival =
        spec.request_arrival()
            .map(|(pattern, rate, smoothness)| crate::timing::PhaseArrival {
                pattern: arrival_pattern_name(pattern),
                rate,
                smoothness,
            });
    let mut phase = PhaseConfig::new(&common.name, kind, stop)
        .with_seamless(seamless_to_next)
        .with_concurrency(spec.concurrency(), common.prefill_concurrency)
        .with_arrival(arrival);
    if let Some(grace) = common.grace_period {
        phase = phase.with_grace_period(GracePeriod::Finite(
            crate::scheduling::time_units::seconds_to_ns(grace)?,
        ));
    }
    if let Some(threshold) = common.failed_request_threshold {
        ensure!(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "failed_request_threshold must be finite and in [0.0, 1.0], got {threshold}"
        );
        phase = phase.with_failed_request_threshold(Some(threshold));
    }
    phase.validate()?;
    Ok(phase)
}

/// Canonical arrival-pattern name, including native clustered processes.
fn arrival_pattern_name(
    pattern: aiperf_core::protocol::protocol_dto::ArrivalPattern,
) -> &'static str {
    use aiperf_core::protocol::protocol_dto::ArrivalPattern;
    match pattern {
        ArrivalPattern::Constant => "constant",
        ArrivalPattern::Poisson => "poisson",
        ArrivalPattern::Gamma => "gamma",
        ArrivalPattern::NeymanScott { .. } => "neyman_scott",
        ArrivalPattern::BartlettLewis { .. } => "bartlett_lewis",
        ArrivalPattern::Cox { .. } => "cox",
        ArrivalPattern::ConcurrencyBurst => "concurrency_burst",
    }
}

/// Phase-local policies that do not share the plan's arrival/ramp lineage.
///
/// `cancellation_rng_root` is the cancellation stream's own root: the run
/// root on single-issuer paths, or that root's per-shard split under
/// `timing.request.cancellation.worker` in thread-per-core scheduled
/// execution. Splitting only cancellation keeps the short per-shard streams
/// from repeating the same first non-cancelling draws across every shard
/// while leaving arrival and ramp reproduction on the run root.
pub fn ancillary_policies(
    spec: &PhaseSpec,
    urls: &[String],
    cancellation_rng_root: RngRoot,
) -> Result<ScheduledAncillaryPolicies> {
    let cancellation_policy = spec
        .common()
        .cancellation
        .map(|cancellation| -> Result<Box<dyn CancellationPolicy>> {
            let policy = BernoulliFixedDelay::new(
                Some(cancellation.rate),
                cancellation.delay,
                cancellation_rng_root,
            )?;
            Ok(Box::new(policy) as Box<dyn CancellationPolicy>)
        })
        .transpose()?;
    let url_selector = (urls.len() > 1)
        .then(|| {
            RoundRobinUrlSelector::new(urls.to_vec())
                .map(|selector| Box::new(selector) as Box<dyn UrlSelector>)
        })
        .transpose()?;
    Ok(ScheduledAncillaryPolicies {
        cancellation_policy,
        url_selector,
        phase: if spec.common().is_warmup() {
            crate::timing::Phase::Warmup
        } else {
            crate::timing::Phase::Profiling
        },
    })
}
