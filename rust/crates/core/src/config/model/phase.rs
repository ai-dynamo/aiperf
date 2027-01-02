// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed benchmark phase policy.
//!
//! Every phase combines common settings with a type-discriminated body.
//! Optional fields are absent when unset.

use serde::{Deserialize, Serialize};

use super::rate_series::RateSeries;

/// Semantic runtime role (`warmup` vs `profiling`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum PhaseRole {
    /// Excluded from aggregate profiling results.
    Warmup,
    /// Contributes to benchmark results.
    Profiling,
}

impl std::fmt::Display for PhaseRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Warmup => f.write_str("warmup"),
            Self::Profiling => f.write_str("profiling"),
        }
    }
}

/// Resolve a phase's semantic role: an explicit `kind` wins, otherwise the
/// reserved canonical names infer it. Mirrors the oracle's
/// `infer_legacy_phase_kind`: the name match is exact and
/// case-sensitive, and a non-canonical name with no kind resolves to no role
/// (native accepts such kindless phases; the oracle rejects them outright).
pub fn infer_phase_role(name: &str, kind: Option<PhaseRole>) -> Option<PhaseRole> {
    kind.or(match name {
        "warmup" => Some(PhaseRole::Warmup),
        "profiling" => Some(PhaseRole::Profiling),
        _ => None,
    })
}

/// Resolve execution role, including the excluded custom-phase warmup fallback.
pub fn semantic_phase_role(
    name: &str,
    kind: Option<PhaseRole>,
    exclude_from_results: bool,
) -> PhaseRole {
    infer_phase_role(name, kind).unwrap_or(if exclude_from_results {
        PhaseRole::Warmup
    } else {
        PhaseRole::Profiling
    })
}

/// Whether a phase has no inferable role yet executes as profiling: no
/// `kind`, a name other than the exact, case-sensitive canonical `warmup` /
/// `profiling` (e.g. the case-variant `Profiling`), and not excluded from
/// results, so [`semantic_phase_role`] falls back to profiling.
///
/// Scenario defaulting and the scenario-lock validator classify the
/// profiling role through [`infer_phase_role`] only, so such a phase would
/// run as profiling without the scenario's stamped `timing_mode` or its
/// profiling locks. The oracle rejects every kindless non-canonical phase at
/// construction (`_validate_phase_constraints`: "kind is required for
/// non-canonical phase names"); native admits them outside a scenario, and
/// the runtime scenario-lock validator refuses them under one.
pub fn is_unrecognised_profiling_phase(
    name: &str,
    kind: Option<PhaseRole>,
    exclude_from_results: bool,
) -> bool {
    infer_phase_role(name, kind).is_none()
        && semantic_phase_role(name, kind, exclude_from_results) == PhaseRole::Profiling
}

/// The role a reserved canonical name is pinned to, when `name` is one of
/// them. Mirrors the oracle's reserved-name set
/// (`_validate_phase_constraints`): the match is exact and case-sensitive
/// (Python `in` on a str set), so a case-variant name like `Warmup` is not
/// reserved.
pub fn reserved_phase_role(name: &str) -> Option<PhaseRole> {
    match name {
        "warmup" => Some(PhaseRole::Warmup),
        "profiling" => Some(PhaseRole::Profiling),
        _ => None,
    }
}

/// A concurrency, prefill, or rate ramp.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ramp {
    /// Ramp duration, seconds.
    pub duration: f64,
    /// Ramp strategy id. The oracle's `RampConfig.strategy` defaults to
    /// `linear`, so an
    /// adaptive search that writes only the duration onto an unauthored ramp
    /// resolves instead of failing the decode (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[serde(default = "default_ramp_strategy")]
    pub strategy: String,
}

/// The oracle's default ramp strategy (`RampType.LINEAR`).
pub fn default_ramp_strategy() -> String {
    "linear".to_owned()
}

/// Post-send cancellation policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cancellation {
    /// Fraction of requests cancelled.
    pub rate: f64,
    /// Delay before cancellation, seconds. The oracle's
    /// `CancellationConfig.delay` defaults to `0.0`, so an
    /// adaptive search that writes only `cancellation.rate` resolves (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[serde(default)]
    pub delay: f64,
}

/// One adaptive-scale SLA pass/fail filter (`metric:stat:op:threshold`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SlaFilter {
    /// Metric tag.
    pub metric_tag: String,
    /// Statistic (`p99`/`avg`/…).
    pub stat: String,
    /// Comparison op (`le`/`ge`/…).
    pub op: String,
    /// Threshold value.
    pub threshold: f64,
}

/// Adaptive-scale controller policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveScale {
    /// Controlled axis (`concurrency`/`request_rate`/…).
    pub control_variable: String,
    /// Lower bound, preserving the authored integer or floating-point wire form.
    pub minimum: serde_json::Number,
    /// Upper bound, preserving the authored integer or floating-point wire form.
    pub maximum: serde_json::Number,
    /// Assessment period, seconds.
    pub assessment_period_seconds: f64,
    /// Sustain duration, seconds.
    pub sustain_duration_seconds: f64,
    /// Minimum completed requests per step.
    pub min_completed_requests: u64,
    /// Controller strategy id.
    pub strategy_type: String,
    /// Step policy id.
    pub step_policy: String,
    /// Base step size.
    pub base_step: i64,
    /// Max step multiplier.
    pub max_step_multiplier: i64,
    /// Step percent.
    pub step_percent: f64,
    /// SLA pass/fail filters.
    pub sla_filters: Vec<SlaFilter>,
}

/// Session stop condition: a positive count or one full pass over the loaded roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseSessions {
    /// Stop after this many root sessions complete.
    Count(u64),
    /// Resolve the stop to the sampleable root-conversation count at phase start.
    All,
}

impl PhaseSessions {
    /// Return the numeric bound, or `None` for a dataset-sized full pass.
    pub const fn count(self) -> Option<u64> {
        match self {
            Self::Count(count) => Some(count),
            Self::All => None,
        }
    }

    /// Whether this is the dataset-sized `sessions: "all"` stop condition.
    pub const fn is_all(self) -> bool {
        matches!(self, Self::All)
    }

    /// Resolve a numeric bound directly and a full pass from its loaded root count.
    pub const fn resolve(self, full_pass_count: Option<u64>) -> Option<u64> {
        match self {
            Self::Count(count) => Some(count),
            Self::All => full_pass_count,
        }
    }
}

impl From<u64> for PhaseSessions {
    fn from(count: u64) -> Self {
        Self::Count(count)
    }
}

impl Serialize for PhaseSessions {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Count(count) => serializer.serialize_u64(*count),
            Self::All => serializer.serialize_str("all"),
        }
    }
}

impl<'de> Deserialize<'de> for PhaseSessions {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PhaseSessionsVisitor;

        impl serde::de::Visitor<'_> for PhaseSessionsVisitor {
            type Value = PhaseSessions;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an integer >= 1 or \"all\"")
            }

            fn visit_u64<E>(self, count: u64) -> Result<Self::Value, E> {
                Ok(PhaseSessions::Count(count))
            }

            fn visit_i64<E>(self, count: i64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                u64::try_from(count)
                    .map(PhaseSessions::Count)
                    .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(count), &self))
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                if value == "all" {
                    Ok(PhaseSessions::All)
                } else {
                    Err(E::custom(format!(
                        "sessions must be an integer >= 1 or \"all\"; got {value:?}"
                    )))
                }
            }
        }

        deserializer.deserialize_any(PhaseSessionsVisitor)
    }
}

/// Fields common to every phase.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseCommon {
    /// Unique workflow label for this phase.
    pub name: String,
    /// Semantic role (`warmup` or `profiling`); inferred for canonical names when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<PhaseRole>,
    /// Exclude this phase's records from results.
    pub exclude_from_results: bool,
    /// Enter this phase seamlessly from its predecessor (no drain barrier).
    ///
    /// Authored on the *receiving* phase, which is why it is refused on the
    /// first one. The runtime's `PhaseConfig` owns the opposite direction, so
    /// `phase_seamless_to_next` reads `phases[i + 1]` to resolve phase `i`'s
    /// outbound handoff.
    pub seamless: bool,
    /// Request-count bound (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requests: Option<u64>,
    /// Session-count bound, or `all` to resolve one full pass at phase start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<PhaseSessions>,
    /// Duration bound, seconds (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    /// Prefill concurrency (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_concurrency: Option<u32>,
    /// Grace period, seconds (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_period: Option<f64>,
    /// Concurrency ramp (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency_ramp: Option<Ramp>,
    /// Prefill ramp (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_ramp: Option<Ramp>,
    /// Rate ramp (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_ramp: Option<Ramp>,
    /// Cancellation policy (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancellation: Option<Cancellation>,
    /// Agentic cache-warmup duration, seconds (present on scenario configs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agentic_cache_warmup_duration: Option<f64>,
    /// Deterministic cache-pressure warmup request budget per concurrency lane.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_requests_per_lane: Option<u32>,
    /// Agentic auto-warmup barrier grace, seconds (`--agentic-warmup-grace-period`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agentic_warmup_grace_period: Option<f64>,
    /// Abort when profiling `errors/total` exceeds this ratio (`--failed-request-threshold`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_request_threshold: Option<f64>,
    /// Explicit credit-issuance timing-mode override (e.g. `agentic_replay`).
    ///
    /// Normally absent — the effective mode is derived from the phase type at
    /// runtime. A named scenario stamps `agentic_replay` here post-construction.
    /// Kept as an extensible string to mirror Python's `TimingMode`
    /// `CaseInsensitiveStrEnum` and preserve any authored value verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_mode: Option<String>,
    /// Adaptive-scale controller (present when `--adaptive-scale` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_scale: Option<AdaptiveScale>,
    /// Piecewise-linear request-rate schedule (mutually exclusive with scalar `rate`).
    #[serde(default, skip_serializing_if = "Option::is_none", alias = "rateSeries")]
    pub rate_series: Option<RateSeries>,
}

/// Default expected number of arrivals in a cluster.
pub fn default_cluster_size() -> f64 {
    10.0
}

/// Default cluster time scale, in seconds.
pub fn default_cluster_span() -> f64 {
    1.0
}

/// Default Gamma shape of a Cox intensity multiplier.
pub fn default_intensity_shape() -> f64 {
    1.0
}

/// Default Cox intensity refresh interval, in seconds.
pub fn default_intensity_interval() -> f64 {
    1.0
}

/// Validate Neyman–Scott parameters and representable derived rates.
pub fn validate_neyman_scott_parameters(
    rate: f64,
    cluster_size: f64,
    cluster_span: f64,
) -> Result<(), String> {
    validate_cluster_parameters("neyman_scott", rate, cluster_size, cluster_span)?;
    let probability = -(-cluster_size).exp_m1();
    positive_process_value(
        "neyman_scott",
        "offspring rate",
        cluster_size / cluster_span,
    )?;
    positive_process_value(
        "neyman_scott",
        "productive parent rate",
        rate * (probability / cluster_size),
    )?;
    let factor = if cluster_size < 1e-3 {
        0.5 - cluster_size / 6.0 + cluster_size * cluster_size / 24.0 - cluster_size.powi(3) / 120.0
    } else {
        (1.0 - probability / cluster_size) / cluster_size
    };
    validate_stationary_occupancy("neyman_scott", rate * (cluster_span * factor))
}

/// Validate Bartlett–Lewis parameters and representable derived rates.
pub fn validate_bartlett_lewis_parameters(
    rate: f64,
    cluster_size: f64,
    cluster_span: f64,
) -> Result<(), String> {
    validate_cluster_parameters("bartlett_lewis", rate, cluster_size, cluster_span)?;
    if cluster_size < 1.0 {
        return Err("bartlett_lewis cluster_size must be at least 1".to_owned());
    }
    // This specialization is exactly Poisson; no latent lifetime or occupancy
    // is sampled, so their derived floating-point scales are irrelevant.
    if cluster_size == 1.0 {
        return Ok(());
    }
    let parent_rate = rate / cluster_size;
    positive_process_value("bartlett_lewis", "parent rate", parent_rate)?;
    positive_process_value("bartlett_lewis", "death rate", cluster_span.recip())?;
    let offspring_rate = (cluster_size - 1.0) / cluster_span;
    if !offspring_rate.is_finite() {
        return Err("bartlett_lewis parameters yield an invalid offspring rate".to_owned());
    }
    validate_stationary_occupancy("bartlett_lewis", parent_rate * cluster_span)
}

/// Validate Cox parameters and the predictive sampler's representable exposure.
pub fn validate_cox_parameters(
    rate: f64,
    intensity_shape: f64,
    intensity_interval: f64,
) -> Result<(), String> {
    positive_process_value("cox", "rate", rate)?;
    positive_process_value("cox", "intensity_shape", intensity_shape)?;
    positive_process_value("cox", "intensity_interval", intensity_interval)?;
    let exposure = intensity_shape / rate;
    positive_process_value("cox", "prior exposure", exposure)?;
    positive_process_value("cox", "posterior exposure", exposure + intensity_interval)?;
    let ratio = intensity_interval / exposure;
    let hazard = if ratio < f64::MIN_POSITIVE {
        // The predictive sampler also reorders all subnormal ratios, not
        // just zero: a huge shape would amplify their lost significant bits.
        // ln(1+x) = x to f64 precision throughout this branch.
        let intensity = intensity_shape / exposure;
        let product = intensity * intensity_interval;
        if intensity.is_normal() && product.is_finite() && product > 0.0 {
            product
        } else {
            (intensity_shape.ln() + intensity_interval.ln() - exposure.ln()).exp()
        }
    } else {
        let growth = if ratio.is_infinite() {
            intensity_interval.ln() - exposure.ln()
        } else {
            ratio.ln_1p()
        };
        intensity_shape * growth
    };
    positive_process_value("cox", "block hazard", hazard)
}

fn positive_process_value(generator: &str, parameter: &str, value: f64) -> Result<(), String> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!(
            "{generator} {parameter} must be positive and finite"
        ));
    }
    Ok(())
}

fn validate_cluster_parameters(
    generator: &str,
    rate: f64,
    cluster_size: f64,
    cluster_span: f64,
) -> Result<(), String> {
    positive_process_value(generator, "rate", rate)?;
    positive_process_value(generator, "cluster_size", cluster_size)?;
    positive_process_value(generator, "cluster_span", cluster_span)
}

fn validate_stationary_occupancy(generator: &str, mean: f64) -> Result<(), String> {
    // This is rand_distr's documented numeric representation limit, not a
    // workload quota. Zero from floating-point underflow is admissible.
    if !mean.is_finite() || !(0.0..=rand_distr::Poisson::<f64>::MAX_LAMBDA).contains(&mean) {
        return Err(format!(
            "{generator} stationary occupancy is outside the Poisson sampler's representable range"
        ));
    }
    Ok(())
}

/// The `type`-discriminated phase body.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum PhaseKind {
    /// Fixed-concurrency arrivals.
    Concurrency {
        /// Concurrent in-flight requests; the materializer applies the
        /// `ConcurrencyPhase.concurrency` default of 1.
        concurrency: u32,
    },
    /// Poisson-distributed request rate.
    Poisson {
        /// Requests per second.
        rate: f64,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
    },
    /// Gamma-distributed request rate.
    Gamma {
        /// Requests per second.
        rate: f64,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
        /// Optional burstiness/smoothness shape.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        smoothness: Option<f64>,
    },
    /// Neyman–Scott clustered arrivals at the aggregate request rate.
    NeymanScott {
        /// Aggregate mean requests per second.
        rate: f64,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
        /// Expected offspring count per cluster, positive and finite.
        #[serde(default = "default_cluster_size")]
        cluster_size: f64,
        /// Cluster displacement time scale in seconds, positive and finite.
        #[serde(default = "default_cluster_span")]
        cluster_span: f64,
    },
    /// Bartlett–Lewis clustered arrivals at the aggregate request rate.
    BartlettLewis {
        /// Aggregate mean requests per second.
        rate: f64,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
        /// Expected arrivals per cluster, finite and at least one.
        #[serde(default = "default_cluster_size")]
        cluster_size: f64,
        /// Cluster lifetime time scale in seconds, positive and finite.
        #[serde(default = "default_cluster_span")]
        cluster_span: f64,
    },
    /// Cox arrivals with a piecewise-constant random intensity.
    Cox {
        /// Aggregate mean requests per second.
        rate: f64,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
        /// Gamma intensity multiplier shape, positive and finite.
        #[serde(default = "default_intensity_shape")]
        intensity_shape: f64,
        /// Intensity refresh interval in seconds, positive and finite.
        #[serde(default = "default_intensity_interval")]
        intensity_interval: f64,
    },
    /// Constant (deterministic) request rate.
    Constant {
        /// Requests per second.
        rate: f64,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
    },
    /// User-centric closed-loop arrivals.
    UserCentric {
        /// Per-user request rate.
        rate: f64,
        /// Number of users.
        users: u32,
        /// Optional concurrency cap.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
    },
    /// Replay of a fixed timestamp schedule.
    FixedSchedule {
        /// Auto-offset the schedule to start at zero; the materializer
        /// applies the `FixedSchedulePhase.auto_offset` default of `true`.
        auto_offset: bool,
        /// Optional explicit start offset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start_offset: Option<i64>,
        /// Optional explicit end offset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end_offset: Option<i64>,
        /// Optional session-concurrency cap. Like Python's
        /// `FixedSchedulePhase.concurrency`, it caps concurrently open
        /// conversations; a trace entry waits for a slot.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
    },
    /// Source-paced graph load: the graph source sets the arrival pace.
    ///
    /// Graph-only. Carries the common phase fields (stop conditions, warmup
    /// and so on) but authors no `rate`; the source supplies its own pacing.
    /// Legal only with a graph source that supplies its own pacing — today
    /// `generated_agent` alone.
    SourcePaced {
        /// Optional stream-count override. Replaces a streams profile's
        /// `concurrent_sessions`: the number of root sessions kept in flight,
        /// not a request cap. Refused with an arrival profile.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        concurrency: Option<u32>,
    },
}

/// One typed phase (common block flattened with the discriminated body).
#[derive(Clone, Debug, Serialize)]
pub struct Phase {
    /// Fields common to every phase.
    #[serde(flatten)]
    pub common: PhaseCommon,
    /// The phase-type-specific body.
    #[serde(flatten)]
    pub kind: PhaseKind,
}

/// Resolve barrier grace independently from profiling stop bounds.
pub fn resolve_agentic_warmup_grace(
    explicit_grace: Option<f64>,
    cache_warmup_duration: Option<f64>,
    profiling_grace: Option<f64>,
) -> Option<f64> {
    if let Some(grace) = explicit_grace {
        return Some(grace);
    }
    let default_grace = cache_warmup_duration?.min(300.0);
    Some(profiling_grace.map_or(default_grace, |grace| grace.max(default_grace)))
}

/// Resolve WEKA graph warmup intent before enumerating execution phases.
/// Controller inventories and worker projection must consume this same sequence.
pub fn resolve_weka_graph_phases(
    cfg: &super::config::BenchmarkConfig,
) -> Result<std::borrow::Cow<'_, [Phase]>, String> {
    use super::replay_engine::ReplayEngine;
    use super::workload_kind::{
        WorkloadKind, dataset_format_token, resolve_replay_engine, workload_kind,
    };

    let phases = cfg.phases.as_deref().unwrap_or_default();
    let format = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(dataset_format_token);
    if workload_kind(cfg) != WorkloadKind::Graph
        || format != Some("weka_trace")
        || resolve_replay_engine(cfg)? != ReplayEngine::Graph
        || phases.iter().any(|phase| {
            semantic_phase_role(
                &phase.common.name,
                phase.common.kind,
                phase.common.exclude_from_results,
            ) == PhaseRole::Warmup
        })
    {
        return Ok(std::borrow::Cow::Borrowed(phases));
    }
    let Some(source) = phases.iter().find(|phase| {
        phase.common.warmup_requests_per_lane.is_some()
            || phase.common.agentic_cache_warmup_duration.is_some()
    }) else {
        return Ok(std::borrow::Cow::Borrowed(phases));
    };
    let concurrency = match &source.kind {
        PhaseKind::Concurrency { concurrency } => *concurrency,
        PhaseKind::Poisson { concurrency, .. }
        | PhaseKind::NeymanScott { concurrency, .. }
        | PhaseKind::BartlettLewis { concurrency, .. }
        | PhaseKind::Cox { concurrency, .. }
        | PhaseKind::Gamma { concurrency, .. }
        | PhaseKind::Constant { concurrency, .. }
        | PhaseKind::UserCentric { concurrency, .. }
        | PhaseKind::FixedSchedule { concurrency, .. } => concurrency.unwrap_or(1),
        // A `source_paced` concurrency counts root sessions, not requests; the
        // WEKA graph warmup synthesis is an interval-paced concurrency phase,
        // so a source-paced phase supplies no cap to carry over. It is refused
        // for non-source graph formats before this runs
        // (`validate::validate_source_paced`).
        PhaseKind::SourcePaced { .. } => 1,
    };
    let mut warmup = Phase {
        common: source.common.clone(),
        kind: PhaseKind::Concurrency { concurrency },
    };
    let common = &mut warmup.common;
    common.name = "warmup".to_owned();
    let mut suffix = 1;
    while phases.iter().any(|phase| phase.common.name == common.name) {
        common.name = format!("warmup-{suffix}");
        suffix += 1;
    }
    common.kind = Some(PhaseRole::Warmup);
    common.exclude_from_results = true;
    common.requests = None;
    common.sessions = None;
    common.duration = None;
    common.grace_period = resolve_agentic_warmup_grace(
        common.agentic_warmup_grace_period,
        common.agentic_cache_warmup_duration,
        common.grace_period,
    );
    common.agentic_warmup_grace_period = None;
    common.failed_request_threshold = None;
    common.seamless = false;
    common.concurrency_ramp = None;
    common.prefill_ramp = None;
    common.rate_ramp = None;
    common.rate_series = None;
    common.cancellation = None;
    common.adaptive_scale = None;
    common.timing_mode = None;
    let mut resolved = Vec::with_capacity(phases.len() + 1);
    resolved.push(warmup);
    resolved.extend(phases.iter().cloned());
    Ok(std::borrow::Cow::Owned(resolved))
}

impl<'de> Deserialize<'de> for Phase {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let object = value.as_object().ok_or_else(|| {
            serde::de::Error::custom(crate::config::decode_diagnostics::invalid_type_expected(
                "an object",
            ))
        })?;
        // The phase discriminator is read from a buffered `Value`, so the
        // outer `serde_path_to_error` tracker cannot record the `.type`
        // member. Emit a structured, value-free message that names the field
        // and the expected type; the closed diagnostic recovers both
        // (`crate::decode_diagnostics::custom_field_diagnostic`).
        let phase_type = match object.get("type") {
            Some(serde_json::Value::String(phase_type)) => phase_type.as_str(),
            Some(_) => {
                return Err(serde::de::Error::custom(
                    crate::config::decode_diagnostics::invalid_type_for_field("type", "a string"),
                ));
            }
            None => return Err(serde::de::Error::missing_field("type")),
        };
        let kind_fields = match phase_type {
            "concurrency" => &["concurrency"][..],
            "poisson" => &["rate", "concurrency"][..],
            "gamma" => &["rate", "concurrency", "smoothness"][..],
            "neyman_scott" | "bartlett_lewis" => {
                &["rate", "concurrency", "cluster_size", "cluster_span"][..]
            }
            "cox" => &[
                "rate",
                "concurrency",
                "intensity_shape",
                "intensity_interval",
            ][..],
            "constant" => &["rate", "concurrency"][..],
            "user_centric" => &["rate", "users", "concurrency"][..],
            "fixed_schedule" => &["auto_offset", "start_offset", "end_offset", "concurrency"][..],
            // The source sets the pace: no rate. `concurrency` overrides a
            // streams profile's `concurrent_sessions`.
            "source_paced" => &["concurrency"][..],
            _ => {
                // Never echo the authored phase type: the closed diagnostic
                // keeps the field name and the expected domain only.
                return Err(serde::de::Error::custom(
                    crate::config::decode_diagnostics::invalid_value_for_field(
                        "type",
                        "a known phase type",
                    ),
                ));
            }
        };
        const COMMON_FIELDS: &[&str] = &[
            "name",
            "kind",
            "exclude_from_results",
            "seamless",
            "requests",
            "sessions",
            "duration",
            "prefill_concurrency",
            "grace_period",
            "concurrency_ramp",
            "prefill_ramp",
            "rate_ramp",
            "cancellation",
            "agentic_cache_warmup_duration",
            "warmup_requests_per_lane",
            "agentic_warmup_grace_period",
            "failed_request_threshold",
            "timing_mode",
            "adaptive_scale",
            "rate_series",
            "rateSeries",
        ];
        for field in object.keys() {
            if field != "type"
                && !COMMON_FIELDS.contains(&field.as_str())
                && !kind_fields.contains(&field.as_str())
            {
                return Err(serde::de::Error::unknown_field(
                    field,
                    &[
                        "type",
                        "name",
                        "kind",
                        "exclude_from_results",
                        "seamless",
                        "requests",
                        "sessions",
                        "duration",
                        "prefill_concurrency",
                        "grace_period",
                        "concurrency_ramp",
                        "prefill_ramp",
                        "rate_ramp",
                        "cancellation",
                        "agentic_cache_warmup_duration",
                        "warmup_requests_per_lane",
                        "agentic_warmup_grace_period",
                        "failed_request_threshold",
                        "timing_mode",
                        "adaptive_scale",
                        "rate_series",
                        "concurrency",
                        "rate",
                        "smoothness",
                        "cluster_size",
                        "cluster_span",
                        "intensity_shape",
                        "intensity_interval",
                        "users",
                        "auto_offset",
                        "start_offset",
                        "end_offset",
                    ],
                ));
            }
        }
        let common = serde_json::from_value(serde_json::Value::Object(
            object
                .iter()
                .filter(|(field, _)| COMMON_FIELDS.contains(&field.as_str()))
                .map(|(field, value)| (field.clone(), value.clone()))
                .collect(),
        ))
        .map_err(serde::de::Error::custom)?;
        let kind = serde_json::from_value(serde_json::Value::Object(
            object
                .iter()
                .filter(|(field, _)| {
                    field.as_str() == "type" || kind_fields.contains(&field.as_str())
                })
                .map(|(field, value)| (field.clone(), value.clone()))
                .collect(),
        ))
        .map_err(serde::de::Error::custom)?;
        Ok(Self { common, kind })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clustered_phase_defaults_and_strict_field_ownership() {
        for kind in ["neyman_scott", "bartlett_lewis", "cox"] {
            let value = serde_json::json!({
                "name": "profiling", "type": kind, "rate": 20.0,
                "exclude_from_results": false, "seamless": false, "requests": 4
            });
            let phase: Phase = serde_json::from_value(value.clone()).unwrap();
            let encoded = serde_json::to_value(phase).unwrap();
            assert_eq!(encoded["type"], kind);
            if kind == "cox" {
                assert_eq!(encoded["intensity_shape"], default_intensity_shape());
                assert_eq!(encoded["intensity_interval"], default_intensity_interval());
            } else {
                assert_eq!(encoded["cluster_size"], default_cluster_size());
                assert_eq!(encoded["cluster_span"], default_cluster_span());
            }
            let forbidden = if kind == "cox" {
                "cluster_size"
            } else {
                "intensity_shape"
            };
            for field in [forbidden, "smoothness", "users", "unknown_parameter"] {
                let mut invalid = value.clone();
                invalid[field] = serde_json::json!(2.0);
                let error = serde_json::from_value::<Phase>(invalid).unwrap_err();
                assert!(error.to_string().contains(field), "{kind}: {error}");
            }
            let mut null_parameter = value;
            null_parameter[if kind == "cox" {
                "intensity_shape"
            } else {
                "cluster_size"
            }] = serde_json::Value::Null;
            assert!(serde_json::from_value::<Phase>(null_parameter).is_err());
        }
    }

    /// Only a kindless, non-canonical, non-excluded phase is unrecognised:
    /// the canonical-name match stays exact and case-sensitive (oracle
    /// `infer_legacy_phase_kind`), an explicit kind always wins, and an
    /// excluded kindless phase falls back to warmup.
    #[test]
    fn unrecognised_profiling_phase_is_kindless_noncanonical_and_measured() {
        for (name, kind, excluded, expected) in [
            ("Profiling", None, false, true),
            ("main", None, false, true),
            ("Profiling", None, true, false),
            ("Profiling", Some(PhaseRole::Profiling), false, false),
            ("Profiling", Some(PhaseRole::Warmup), true, false),
            ("profiling", None, false, false),
            ("warmup", None, true, false),
        ] {
            assert_eq!(
                is_unrecognised_profiling_phase(name, kind, excluded),
                expected,
                "{name} {kind:?} excluded={excluded}"
            );
        }
    }

    #[test]
    fn a_source_paced_phase_decodes_and_refuses_pacing_fields() {
        let phase: Phase = serde_json::from_value(serde_json::json!({
            "name": "profiling", "type": "source_paced", "requests": 4,
            "exclude_from_results": false, "seamless": false
        }))
        .expect("source_paced phase decodes");
        assert!(matches!(
            phase.kind,
            PhaseKind::SourcePaced { concurrency: None }
        ));
        let encoded = serde_json::to_value(&phase).expect("encode");
        assert_eq!(encoded["type"], "source_paced");
        assert!(encoded.get("concurrency").is_none());
        let overridden: Phase = serde_json::from_value(serde_json::json!({
            "name": "profiling", "type": "source_paced", "concurrency": 3,
            "exclude_from_results": false, "seamless": false
        }))
        .expect("source_paced concurrency override decodes");
        assert!(matches!(
            overridden.kind,
            PhaseKind::SourcePaced {
                concurrency: Some(3)
            }
        ));
        let encoded = serde_json::to_value(&overridden).expect("encode");
        assert_eq!(encoded["concurrency"], 3);
        for field in ["rate", "smoothness"] {
            let error = serde_json::from_value::<Phase>(serde_json::json!({
                "name": "profiling", "type": "source_paced", field: 1,
                "exclude_from_results": false, "seamless": false
            }))
            .expect_err("source_paced authors no rate field");
            assert!(error.to_string().contains(field), "{error}");
        }
    }

    #[test]
    fn execution_role_preserves_explicit_and_excluded_custom_phase_semantics() {
        assert_eq!(semantic_phase_role("custom", None, true), PhaseRole::Warmup);
        assert_eq!(
            semantic_phase_role("custom", None, false),
            PhaseRole::Profiling
        );
        assert_eq!(
            semantic_phase_role("custom", Some(PhaseRole::Profiling), true),
            PhaseRole::Profiling
        );
        assert_eq!(
            semantic_phase_role("warmup", None, false),
            PhaseRole::Warmup
        );
        assert_eq!(infer_phase_role("custom", None), None);
    }

    #[test]
    fn weka_graph_phase_resolution_supports_public_sources_and_cache_pressure() {
        let mut cfg: super::super::config::BenchmarkConfig = serde_json::from_value(serde_json::json!({
            "datasets":[{"type":"public", "name":"exact-format-not-alias", "format":"weka_trace",
                "source":{}, "options":{}, "sampling":"sequential"}],
            "replay_engine":"graph",
            "phases":[{"name":"profiling", "type":"concurrency", "concurrency":4,
                "exclude_from_results":false, "seamless":false,
                "duration":30.0, "agentic_cache_warmup_duration":5.0}],
        })).unwrap();
        let phases = resolve_weka_graph_phases(&cfg).unwrap();
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].common.agentic_cache_warmup_duration, Some(5.0));
        assert_eq!(phases[0].common.grace_period, Some(5.0));
        assert!(phases[0].common.duration.is_none());
        drop(phases);
        for engine in [None, Some("trajectory")] {
            cfg.replay_engine = engine.map(str::to_owned);
            assert!(matches!(
                resolve_weka_graph_phases(&cfg).unwrap(),
                std::borrow::Cow::Borrowed(_)
            ));
        }
    }

    #[test]
    fn weka_graph_warmup_has_an_explicit_lane_cap_for_every_arrival_kind() {
        let mut cfg: super::super::config::BenchmarkConfig =
            serde_json::from_value(serde_json::json!({
                "datasets":[{"type":"file", "path":"/not/opened", "format":"weka_trace",
                    "options":{}, "sampling":"sequential"}], "replay_engine":"graph",
            }))
            .unwrap();
        for kind in [
            serde_json::json!({"type":"concurrency"}),
            serde_json::json!({"type":"poisson", "rate":1.0}),
            serde_json::json!({"type":"gamma", "rate":1.0}),
            serde_json::json!({"type":"constant", "rate":1.0}),
            serde_json::json!({"type":"user_centric", "rate":1.0, "users":4}),
            serde_json::json!({"type":"fixed_schedule", "auto_offset":true}),
        ] {
            for cap in [None, Some(4)] {
                let mut phase = serde_json::json!({"name":"profiling", "exclude_from_results":false,
                    "seamless":false, "duration":30.0, "warmup_requests_per_lane":2});
                phase
                    .as_object_mut()
                    .unwrap()
                    .extend(kind.as_object().unwrap().clone());
                phase["concurrency"] = if phase["type"] == "concurrency" {
                    serde_json::json!(cap.unwrap_or(1))
                } else {
                    serde_json::json!(cap)
                };
                cfg.phases = Some(vec![serde_json::from_value(phase).unwrap()]);
                let resolved = resolve_weka_graph_phases(&cfg).unwrap();
                assert!(
                    matches!(resolved[0].kind, PhaseKind::Concurrency {concurrency} if concurrency == cap.unwrap_or(1))
                );
                assert_eq!(
                    serde_json::to_value(&resolved[1]).unwrap(),
                    serde_json::to_value(&cfg.phases.as_ref().unwrap()[0]).unwrap()
                );
            }
        }
    }

    /// Oracle `infer_legacy_phase_kind` and the reserved-name set: both name
    /// matches are exact and case-sensitive, and an explicit kind always wins.
    #[test]
    fn phase_role_resolution_matches_the_oracle_name_semantics() {
        // An explicit kind wins over any name.
        assert_eq!(
            infer_phase_role("warmup", Some(PhaseRole::Profiling)),
            Some(PhaseRole::Profiling)
        );
        assert_eq!(
            infer_phase_role("custom", Some(PhaseRole::Warmup)),
            Some(PhaseRole::Warmup)
        );
        // Canonical names infer their role when kind is omitted.
        assert_eq!(infer_phase_role("warmup", None), Some(PhaseRole::Warmup));
        assert_eq!(
            infer_phase_role("profiling", None),
            Some(PhaseRole::Profiling)
        );
        // The match is case-sensitive: case-variant and non-canonical names
        // with no kind resolve to no role.
        assert_eq!(infer_phase_role("Warmup", None), None);
        assert_eq!(infer_phase_role("PROFILING", None), None);
        assert_eq!(infer_phase_role("prewarm", None), None);

        // The reserved set pins exactly the two canonical names.
        assert_eq!(reserved_phase_role("warmup"), Some(PhaseRole::Warmup));
        assert_eq!(reserved_phase_role("profiling"), Some(PhaseRole::Profiling));
        assert_eq!(reserved_phase_role("Warmup"), None);
        assert_eq!(reserved_phase_role("PROFILING"), None);
        assert_eq!(reserved_phase_role("warmup2"), None);
    }

    #[test]
    fn concurrency_phase_flattens_type_and_common() {
        let p = Phase {
            common: PhaseCommon {
                name: "profiling".into(),
                kind: Some(PhaseRole::Profiling),
                exclude_from_results: false,
                seamless: false,
                requests: Some(1),
                sessions: None,
                duration: None,
                prefill_concurrency: None,
                grace_period: None,
                concurrency_ramp: None,
                prefill_ramp: None,
                rate_ramp: None,
                cancellation: None,
                agentic_cache_warmup_duration: None,
                warmup_requests_per_lane: None,
                agentic_warmup_grace_period: None,
                failed_request_threshold: None,
                timing_mode: None,
                adaptive_scale: None,
                rate_series: None,
            },
            kind: PhaseKind::Concurrency { concurrency: 1 },
        };
        let v = serde_json::to_value(&p).unwrap();
        assert_eq!(v["type"], serde_json::json!("concurrency"));
        assert_eq!(v["concurrency"], serde_json::json!(1));
        assert_eq!(v["name"], serde_json::json!("profiling"));
        assert_eq!(v["requests"], serde_json::json!(1));
        assert_eq!(v.get("duration"), None);
    }

    #[test]
    fn concurrency_phase_requires_the_materialized_concurrency() {
        // The materializer owns the `ConcurrencyPhase.concurrency` default of 1;
        // the wire DTO requires the resolved value.
        let raw = serde_json::json!({
            "name": "profiling",
            "type": "concurrency",
            "exclude_from_results": false,
            "seamless": false,
        });
        let error = serde_json::from_value::<Phase>(raw)
            .expect_err("omitted concurrency must be rejected on the wire");
        assert!(error.to_string().contains("concurrency"), "{error}");
    }

    #[test]
    fn fixed_schedule_phase_requires_the_materialized_auto_offset() {
        // The materializer owns the `FixedSchedulePhase.auto_offset` default of
        // `true`; the wire DTO requires the resolved value.
        let raw = serde_json::json!({
            "name": "replay",
            "type": "fixed_schedule",
            "exclude_from_results": false,
            "seamless": false,
        });
        let error = serde_json::from_value::<Phase>(raw)
            .expect_err("omitted auto_offset must be rejected on the wire");
        assert!(error.to_string().contains("auto_offset"), "{error}");
    }

    #[test]
    fn phase_rejects_unknown_fields_at_direct_decode() {
        let error = serde_json::from_value::<Phase>(serde_json::json!({
            "name": "profiling",
            "type": "concurrency",
            "unexpected": true,
        }))
        .expect_err("phase wire DTO must reject unknown fields");
        assert!(error.to_string().contains("unexpected"), "{error}");
    }

    #[test]
    fn phase_type_refusal_is_structured_and_value_free() {
        // Buffered decoding cannot let the outer tracker name `.type`, so the
        // message carries the field and expected type for the closed
        // diagnostic to recover; the authored value never appears.
        let error = serde_json::from_value::<Phase>(serde_json::json!({
            "name": "profiling",
            "type": 42,
        }))
        .expect_err("a non-string phase type must be refused");
        let message = error.to_string();
        // Absence first: a mutation that restores a value-echoing decoder must
        // fail on the canary, not on a changed message shape.
        assert!(!message.contains("42"), "{message}");
        assert_eq!(
            crate::config::decode_diagnostics::custom_field_diagnostic(&message),
            Some((Some("type".to_owned()), "expected a string".to_owned())),
            "{message}"
        );

        let missing = serde_json::from_value::<Phase>(serde_json::json!({
            "name": "profiling",
        }))
        .expect_err("a missing phase type must be refused");
        assert!(
            missing.to_string().contains("missing field `type`"),
            "{missing}"
        );

        let unknown = serde_json::from_value::<Phase>(serde_json::json!({
            "name": "profiling",
            "type": "sk-CANARY-498",
        }))
        .expect_err("an unknown phase type must be refused");
        let message = unknown.to_string();
        // Absence first: restoring `unknown phase type {other:?}` must fail on
        // the canary, not on the changed message shape.
        assert!(!message.contains("sk-CANARY-498"), "{message}");
        assert_eq!(
            crate::config::decode_diagnostics::custom_field_diagnostic(&message),
            Some((
                Some("type".to_owned()),
                "expected a known phase type".to_owned()
            )),
            "{message}"
        );
    }

    #[test]
    fn sessions_round_trip_numeric_and_full_pass_spellings() {
        for (wire, expected) in [
            (serde_json::json!(3), PhaseSessions::Count(3)),
            (serde_json::json!("all"), PhaseSessions::All),
        ] {
            let decoded: PhaseSessions = serde_json::from_value(wire).unwrap();
            assert_eq!(decoded, expected);
            assert_eq!(
                serde_json::to_value(decoded).unwrap(),
                expected_wire(expected)
            );
        }
        assert!(serde_json::from_value::<PhaseSessions>(serde_json::json!("some")).is_err());
        assert_eq!(
            serde_json::from_value::<PhaseSessions>(serde_json::json!(0)).unwrap(),
            PhaseSessions::Count(0)
        );
        for wire in [
            serde_json::json!("10"),
            serde_json::json!(-1),
            serde_json::json!(2.5),
            serde_json::json!(true),
        ] {
            let error = serde_json::from_value::<PhaseSessions>(wire)
                .expect_err("the protocol wire stays strict");
            assert!(
                !error.to_string().contains("untagged enum"),
                "visitor must name the expected sessions domain: {error}"
            );
        }
    }

    #[cfg(test)]
    fn expected_wire(sessions: PhaseSessions) -> serde_json::Value {
        match sessions {
            PhaseSessions::Count(count) => serde_json::json!(count),
            PhaseSessions::All => serde_json::json!("all"),
        }
    }
}
