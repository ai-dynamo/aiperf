// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 sweep declarations: static-coordinate identity, trial and
//! variation seed derivation, adaptive-search lowering into the planner
//! protocol, and sweep/search validation.

use crate::resolve::config::document::{
    ConfigAdaptiveDimension, ConfigAdaptiveSearch, ConfigSweep, CooldownBound, cooldown_duration,
    search_sla_key,
};
use crate::resolve::options::canonical_options::sweep::AxisBinding;
use crate::resolve::options::canonical_plan::PartialCanonicalRun;
use aiperf_core::config::model::config::BenchmarkConfig;
use aiperf_core::config::model::phase::{
    Phase, PhaseCommon, PhaseKind, PhaseRole, SlaFilter, infer_phase_role,
};
use aiperf_core::model::metrics::CATALOG;
use aiperf_core::planner_protocol::{
    Constraint, ConstraintOperator, Dimension, InitRequest, Objective, ObjectiveDirection,
    ObservationSchema, ObservationStat, PROTOCOL_VERSION,
};
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct StaticCoordinate {
    pub index: u32,
    pub label: String,
    pub dir_name: String,
    pub effective_concurrency: u32,
    pub values: Vec<(String, AxisBinding)>,
    pub variation_values: BTreeMap<String, Value>,
    /// Config-v2 finite sweeps retain their typed coordinate base so the CLI
    /// operation bag can be reapplied without JSON patching prepared runs.
    pub base_partial: Option<PartialCanonicalRun>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterSweepMode {
    Repeated,
    Independent,
}

/// SHA-256 over the seed material, first eight bytes big-endian, masked to
/// the signed 63-bit range so derived seeds stay portable onto int64-only
/// consumers. This is the oracle's `derive_variation_seed` digest step
/// in the Python planner (ai-dynamo/aiperf @ 62510dc2b).
pub fn derive_sha256_seed_63bit(material: &str) -> u64 {
    let digest = Sha256::digest(material.as_bytes());
    let mut prefix = [0_u8; 8];
    prefix.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(prefix) & ((1_u64 << 63) - 1)
}

pub fn derive_trial_seed(root_seed: u64, variation_label: &str, zero_based_trial: u32) -> u64 {
    derive_sha256_seed_63bit(&format!(
        "{root_seed}:variation:{variation_label}:trial:{zero_based_trial}"
    ))
}

/// Per-variation seed for a non-vary adaptive arm. The oracle resolves
/// `SHA-256("{root}:variation:{label}")` for adaptive iterations past the
/// plan-time seed list, and every trial of the variation shares it
/// in the Python planner (ai-dynamo/aiperf @ 62510dc2b).
pub fn derive_adaptive_variation_seed(root_seed: u64, variation_label: &str) -> u64 {
    derive_sha256_seed_63bit(&format!("{root_seed}:variation:{variation_label}"))
}

pub fn derive_static_variation_seed(root_seed: u64, variation_index: u32) -> Result<u64> {
    root_seed
        .checked_add(u64::from(variation_index))
        .context("static sweep variation seed exceeds the u64 range")
}

/// Convert one validated Config-v2 adaptive-search declaration into the
/// private helper protocol. This is shared by local profile and Kubernetes
/// controllers so neither control plane can reinterpret dimensions or
/// defaults.
pub fn adaptive_search_init_request(
    search: &ConfigAdaptiveSearch,
    seed: u64,
) -> Result<InitRequest> {
    let dimensions = search
        .search_space
        .iter()
        .map(|dimension| match dimension.kind.as_str() {
            "int" => Ok(Dimension::Int {
                path: dimension.path.clone(),
                lo: dimension.lo as i64,
                hi: dimension.hi as i64,
                log: dimension.prior == "log-uniform",
            }),
            "real" => Ok(Dimension::Float {
                path: dimension.path.clone(),
                lo: dimension.lo,
                hi: dimension.hi,
                log: dimension.prior == "log-uniform",
            }),
            _ => bail!("validated adaptive dimension kind was not lowerable"),
        })
        .collect::<Result<Vec<_>>>()?;
    let objectives = search
        .objectives
        .iter()
        .map(|objective| {
            Ok(Objective {
                name: objective.key(),
                metric: objective.metric.clone(),
                stat: observation_stat(&objective.stat)?,
                direction: match objective.direction.as_str() {
                    "maximize" => ObjectiveDirection::Maximize,
                    "minimize" => ObjectiveDirection::Minimize,
                    _ => bail!("validated adaptive objective direction was not lowerable"),
                },
                threshold: objective.threshold,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut constraints = search
        .sla_filters
        .iter()
        .map(|filter| planner_constraint(filter, None))
        .collect::<Result<Vec<_>>>()?;
    constraints.extend(
        search
            .outcome_constraints
            .iter()
            .map(|constraint| {
                let (operator, operator_key) = match constraint.op.as_str() {
                    "<=" => (ConstraintOperator::Le, "le"),
                    ">=" => (ConstraintOperator::Ge, "ge"),
                    "==" => (ConstraintOperator::Eq, "eq"),
                    _ => bail!("validated adaptive outcome constraint was not lowerable"),
                };
                Ok(Constraint {
                    key: format!(
                        "outcome:{}:{}:{}",
                        constraint.metric, operator_key, constraint.bound
                    ),
                    metric: constraint.metric.clone(),
                    stat: ObservationStat::Avg,
                    operator,
                    threshold: constraint.bound,
                    tier: None,
                })
            })
            .collect::<Result<Vec<_>>>()?,
    );
    for tier in &search.sla_tiers {
        constraints.extend(
            tier.filters
                .iter()
                .map(|filter| planner_constraint(filter, Some(&tier.label)))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let planner = resolved_adaptive_planner(search)?;
    Ok(InitRequest {
        protocol_version: PROTOCOL_VERSION,
        request_id: String::new(),
        session_id: String::new(),
        planner: planner.to_owned(),
        planner_config: adaptive_helper_config(search)?,
        seed,
        dimensions,
        observation_schema: ObservationSchema {
            objectives,
            constraints,
        },
    })
}

/// The planner the private helper is asked to run for a validated
/// adaptive-search declaration.
///
/// Two or more `slaTiers` select the shared multi-tier planner whatever the
/// authored `planner` is; the authored name only lowers to its own wire name
/// otherwise. This mirrors the oracle's `build_search_planner`, which returns
/// `MultiTierPlanner` for any sweep with two or more `sla_tiers`,
/// so selection is a function of `(planner, tier count)` and not of the
/// authored name alone.
///
/// The wire vocabulary is `{optuna, monotonic_boundary, smooth_isotonic,
/// multi_tier}`; `multi_tier` is a helper-side name the oracle never accepts as
/// an authored `SearchPlannerType`.
pub fn resolved_adaptive_planner(search: &ConfigAdaptiveSearch) -> Result<&'static str> {
    if search.sla_tiers.len() >= 2 {
        return Ok("multi_tier");
    }
    Ok(match search.planner.as_str() {
        "bayesian" | "optuna" => "optuna",
        "monotonic_sla" => "monotonic_boundary",
        "smooth_isotonic" => "smooth_isotonic",
        _ => bail!("validated adaptive planner was not lowerable"),
    })
}

pub fn adaptive_helper_config(search: &ConfigAdaptiveSearch) -> Result<BTreeMap<String, Value>> {
    Ok(match resolved_adaptive_planner(search)? {
        "optuna" => {
            // `bayesian` is the oracle's curated preset
            // (`BayesianSearchPlanner`): it replaces whatever sampler or
            // acquisition the document authored with BoTorch and qLogNEI
            // (one objective) or qLogNEHVI (several), and always allows the
            // implicit TPE fallback when the optional BoTorch stack is
            // missing. The expert `optuna` planner preserves the authored
            // values and fails closed when an explicit BoTorch is unavailable.
            let curated = search.planner == "bayesian";
            let mut config = BTreeMap::from([
                (
                    "sampler".to_owned(),
                    Value::String(if curated {
                        "botorch".to_owned()
                    } else {
                        search
                            .optuna_sampler
                            .clone()
                            .unwrap_or_else(|| "botorch".to_owned())
                    }),
                ),
                (
                    "n_initial_points".to_owned(),
                    Value::from(search.n_initial_points),
                ),
                (
                    "implicit_sampler".to_owned(),
                    Value::Bool(curated || search.optuna_sampler.is_none()),
                ),
                (
                    "terminator".to_owned(),
                    Value::String(search.optuna_terminator.clone()),
                ),
                (
                    "plateau_window".to_owned(),
                    Value::from(search.plateau_window),
                ),
                (
                    "plateau_threshold".to_owned(),
                    Value::from(search.plateau_threshold),
                ),
                (
                    "improvement_patience".to_owned(),
                    Value::from(search.improvement_patience),
                ),
                (
                    "objective_pooling".to_owned(),
                    Value::String(search.objective_pooling.clone()),
                ),
                (
                    "constraint_mode".to_owned(),
                    Value::String(search.constraint_mode.clone()),
                ),
            ]);
            let acquisition = if curated {
                Some(if search.objectives.len() == 1 {
                    "qlognei".to_owned()
                } else {
                    "qlognehvi".to_owned()
                })
            } else {
                search.optuna_acquisition.clone()
            };
            if let Some(acquisition) = acquisition {
                config.insert("acquisition".to_owned(), Value::String(acquisition));
            }
            config
        }
        "smooth_isotonic" => BTreeMap::from([
            ("target".to_owned(), Value::from(0.0)),
            ("replicates".to_owned(), Value::from(search.sla_replicates)),
            (
                "precision".to_owned(),
                Value::String(search.sla_precision.clone()),
            ),
            (
                "warmup_seconds".to_owned(),
                search.sla_warmup_seconds.map_or(Value::Null, Value::from),
            ),
        ]),
        "monotonic_boundary" => BTreeMap::from([
            ("threshold".to_owned(), Value::from(0.0)),
            (
                "stability_trials".to_owned(),
                Value::from(search.monotonic_stability_trials),
            ),
        ]),
        "multi_tier" => BTreeMap::from([
            (
                "tiers".to_owned(),
                Value::from(search.sla_tiers.len() as u64),
            ),
            (
                "precision".to_owned(),
                Value::String(search.sla_precision.clone()),
            ),
            (
                "warmup_seconds".to_owned(),
                search.sla_warmup_seconds.map_or(Value::Null, Value::from),
            ),
        ]),
        _ => bail!("validated adaptive planner was not lowerable"),
    })
}

/// Return the integer swept value used by the SLA planners' per-probe warmup.
///
/// Only smooth-isotonic and multi-tier searches consume the SLA probe knobs.
/// Both require one integer dimension during validation, so this value is also
/// the concurrency Python assigns to the injected warmup phase even when the
/// swept dimension itself controls another field.
pub fn adaptive_sla_probe_value(
    search: &ConfigAdaptiveSearch,
    parameters: &BTreeMap<String, Value>,
) -> Result<Option<i64>> {
    if !matches!(
        resolved_adaptive_planner(search)?,
        "smooth_isotonic" | "multi_tier"
    ) {
        return Ok(None);
    }
    let dimension = search
        .search_space
        .first()
        .context("validated SLA planner has no search-space dimension")?;
    let value = parameters
        .get(&dimension.path)
        .and_then(Value::as_i64)
        .with_context(|| {
            format!(
                "SLA planner proposal lacks integer value for {:?}",
                dimension.path
            )
        })?;
    Ok(Some(value))
}

fn sla_warmup_phase(concurrency: u32, duration: f64) -> Phase {
    Phase {
        common: PhaseCommon {
            name: "warmup".to_owned(),
            kind: Some(PhaseRole::Warmup),
            exclude_from_results: true,
            seamless: false,
            requests: None,
            sessions: None,
            duration: Some(duration),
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
        kind: PhaseKind::Concurrency { concurrency },
    }
}

/// Apply the oracle's per-probe SLA request budget and excluded warmup phase to
/// one fully materialized native run.
///
/// `is_first_probe` must be derived from durable proposals at earlier iteration
/// indices, not from materialization calls: Kubernetes may regenerate a child,
/// and every trial in one variation shares the same first/replicate classification.
/// The precision preset fills only an absent profiling request bound, as the
/// oracle's `_apply_sla_precision` does; any bound the resolved config already
/// carries wins. An unset warmup uses Python's 30-second base, with 60/15-second
/// first/replicate floors; zero explicitly disables warmup.
pub fn apply_adaptive_sla_probe_mutations(
    cfg: &mut BenchmarkConfig,
    search: &ConfigAdaptiveSearch,
    parameters: &BTreeMap<String, Value>,
    is_first_probe: bool,
    effective_worker_groups: Option<u32>,
) -> Result<()> {
    let Some(value) = adaptive_sla_probe_value(search, parameters)? else {
        return Ok(());
    };
    let request_target = match search.sla_precision.as_str() {
        "tight" => 10_000,
        "normal" => 1_000,
        "coarse" => 300,
        _ => bail!("validated SLA precision was not lowerable"),
    };
    let profiling_index = cfg.phases.as_deref().and_then(|phases| {
        phases.iter().position(|phase| {
            infer_phase_role(&phase.common.name, phase.common.kind) == Some(PhaseRole::Profiling)
        })
    });
    // A `source_paced` profiling phase means the run takes its arrival pace from
    // a profile, not from the phase: the validator refuses every other phase
    // kind on such a run, and the runtime refuses any request budget for a
    // lazily planned stream phase. Both mutations would therefore be rejected
    // downstream — the warmup by this function's own trailing `validate()` — so
    // applicability follows the phase kind rather than a copied format list that
    // could drift from the validator's.
    let source_paced = profiling_index.is_some_and(|index| {
        cfg.phases
            .as_ref()
            .is_some_and(|phases| matches!(phases[index].kind, PhaseKind::SourcePaced { .. }))
    });
    // Agent runs carry the same two constraints for different reasons: the
    // validator refuses *any* warmup-role phase (`validate_agent`), and a
    // controller-owned agent run refuses every phase `requests` bound because
    // requests count model calls rather than session credits. Applying either
    // mutation there would make this function emit a config its own trailing
    // `validate()` rejects, so the run's shape decides applicability here too.
    let agent_run = cfg.agent.is_some();
    // The caller may know the *effective* topology when it derives more groups
    // than the run authors — Kubernetes derives pods from the worker total and
    // stamps them after this runs. Deciding on the authored count alone would
    // inject a bound the controller then refuses, so a caller that can compute
    // the derived count passes it in; `None` means "the authored topology is
    // the effective one", which is true everywhere else.
    //
    // A derived topology only ever adds groups — `effective_worker_groups`
    // returns the authored count outright whenever it is above one — so the
    // effective count is floored at the authored count here too. Without that
    // floor a caller passing a smaller number would make `worker_groups > 1`
    // false for an agent run and inject the preset the validator refuses.
    let authored_worker_groups = cfg
        .runtime
        .as_ref()
        .map_or(1, |runtime| runtime.worker_groups);
    let worker_groups = effective_worker_groups
        .unwrap_or(authored_worker_groups)
        .max(authored_worker_groups);
    // The profile's `[load]` section owns the tree count, so a phase `requests`
    // bound would bound it from outside. The validator refuses one outright only
    // for the generated-agent worker-group form; every source-paced run is
    // skipped here so the preset cannot bound a tree count it does not own.
    let requests_bound_refused = source_paced || (agent_run && worker_groups > 1);
    // A knob must never be silently ignored, so say when an authored value
    // cannot apply. Only non-defaults are worth reporting: the absent warmup
    // and the `normal` preset are the documented defaults, and skipping them
    // leaves these runs without SLA phases.
    let skipped_run_kind = if source_paced {
        Some(
            "a source-paced run: its phases take their pace and tree count from the profile's load section",
        )
    } else if agent_run {
        Some("an agent run: agent phases refuse the warmup role")
    } else {
        None
    };
    if let Some(kind) = skipped_run_kind
        && search
            .sla_warmup_seconds
            .is_some_and(|seconds| seconds != 0.0)
    {
        tracing::warn!("slaWarmupSeconds has no effect on {kind}");
    }
    // The precision preset is skipped only where the run cannot carry a phase
    // request bound at all, so report it only there — a single-group agent run
    // still takes the preset, and claiming otherwise would be false.
    if requests_bound_refused && search.sla_precision != "normal" {
        let reason = if source_paced {
            "a source-paced run: the profile's load section owns the tree count"
        } else {
            "a controller-owned agent run: agent phases refuse request bounds"
        };
        tracing::warn!(
            "slaPrecision has no effect on {reason}, so no phase request budget is applied"
        );
    }

    let mut precision_was_applied = false;
    if let Some(index) = profiling_index {
        let requests = cfg
            .phases
            .as_ref()
            .context("profiling phases disappeared")?[index]
            .common
            .requests;
        // The oracle fills only an *absent* `requests`; any present value is
        // either the user's bound or the resolved config's own default stop
        // condition (`_converter_profiling._default_stop_condition`), and both
        // win over the precision preset.
        if requests.is_none() && !requests_bound_refused {
            cfg.phases
                .as_mut()
                .context("profiling phases disappeared")?[index]
                .common
                .requests = Some(request_target);
            precision_was_applied = true;
        }
    }
    if precision_was_applied {
        crate::resolve::options::canonical_plan::record_dynamic_path_provenance(
            cfg,
            ["phases.profiling.requests"],
        );
    }

    if search.sla_warmup_seconds != Some(0.0)
        && profiling_index.is_some()
        && !source_paced
        && !agent_run
    {
        let base = search.sla_warmup_seconds.unwrap_or(30.0);
        let floor = if is_first_probe { 60.0 } else { 15.0 };
        let concurrency = u32::try_from(value).with_context(|| {
            format!("SLA planner warmup concurrency {value} does not fit an unsigned 32-bit phase")
        })?;
        let warmup = sla_warmup_phase(concurrency, base.max(floor));
        let phases = cfg
            .phases
            .as_mut()
            .context("profiling phases disappeared")?;
        if phases
            .first()
            .is_some_and(|phase| phase.common.name == "warmup")
        {
            phases[0] = warmup;
        } else {
            phases.insert(0, warmup);
        }
        crate::resolve::options::canonical_plan::record_dynamic_path_provenance(
            cfg,
            [
                "phases.warmup.name",
                "phases.warmup.kind",
                "phases.warmup.type",
                "phases.warmup.concurrency",
                "phases.warmup.duration",
                "phases.warmup.exclude_from_results",
                "phases.warmup.seamless",
            ],
        );
    }
    aiperf_core::config::validate::validate(cfg).context("validate SLA planner probe")?;
    Ok(())
}

pub fn observation_stat(stat: &str) -> Result<ObservationStat> {
    Ok(match stat {
        "avg" => ObservationStat::Avg,
        "min" => ObservationStat::Min,
        "max" => ObservationStat::Max,
        "p1" => ObservationStat::P1,
        "p5" => ObservationStat::P5,
        "p10" => ObservationStat::P10,
        "p25" => ObservationStat::P25,
        "p50" => ObservationStat::P50,
        "p75" => ObservationStat::P75,
        "p90" => ObservationStat::P90,
        "p95" => ObservationStat::P95,
        "p99" => ObservationStat::P99,
        _ => bail!("validated adaptive observation stat was not lowerable"),
    })
}

pub fn planner_constraint(filter: &SlaFilter, tier: Option<&str>) -> Result<Constraint> {
    let key = match tier {
        Some(label) => format!("tier:{label}:{}", search_sla_key(filter)),
        None => search_sla_key(filter),
    };
    Ok(Constraint {
        key,
        metric: filter.metric_tag.clone(),
        stat: observation_stat(&filter.stat)?,
        operator: match filter.op.as_str() {
            "lt" => ConstraintOperator::Lt,
            "le" => ConstraintOperator::Le,
            "gt" => ConstraintOperator::Gt,
            "ge" => ConstraintOperator::Ge,
            _ => bail!("validated adaptive SLA operator was not lowerable"),
        },
        threshold: filter.threshold,
        tier: tier.map(str::to_owned),
    })
}

impl ConfigSweep {
    pub fn validate(&self) -> Result<()> {
        let Self::AdaptiveSearch(search) = self;
        ensure!(
            !search.planner.is_empty(),
            "adaptive_search planner must not be empty"
        );
        // The accepted names are the oracle's `SearchPlannerType` and the
        // published Config-v2 JSON schema
        // `$defs.SearchPlannerType` enum verbatim. The message names
        // them so an author who wrote `multi_tier` — which selects nothing, since
        // two or more `slaTiers` select the multi-tier planner whatever the
        // authored name is — is told what to write instead.
        // The accepted set is read from [`crate::planner_catalog`], which
        // `aiperf plugins search_planners` also projects, so the validator and
        // the introspection listing cannot drift apart.
        ensure!(
            crate::resolve::config::planner_catalog::is_search_planner(search.planner.as_str()),
            "adaptive_search planner must be {}; two or more slaTiers select the multi-tier \
             planner whatever the planner is",
            crate::resolve::config::planner_catalog::accepted_planner_list()
        );
        ensure!(
            (2..=200).contains(&search.max_iterations),
            "adaptive_search maxIterations must be between 2 and 200"
        );
        ensure!(
            search.n_initial_points > 0,
            "adaptive_search nInitialPoints must be positive"
        );
        ensure!(
            !matches!(search.planner.as_str(), "bayesian" | "optuna")
                || search.n_initial_points < search.max_iterations,
            "adaptive_search nInitialPoints must be less than maxIterations for BO planners"
        );
        ensure!(
            search.plateau_window >= 2,
            "adaptive_search plateauWindow must be at least two"
        );
        ensure!(
            search.plateau_threshold.is_finite() && search.plateau_threshold > 0.0,
            "adaptive_search plateauThreshold must be positive and finite"
        );
        ensure!(
            search.improvement_patience >= 2,
            "adaptive_search improvementPatience must be at least two"
        );
        ensure!(
            search.cooldown_seconds.is_finite() && search.cooldown_seconds >= 0.0,
            "adaptive_search.cooldownSeconds must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got {:?})",
            search.cooldown_seconds
        );
        cooldown_duration(
            search.cooldown_seconds,
            "adaptive_search.cooldownSeconds",
            CooldownBound::Duration,
        )?;
        if let Some(post_process) = &search.post_process {
            ensure!(
                !post_process.handler.trim().is_empty(),
                "adaptive_search postProcess handler must not be empty"
            );
            ensure!(
                !post_process.output_filename.is_empty(),
                "adaptive_search postProcess outputFilename must not be empty"
            );
            ensure!(
                !post_process.output_filename.contains('/')
                    && !post_process.output_filename.contains('\\'),
                "adaptive_search postProcess outputFilename must be filename-only with no path separators"
            );
            ensure!(
                !post_process.output_filename.contains('\0'),
                "adaptive_search postProcess outputFilename must not contain NUL bytes"
            );
            ensure!(
                post_process.output_filename.ends_with(".json"),
                "adaptive_search postProcess outputFilename must end in .json"
            );
            let stem =
                &post_process.output_filename[..post_process.output_filename.len() - ".json".len()];
            ensure!(
                !stem.is_empty() && !stem.chars().all(|character| character == '.'),
                "adaptive_search postProcess outputFilename must have a non-dot stem before .json"
            );
        }
        ensure!(
            search.monotonic_stability_trials >= 1,
            "adaptive_search monotonicStabilityTrials must be at least one"
        );
        ensure!(
            matches!(search.sla_precision.as_str(), "tight" | "normal" | "coarse"),
            "adaptive_search slaPrecision must be tight, normal, or coarse"
        );
        ensure!(
            search
                .sla_warmup_seconds
                .is_none_or(|value| value.is_finite() && value >= 0.0),
            "adaptive_search slaWarmupSeconds must be finite and nonnegative"
        );
        // The oracle selects `MultiTierPlanner` for any sweep declaring two or
        // more `sla_tiers`, regardless of the authored `planner`. Precision and
        // warmup are applied by the native proposal materializer for both that
        // resolved planner and smooth-isotonic; the smooth-isotonic numerical
        // policy additionally consumes the replicate budget.
        resolved_adaptive_planner(search)?;
        ensure!(
            search
                .optuna_sampler
                .as_deref()
                .is_none_or(|sampler| matches!(sampler, "tpe" | "gp" | "botorch")),
            "adaptive_search optunaSampler must be tpe, gp, or botorch"
        );
        ensure!(
            matches!(
                search.optuna_terminator.as_str(),
                "regret" | "emmr" | "none"
            ),
            "adaptive_search optunaTerminator is not supported"
        );
        ensure!(
            !search.search_space.is_empty(),
            "adaptive_search searchSpace must not be empty"
        );
        ensure!(
            !search.objectives.is_empty(),
            "adaptive_search objectives must not be empty"
        );
        let mut paths = std::collections::BTreeSet::new();
        for dimension in &search.search_space {
            ensure!(
                !dimension.path.is_empty() && paths.insert(&dimension.path),
                "adaptive_search searchSpace paths must be non-empty and unique"
            );
            validate_search_space_path(&dimension.path)?;
            ensure!(
                matches!(dimension.kind.as_str(), "int" | "real"),
                "adaptive_search searchSpace kind must be int or real"
            );
            ensure!(
                dimension.lo.is_finite() && dimension.hi.is_finite() && dimension.lo < dimension.hi,
                "adaptive_search searchSpace bounds must be finite with hi greater than lo"
            );
            ensure!(
                matches!(dimension.prior.as_str(), "uniform" | "log-uniform"),
                "adaptive_search searchSpace prior must be uniform or log-uniform"
            );
            ensure!(
                dimension.prior != "log-uniform" || dimension.lo > 0.0,
                "adaptive_search log-uniform dimensions require a positive lower bound"
            );
            validate_search_space_dimension(dimension)?;
            ensure!(
                dimension.kind != "int"
                    || (dimension.lo.fract() == 0.0 && dimension.hi.fract() == 0.0),
                "adaptive_search integer dimensions require integral bounds"
            );
            // `i64::MAX as f64` rounds to 2^63, so the upper comparison must
            // exclude 2^63 itself rather than include that rounded cast.
            ensure!(
                dimension.kind != "int"
                    || (dimension.lo >= i64::MIN as f64
                        && dimension.hi < 9_223_372_036_854_775_808.0),
                "adaptive_search dimension {:?}: integer bounds must fit the signed 64-bit Config-v2 value domain",
                dimension.path
            );
            // A declared axis carries a value grammar the typed lowering
            // enforces; a path outside the table has no declared grammar, so
            // its sampled value is checked only by the typed decode (the
            // oracle's `model_validate` after `_set_nested_value`).
            if let Some(axis) =
                crate::resolve::options::canonical_options::sweep::axis(&dimension.path)
            {
                ensure!(
                    !axis.grammar.is_integer() || dimension.kind == "int",
                    "adaptive_search path {:?} requires kind int",
                    dimension.path
                );
                ensure!(
                    dimension.lo > 0.0 || !axis.grammar.is_positive(),
                    "adaptive_search path {:?} requires a positive lower bound",
                    dimension.path
                );
            }
        }
        let mut objective_keys = std::collections::BTreeSet::new();
        for objective in &search.objectives {
            ensure!(
                !objective.metric.is_empty() && objective_keys.insert(objective.key()),
                "adaptive_search objective metric/stat pairs must be non-empty and unique"
            );
            ensure_search_metric(&objective.metric, "adaptive_search objective")?;
            ensure!(
                matches!(
                    objective.stat.as_str(),
                    "avg" | "p50" | "p90" | "p95" | "p99"
                ),
                "adaptive_search objective stat must be avg, p50, p90, p95, or p99"
            );
            ensure!(
                matches!(objective.direction.as_str(), "maximize" | "minimize"),
                "adaptive_search objective direction must be maximize or minimize"
            );
            ensure!(
                objective.threshold.is_none_or(f64::is_finite),
                "adaptive_search objective threshold must be finite"
            );
        }
        if let Some(acquisition) = &search.optuna_acquisition {
            let single_objective = matches!(
                acquisition.as_str(),
                "logei" | "qlogei" | "qnei" | "qlognei"
            );
            let multi_objective = matches!(acquisition.as_str(), "qehvi" | "qnehvi" | "qlognehvi");
            ensure!(
                single_objective || multi_objective,
                "adaptive_search optunaAcquisition is not supported"
            );
            // The curated `bayesian` preset replaces the sampler with BoTorch
            // whatever was authored, so only the expert planner is checked.
            ensure!(
                search.planner == "bayesian"
                    || search.optuna_sampler.as_deref().unwrap_or("botorch") == "botorch",
                "adaptive_search optuna acquisition requires the botorch sampler"
            );
            ensure!(
                (single_objective && search.objectives.len() == 1)
                    || (multi_objective && search.objectives.len() > 1),
                "adaptive_search optuna acquisition does not match the objective count"
            );
        }
        for constraint in &search.outcome_constraints {
            ensure_search_metric(&constraint.metric, "adaptive_search outcome constraint")?;
            ensure!(
                matches!(constraint.op.as_str(), "<=" | ">=" | "=="),
                "adaptive_search outcome constraint op must be <=, >=, or =="
            );
            ensure!(
                constraint.bound.is_finite(),
                "adaptive_search outcome constraint bound must be finite"
            );
        }
        ensure!(
            matches!(search.objective_pooling.as_str(), "mean" | "pooled"),
            "adaptive_search objectivePooling must be mean or pooled"
        );
        // Pooled aggregation only differs from mean-aggregation when the
        // underlying statistic is a percentile -- pooling means is a tautology.
        // Refuse the combination instead of silently skipping every objective
        // (see the pooled branch in the trial loop) so the user gets a clear
        // error rather than a no-op.
        ensure!(
            search.objective_pooling != "pooled"
                || search.objectives.iter().any(|objective| {
                    matches!(objective.stat.as_str(), "p50" | "p90" | "p95" | "p99")
                }),
            "adaptive_search objectivePooling pooled requires a percentile objective stat \
             (p50, p90, p95, or p99); pooling an avg stat is a no-op. Set --search-stat to a \
             percentile or drop --search-percentile-pooling"
        );
        ensure!(
            matches!(search.constraint_mode.as_str(), "penalty" | "eic"),
            "adaptive_search constraintMode must be penalty or eic"
        );
        validate_search_sla_filters(&search.sla_filters)?;
        // The private planner shim's `_ScipyPolicy.__init__` requires
        // exactly one objective and exactly one dimension for every planner it
        // backs, unconditionally. Native
        // reaches that policy for `smooth_isotonic` and for `monotonic_sla`
        // (which lowers to the shim's `monotonic_boundary`), but enforced
        // neither arity for them: the objective-count check was reachable only
        // through a declared `optunaAcquisition`, and the one-integer-dimension
        // check lived inside the `slaTiers` block. Refuse both shapes here,
        // naming the requirement, so the failure lands at validation instead of
        // at the helper boundary. This moves a native-only late failure earlier;
        // it is not oracle parity, because the oracle also admits both shapes at
        // validation and rejects them later at construction.
        // The `slaTiers` block below owns the
        // same pair for the multi-tier planner, which two or more `slaTiers`
        // select whatever the authored name is: the dimension arity
        // and the objective arity.
        if matches!(search.planner.as_str(), "smooth_isotonic" | "monotonic_sla") {
            ensure!(
                search.objectives.len() == 1,
                "adaptive_search {} requires exactly one objective (got {})",
                search.planner,
                search.objectives.len()
            );
            ensure!(
                search.search_space.len() == 1,
                "adaptive_search {} requires exactly one dimension (got {})",
                search.planner,
                search.search_space.len()
            );
            // Match the Python `monotonic_sla` and `smooth_isotonic` planners (pinned ai-dynamo/aiperf @ 62510dc2b):
            // require an integer dimension during validation. Omitting `kind`
            // selects `real`, which cannot satisfy this planner contract.
            //
            // For `smooth_isotonic` this also matters because its phase machine
            // doubles the swept value and probes integer lattice points, so a
            // real-valued domain has no defined probe sequence: the oracle
            // refuses it at construction (`SmoothIsotonicSLAPlanner.__init__`)
            // and the private policy now refuses it too, so refusing it here
            // keeps the failure legible instead of surfacing a redacted
            // `unsupported_configuration` from the helper.
            ensure!(
                search.search_space[0].kind == "int",
                "adaptive_search {} requires one integer dimension; {} supports kind='int' \
                 dimensions only; got kind={:?} on path {:?}",
                search.planner,
                search.planner,
                search.search_space[0].kind,
                search.search_space[0].path
            );
        }
        // The private planner shim refuses `planner_config.tiers < 2`,
        // so a sweep that resolves to the
        // multi-tier planner with fewer than two tiers has no valid lowering.
        // The `slaTiers` 2..=10 bound below is what enforces that: tiers are
        // either absent (the sweep resolves to its authored planner) or at least
        // two. Tier count selects the planner, so these bounds apply directly
        // to the authored tier list.
        if !search.sla_tiers.is_empty() {
            ensure!(
                (2..=10).contains(&search.sla_tiers.len()),
                "adaptive_search slaTiers must contain between 2 and 10 tiers"
            );
            let mut labels = std::collections::BTreeSet::new();
            for tier in &search.sla_tiers {
                ensure!(
                    !tier.label.trim().is_empty() && labels.insert(&tier.label),
                    "adaptive_search slaTiers labels must be non-empty and unique"
                );
                ensure!(
                    !tier.filters.is_empty(),
                    "adaptive_search slaTiers must each contain at least one filter"
                );
                validate_search_sla_filters(&tier.filters)?;
            }
            // Two or more `slaTiers` select the multi-tier planner regardless of
            // the authored `planner`. Its search space requires exactly one
            // integer dimension.
            ensure!(
                search.search_space.len() == 1 && search.search_space[0].kind == "int",
                "adaptive_search slaTiers require exactly one integer dimension"
            );
            // The same shim `_ScipyPolicy.__init__` requires exactly
            // one objective for `multi_tier` too, unconditionally.
            // The dimension arity above
            // was enforced here, but the objective arity was not, so a tiered
            // sweep with two objectives passed validation and failed only at
            // the helper boundary, redacted to a bare `unsupported_configuration`
            // (`helper_error` in `aiperf_workloads::resolve::planner`). Refuse it here,
            // naming the resolved planner, so the failure lands at validation.
            // This moves a native-only late failure earlier. It is not oracle
            // parity, and unlike the `smooth_isotonic`/`monotonic_sla` pair the
            // oracle does not reject it later either: `MultiTierPlanner.__init__`
            // never checks the objective count and silently uses `objectives[0]`,
            // so this is a native-side tightening onto the shim's requirement.
            ensure!(
                search.objectives.len() == 1,
                "adaptive_search multi_tier requires exactly one objective (got {})",
                search.objectives.len()
            );
        }
        Ok(())
    }
}

/// Field-domain rules for one adaptive search dimension, independent of its
/// input source and phase selector. The CLI parser wraps this diagnostic with
/// its authored `--search-space` entry; Config-v2 validation uses it directly.
/// These are the oracle's shared `SearchSpaceDimension._check_field_bounds`
/// rules for field bounds (ai-dynamo/aiperf @ a07eb037ce).
pub fn validate_search_space_dimension(dimension: &ConfigAdaptiveDimension) -> Result<()> {
    let path = aiperf_core::cpython_compat::repr::python_repr_str(&dimension.path);
    let segments = dimension.path.split('.').collect::<Vec<_>>();
    let field = segments.last().copied().unwrap_or_default();
    ensure!(
        field != "rate_series",
        "search-space dim {path}: rate_series is a piecewise-linear rate schedule, not a valid \
         adaptive-search dimension. Supply a fixed rate_series instead, or search rate/rate_ramp."
    );
    if field == "users" {
        ensure!(
            dimension.kind == "int",
            "search-space dim {path}: 'users' must use ':int' kind (e.g. 'users:1,50:int'), got {}.",
            aiperf_core::cpython_compat::repr::python_repr_str(&dimension.kind)
        );
        ensure!(
            dimension.lo >= 1.0,
            "search-space dim {path}: lower bound must be >= 1 (got {}).",
            aiperf_core::cpython_compat::repr::float_str(dimension.lo)
        );
    }
    if segments.ends_with(&["cancellation", "rate"]) {
        ensure!(
            dimension.lo >= 0.0 && dimension.hi <= 100.0,
            "search-space dim {path}: cancellation rate bounds must be within [0, 100] (got {}, {}).",
            aiperf_core::cpython_compat::repr::float_str(dimension.lo),
            aiperf_core::cpython_compat::repr::float_str(dimension.hi)
        );
        return Ok(());
    }
    let is_rate_ramp_duration = segments.ends_with(&["rate_ramp", "duration"]);
    ensure!(
        !((matches!(field, "rate" | "smoothness" | "rate_ramp") || is_rate_ramp_duration)
            && dimension.lo <= 0.0),
        "search-space dim {path}: lower bound must be > 0 (got {}).",
        aiperf_core::cpython_compat::repr::float_str(dimension.lo)
    );
    Ok(())
}

/// The adaptive search-space path grammar.
///
/// The oracle's `SearchSpaceDimension.path` accepts any dotted
/// `BenchmarkConfig` path; its validator only refuses structurally
/// unusable spellings and paths that target the document envelope rather
/// than the benchmark body
/// (Python `config/loader/dotted_path.py`, pinned ai-dynamo/aiperf @ 62510dc2b).
/// Bare search aliases are rewritten to their canonical phase paths at
/// decode (`document::deserialize_search_path`), so this sees the resolved
/// spelling. Whether a path names a real field is not decided here: the
/// oracle defers that to `BenchmarkConfig.model_validate` after
/// `_set_nested_value`, and so does the native lowering.
pub fn validate_search_space_path(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty(),
        "adaptive_search searchSpace path must be a non-empty string"
    );
    ensure!(
        !path.starts_with('.'),
        "adaptive_search searchSpace path {path:?} must not start with '.'"
    );
    ensure!(
        !path.ends_with('.'),
        "adaptive_search searchSpace path {path:?} must not end with '.'"
    );
    ensure!(
        !path.contains(".."),
        "adaptive_search searchSpace path {path:?} must not contain consecutive dots ('..')"
    );
    let first = path.split('.').next().unwrap_or_default();
    ensure!(
        first != "sweep",
        "adaptive_search searchSpace path {path:?} targets the sweep config itself; \
         'sweep.*' paths are not sweepable"
    );
    ensure!(
        !matches!(first, "multi_run" | "random_seed"),
        "adaptive_search searchSpace path {path:?} targets non-sweepable top-level field {first:?}"
    );
    ensure!(
        first != "benchmark",
        "adaptive_search searchSpace path {path:?} must not include the redundant 'benchmark.' \
         prefix; paths target fields under the benchmark block"
    );
    Ok(())
}

pub fn ensure_search_metric(metric: &str, owner: &str) -> Result<()> {
    ensure!(
        CATALOG.iter().any(|spec| spec.tag.as_str() == metric),
        "{owner} names unknown metric {metric:?}"
    );
    Ok(())
}

pub fn validate_search_sla_filters(filters: &[SlaFilter]) -> Result<()> {
    validate_sla_filters(filters, "adaptive_search")
}

/// Validate SLA filters against the native metric catalog and the supported
/// stat/op vocabulary. `owner` names the surface that authored them, so a
/// static sweep's refusal does not claim to come from adaptive search.
pub fn validate_sla_filters(filters: &[SlaFilter], owner: &str) -> Result<()> {
    for filter in filters {
        ensure_search_metric(&filter.metric_tag, &format!("{owner} SLA filter"))?;
        ensure!(
            matches!(
                filter.stat.as_str(),
                "avg"
                    | "min"
                    | "max"
                    | "p1"
                    | "p5"
                    | "p10"
                    | "p25"
                    | "p50"
                    | "p75"
                    | "p90"
                    | "p95"
                    | "p99"
            ),
            "{owner} SLA stat is not supported"
        );
        ensure!(
            matches!(filter.op.as_str(), "lt" | "le" | "gt" | "ge"),
            "{owner} SLA op is not supported"
        );
        ensure!(
            filter.threshold.is_finite(),
            "{owner} SLA threshold must be finite"
        );
    }
    Ok(())
}

/// Validate a non-adaptive sweep's `slaFilters` the way the oracle does.
///
/// The oracle's `SLAFilter` checks only that the tag is non-blank and defaults
/// an omitted stat to p95; it performs no metric-catalog lookup, so a tag the
/// native catalog does not know is still a valid aggregation filter. Applying
/// the adaptive-search catalog check here would refuse a config the oracle
/// accepts, so only the field-domain shape is enforced.
pub fn validate_static_sweep_sla_filters(filters: &[SlaFilter]) -> Result<()> {
    for filter in filters {
        ensure!(
            !filter.metric_tag.trim().is_empty(),
            "sweep SLA filter metricTag must be a non-empty, non-whitespace string"
        );
        validate_sla_filter_shape(filter, "sweep SLA filter")?;
    }
    Ok(())
}

/// The `SLAFilter` field-domain checks the oracle applies in every context.
fn validate_sla_filter_shape(filter: &SlaFilter, owner: &str) -> Result<()> {
    ensure!(
        matches!(
            filter.stat.as_str(),
            "avg"
                | "min"
                | "max"
                | "p1"
                | "p5"
                | "p10"
                | "p25"
                | "p50"
                | "p75"
                | "p90"
                | "p95"
                | "p99"
        ),
        "{owner} stat is not supported"
    );
    ensure!(
        matches!(filter.op.as_str(), "lt" | "le" | "gt" | "ge"),
        "{owner} op is not supported"
    );
    ensure!(
        filter.threshold.is_finite(),
        "{owner} threshold must be finite"
    );
    Ok(())
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    #[test]
    fn static_variation_seed_uses_checked_u64_arithmetic() {
        let above_i64 = i64::MAX as u64 + 5;
        assert_eq!(
            derive_static_variation_seed(above_i64, 7).expect("u64 roots are valid"),
            above_i64 + 7
        );
        assert_eq!(
            derive_static_variation_seed(u64::MAX - 1, 1).expect("the u64 boundary is valid"),
            u64::MAX
        );
        let error = derive_static_variation_seed(u64::MAX, 1)
            .expect_err("only u64 arithmetic overflow is refused");
        assert!(error.to_string().contains("u64"), "{error}");
    }
}

#[cfg(test)]
mod sla_probe_tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn search(planner: &str, precision: &str, warmup: Option<f64>) -> ConfigAdaptiveSearch {
        // `ConfigAdaptiveSearch` is the inner struct, not the `ConfigSweep`
        // enum wrapper: it denies unknown fields, so the wrapper's `type` tag
        // must not appear here.
        serde_json::from_value(json!({
            "planner": planner,
            "maxIterations": 20,
            "slaReplicates": 3,
            "slaPrecision": precision,
            "slaWarmupSeconds": warmup,
            "searchSpace": [{
                "path": "phases.profiling.concurrency", "lo": 1, "hi": 64, "kind": "int"
            }],
            "objectives": [{"metric": "output_token_throughput", "direction": "maximize"}],
            "slaFilters": [{
                "metric_tag": "time_to_first_token", "stat": "p95", "op": "le", "threshold": 200.0
            }],
            "slaTiers": if planner == "bayesian" {
                vec![
                    json!({"label": "preferred", "orderingRank": 0, "filters": [{
                        "metric_tag": "time_to_first_token", "stat": "p95", "op": "le", "threshold": 100.0
                    }]}),
                    json!({"label": "acceptable", "orderingRank": 1, "filters": [{
                        "metric_tag": "time_to_first_token", "stat": "p95", "op": "le", "threshold": 200.0
                    }]}),
                ]
            } else {
                Vec::new()
            },
        }))
        .expect("SLA probe search decodes")
    }

    fn config(requests: Option<u64>) -> BenchmarkConfig {
        let phase = serde_json::from_value(json!({
            "name": "profiling",
            "kind": "profiling",
            "type": "concurrency",
            "concurrency": 1,
            "requests": requests,
            "exclude_from_results": false,
            "seamless": false,
        }))
        .expect("profiling phase decodes");
        BenchmarkConfig {
            phases: Some(vec![phase]),
            input_config_fields: Some(BTreeSet::new()),
            ..BenchmarkConfig::default()
        }
    }

    fn parameters(value: i64) -> BTreeMap<String, Value> {
        BTreeMap::from([(
            "phases.profiling.concurrency".to_owned(),
            Value::from(value),
        )])
    }

    fn source_paced_config() -> BenchmarkConfig {
        serde_json::from_value(json!({
            "datasets": [{
                "type": "file",
                "format": "generated_agent",
                "path": "agent.toml",
                "sampling": "sequential",
                "options": {}
            }],
            "phases": [{ "name": "profiling", "type": "source_paced", "exclude_from_results": false, "seamless": false }]
        }))
        .expect("source-paced config decodes")
    }

    /// The adaptive paths retire warmup before materialization, which the SLA
    /// mutation then undoes by injecting its own phase. This pins the ordering
    /// the retirement depends on: the mutation really does add a warmup, so the
    /// post-materialization retirement is load-bearing for trial > 0.
    #[test]
    fn sla_mutation_injects_warmup_that_later_retirement_removes() {
        use aiperf_core::config::model::phase::PhaseRole;

        let mut cfg = config(None);
        let search = search("smooth_isotonic", "normal", None);
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
            .expect("the probe mutation applies");
        let has_warmup = |cfg: &BenchmarkConfig| {
            cfg.phases.as_ref().is_some_and(|phases| {
                phases
                    .iter()
                    .any(|p| p.common.kind == Some(PhaseRole::Warmup))
            })
        };
        assert!(has_warmup(&cfg), "the mutation injects a warmup phase");

        crate::resolve::options::canonical_plan::retire_warmup(
            cfg.phases.as_mut().expect("phases"),
        );
        assert!(
            !has_warmup(&cfg),
            "the retirement the adaptive paths apply afterwards removes it again"
        );
    }

    /// Source-paced runs accept only `source_paced` phases. Warmup injection
    /// must be a no-op so the proposal remains valid without a concurrency phase.
    #[test]
    fn source_paced_runs_skip_injection_and_still_validate() {
        let mut cfg = source_paced_config();
        let search = search("smooth_isotonic", "normal", None);
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
            .expect("applicability is a no-op, not a failure");
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases.len(), 1, "no warmup phase is injected: {phases:?}");
        assert_eq!(
            phases[0].common.requests, None,
            "no request bound is injected either"
        );
        aiperf_core::config::validate::validate(&cfg).expect("the run still validates");
    }

    /// The audit's three source-paced residuals, pinned directly: the profiling
    /// phase keeps no request bound, an authored valid `source_paced` warmup
    /// survives untouched, and the run materializes and validates for every
    /// `slaWarmupSeconds` setting the author can write.
    #[test]
    fn source_paced_runs_skip_injection_for_every_warmup_setting() {
        for warmup in [None, Some(0.0), Some(60.0)] {
            let mut cfg = source_paced_config();
            let search = search("smooth_isotonic", "normal", warmup);
            apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
                .expect("applicability is a no-op, not a failure");
            let phases = cfg.phases.as_ref().expect("phases");
            assert_eq!(
                phases.len(),
                1,
                "warmup {warmup:?} injects nothing: {phases:?}"
            );
            assert_eq!(
                phases[0].common.requests, None,
                "the profiling phase keeps no request bound"
            );
            aiperf_core::config::validate::validate(&cfg)
                .unwrap_or_else(|error| panic!("warmup {warmup:?} must validate: {error:#}"));
        }
    }

    /// An authored `source_paced` warmup is neither replaced nor duplicated: the
    /// concurrency injection is skipped entirely, which is what preserves it.
    #[test]
    fn source_paced_runs_preserve_an_authored_warmup() {
        let mut cfg: BenchmarkConfig = serde_json::from_value(json!({
            "datasets": [{
                "type": "file",
                "format": "generated_agent",
                "path": "agent.toml",
                "sampling": "sequential",
                "options": {}
            }],
            "phases": [
                {
                    // A source-paced warmup needs its own stop: the profile's
                    // stream duration never bounds a warmup tree, so a bare
                    // phase is refused before the mutation is reached.
                    "name": "warmup", "type": "source_paced", "duration": 30.0,
                    "exclude_from_results": true, "seamless": false
                },
                {
                    "name": "profiling", "type": "source_paced",
                    "exclude_from_results": false, "seamless": false
                }
            ]
        }))
        .expect("authored source-paced config decodes");
        let search = search("smooth_isotonic", "normal", Some(30.0));
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
            .expect("applicability is a no-op");
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases.len(), 2, "no phase is added: {phases:?}");
        assert_eq!(phases[0].common.name, "warmup");
        assert!(
            matches!(phases[0].kind, PhaseKind::SourcePaced { .. }),
            "the authored warmup keeps its kind: {:?}",
            phases[0].kind
        );
        aiperf_core::config::validate::validate(&cfg).expect("the authored run still validates");
    }

    fn agent_config(worker_groups: u32) -> BenchmarkConfig {
        serde_json::from_value(json!({
            "agent": {
                "kind": "native",
                "preset": "echo",
                "sampling": {"temperature": 0.0, "max_output_tokens": 8},
                "limits": {"model_calls": 4},
                "environment": {"kind": "none", "allow_docker": false},
                "trajectory": "summary",
                "delegation": null
            },
            "runtime": {
                "workers": 1, "workers_min": 1, "worker_groups": worker_groups,
                "ui": "none", "dispatch": "centralized"
            },
            "models": {"strategy": "round_robin", "items": [{"name": "m"}]},
            "datasets": [{"type": "agent_tasks", "source": {"instructions": "tasks.jsonl"}}],
            "phases": [{
                "name": "profiling", "type": "concurrency", "concurrency": 1, "duration": 30.0,
                "exclude_from_results": false, "seamless": false
            }]
        }))
        .expect("agent config decodes")
    }

    /// An agent run refuses every warmup-role phase, so injecting one would
    /// make the mutator's own `validate()` reject the run; agent runs skip the
    /// injected warmup.
    #[test]
    fn agent_runs_skip_the_injected_warmup_and_still_validate() {
        let mut cfg = agent_config(1);
        let search = search("smooth_isotonic", "normal", None);
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
            .unwrap_or_else(|error| panic!("agent warmup must be skipped: {error:#}"));
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases.len(), 1, "no warmup phase is added: {phases:?}");
        aiperf_core::config::validate::validate(&cfg).expect("the agent run still validates");
    }

    /// A controller-owned agent run refuses every phase `requests` bound, so the
    /// precision preset must not fill one there.
    #[test]
    fn multi_group_agent_runs_skip_the_request_bound_and_still_validate() {
        let mut cfg = agent_config(2);
        let search = search("smooth_isotonic", "tight", Some(0.0));
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
            .unwrap_or_else(|error| panic!("agent request bound must be skipped: {error:#}"));
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases[0].common.requests, None, "no bound is injected");
        aiperf_core::config::validate::validate(&cfg).expect("the agent run still validates");
    }

    /// The effective count is floored at the authored count. A caller that
    /// reports fewer groups than the run authored is the one way to make
    /// `worker_groups > 1` false for a run that really is controller-owned, and
    /// that would inject the preset the validator then refuses.
    #[test]
    fn an_effective_count_below_the_authored_count_still_skips_the_request_bound() {
        for (authored, effective) in [(1, 3), (2, 1), (4, 2)] {
            let mut cfg = agent_config(authored);
            let search = search("smooth_isotonic", "tight", Some(0.0));
            apply_adaptive_sla_probe_mutations(
                &mut cfg,
                &search,
                &parameters(4),
                true,
                Some(effective),
            )
            .unwrap_or_else(|error| {
                panic!("authored {authored}, effective {effective}: {error:#}")
            });
            let phases = cfg.phases.as_ref().expect("phases");
            assert_eq!(
                phases[0].common.requests, None,
                "no bound is injected for authored {authored}, effective {effective}"
            );
            aiperf_core::config::validate::validate(&cfg).unwrap_or_else(|error| {
                panic!("authored {authored}, effective {effective}: {error:#}")
            });
        }
    }

    /// The worker-group form refuses any phase `requests` bound, because each
    /// group partitions the plan itself. The precision preset must not create
    /// one.
    #[test]
    fn source_paced_runs_with_worker_groups_skip_the_request_bound() {
        let mut cfg = source_paced_config();
        cfg.runtime = Some(
            serde_json::from_value(
                json!({ "workers": 1, "workers_min": 1, "worker_groups": 2, "ui": "none" }),
            )
            .expect("runtime decodes"),
        );
        let search = search("smooth_isotonic", "tight", Some(0.0));
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(4), true, None)
            .expect("applicability is a no-op, not a failure");
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases[0].common.requests, None, "no bound is injected");
        aiperf_core::config::validate::validate(&cfg).expect("the run still validates");
    }

    #[test]
    fn sla_precision_and_warmup_follow_first_and_replicate_probe_floors() {
        let search = search("smooth_isotonic", "tight", Some(1.5));
        let mut first = config(None);
        apply_adaptive_sla_probe_mutations(&mut first, &search, &parameters(4), true, None)
            .expect("first probe materializes");
        let phases = first.phases.as_ref().expect("phases");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].common.name, "warmup");
        assert_eq!(phases[0].common.kind, Some(PhaseRole::Warmup));
        assert!(phases[0].common.exclude_from_results);
        assert_eq!(phases[0].common.duration, Some(60.0));
        assert!(matches!(
            phases[0].kind,
            PhaseKind::Concurrency { concurrency: 4 }
        ));
        assert_eq!(phases[1].common.requests, Some(10_000));

        let mut replicate = config(None);
        apply_adaptive_sla_probe_mutations(&mut replicate, &search, &parameters(4), false, None)
            .expect("replicate materializes");
        let phases = replicate.phases.as_ref().expect("phases");
        assert_eq!(phases[0].common.duration, Some(15.0));
        assert_eq!(phases[1].common.requests, Some(10_000));
    }

    /// The oracle's `_apply_sla_precision` fills only an absent `requests`. A
    /// resolved config that already carries a bound — the user's, or the
    /// converter's own default stop condition, which native lowers as ten
    /// requests — keeps it.
    #[test]
    fn sla_precision_preserves_every_present_request_bound() {
        let search = search("smooth_isotonic", "tight", Some(0.0));
        for present in [10_u64, 7] {
            let mut cfg = config(Some(present));
            apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(2), true, None)
                .expect("present request bound wins");
            let phases = cfg.phases.as_ref().expect("phases");
            assert_eq!(phases.len(), 1);
            assert_eq!(phases[0].common.requests, Some(present));
        }
    }

    #[test]
    fn sla_warmup_zero_disables_injection_and_unset_uses_the_default_base() {
        let mut search = search("smooth_isotonic", "coarse", Some(0.0));
        let mut cfg = config(Some(7));
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(2), true, None)
            .expect("zero disables warmup");
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0].common.requests, Some(7));

        search.sla_warmup_seconds = None;
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(2), true, None)
            .expect("default warmup is injected");
        assert_eq!(
            cfg.phases.as_ref().expect("phases")[0].common.duration,
            Some(60.0)
        );
        assert_eq!(
            cfg.phases.as_ref().expect("phases")[1].common.requests,
            Some(7)
        );
    }

    #[test]
    fn multi_tier_uses_the_same_precision_and_warmup_mutations() {
        let search = search("bayesian", "coarse", Some(90.0));
        let mut cfg = config(None);
        apply_adaptive_sla_probe_mutations(&mut cfg, &search, &parameters(8), false, None)
            .expect("multi-tier probe materializes");
        let phases = cfg.phases.as_ref().expect("phases");
        assert_eq!(phases[0].common.duration, Some(90.0));
        assert!(phases[0].common.exclude_from_results);
        assert_eq!(phases[1].common.requests, Some(300));
    }
}

/// Oracle `BayesianSearchPlanner` (`search_planner/bayesian.py:54-63`): the
/// `bayesian` planner is a curated preset. It overrides `optuna_sampler` to
/// `botorch` and `optuna_acquisition` to qLogNEI (one objective) or qLogNEHVI
/// (several) whatever the document authored, and always allows the implicit
/// TPE fallback when the optional BoTorch stack is missing. Callers who want to
/// choose a sampler or acquisition use the `optuna` planner instead.
#[cfg(test)]
mod curated_preset_tests {
    use super::*;
    use serde_json::json;

    fn search(planner: &str, objectives: usize, extra: Value) -> ConfigAdaptiveSearch {
        let objectives = vec![
            json!({"metric": "output_token_throughput", "direction": "maximize"}),
            json!({"metric": "request_latency", "direction": "minimize"}),
        ]
        .into_iter()
        .take(objectives)
        .collect::<Vec<_>>();
        let mut document = json!({
            "planner": planner,
            "maxIterations": 20,
            "searchSpace": [{
                "path": "phases.profiling.concurrency", "lo": 1, "hi": 64, "kind": "int"
            }],
            "objectives": objectives,
        });
        document
            .as_object_mut()
            .expect("search document is an object")
            .extend(extra.as_object().cloned().expect("extra is an object"));
        serde_json::from_value(document).expect("curated preset search decodes")
    }

    #[test]
    fn authored_sampler_and_acquisition_do_not_override_the_curated_preset() {
        let config = adaptive_helper_config(&search(
            "bayesian",
            1,
            json!({"optunaSampler": "tpe", "optunaAcquisition": "qnei"}),
        ))
        .expect("lower the bayesian preset");
        assert_eq!(config["sampler"], json!("botorch"));
        assert_eq!(config["acquisition"], json!("qlognei"));
        assert_eq!(config["implicit_sampler"], json!(true));
    }

    #[test]
    fn an_authored_botorch_sampler_keeps_the_curated_tpe_fallback() {
        let config =
            adaptive_helper_config(&search("bayesian", 1, json!({"optunaSampler": "botorch"})))
                .expect("lower the bayesian preset");
        assert_eq!(config["sampler"], json!("botorch"));
        assert_eq!(
            config["implicit_sampler"],
            json!(true),
            "the curated preset always allows the implicit TPE fallback"
        );
    }

    #[test]
    fn the_preset_selects_qlognehvi_for_several_objectives() {
        let config = adaptive_helper_config(&search("bayesian", 2, json!({})))
            .expect("lower the bayesian preset");
        assert_eq!(config["sampler"], json!("botorch"));
        assert_eq!(config["acquisition"], json!("qlognehvi"));
        assert_eq!(config["implicit_sampler"], json!(true));
    }

    /// The expert `optuna` planner preserves what the document authored: an
    /// explicit sampler is not replaced and does not silently fall back.
    #[test]
    fn the_optuna_planner_preserves_an_authored_sampler_without_fallback() {
        let config = adaptive_helper_config(&search("optuna", 1, json!({"optunaSampler": "tpe"})))
            .expect("lower the optuna planner");
        assert_eq!(config["sampler"], json!("tpe"));
        assert_eq!(config["implicit_sampler"], json!(false));
        assert!(!config.contains_key("acquisition"));
    }
}
