// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 sampling sweeps: the authored QMC sampling declaration, its
//! design provenance and the sweep path grammar.

use crate::resolve::config::document::{
    ConfigPostProcess, CooldownBound, cooldown_duration, validate_config_post_process,
};
use crate::resolve::config::materialize::MaterializedStaticCoordinate;
use crate::resolve::config::sweep::{ParameterSweepMode, validate_static_sweep_sla_filters};
use crate::resolve::options::canonical_options::sweep::normalize_search_path;
use aiperf_core::config::model::phase::SlaFilter;
use aiperf_core::planner_protocol::qmc::{
    QMC_MAX_COORDINATES, QMC_MAX_DIMENSIONS, QMC_MAX_SEED_DIGITS, QMC_MAX_SOBOL_DIMENSIONS,
    QmcGenerationMode,
};
use aiperf_macros::ConfigDecodeKeys;
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(ConfigDecodeKeys, Clone, Debug, Deserialize, Serialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct SamplingDimension {
    pub path: String,
    #[serde(default)]
    pub lo: Option<f64>,
    #[serde(default)]
    pub hi: Option<f64>,
    #[serde(default = "default_sampling_scale")]
    pub scale: String,
    #[serde(default = "default_sampling_kind")]
    pub kind: String,
    #[serde(default)]
    pub choices: Option<Vec<Value>>,
}

#[derive(Clone, Debug)]
pub enum SamplingEngine {
    Sobol { scramble: bool },
    LatinHypercube { optimization: Option<String> },
}

#[derive(Clone, Debug)]
pub struct StaticSweepControls {
    pub cooldown_seconds: f64,
    pub sla_filters: Vec<SlaFilter>,
    pub post_process: Option<ConfigPostProcess>,
    pub recipe_name: Option<String>,
    pub iteration_order: ParameterSweepMode,
    pub same_seed: bool,
}

#[derive(Clone, Debug)]
pub struct SamplingSweep {
    pub type_name: String,
    pub samples: usize,
    pub seed: Option<String>,
    pub dimensions: Vec<SamplingDimension>,
    pub label_format: String,
    pub engine: SamplingEngine,
    pub controls: StaticSweepControls,
}

#[derive(Clone, Debug, Serialize)]
pub struct SamplingDesign {
    #[serde(rename = "type")]
    pub type_name: String,
    pub samples: usize,
    pub seed: Option<JsonDecimal>,
    pub scramble: Option<bool>,
    pub optimization: Option<String>,
    pub dimensions: Vec<SamplingDimension>,
    pub samples_mapped: Vec<Vec<Value>>,
    #[serde(skip)]
    pub provenance: SamplingDesignProvenance,
}

#[derive(Clone, Debug)]
pub struct JsonDecimal(pub String);

impl Serialize for JsonDecimal {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serde_json::value::RawValue::from_string(self.0.clone())
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SamplingDesignProvenance {
    pub build_identity: String,
    pub dependencies: BTreeMap<String, String>,
    pub digest: String,
    pub mode: QmcGenerationMode,
}

#[derive(Clone, Debug)]
pub struct MaterializedSamplingSweep {
    pub coordinates: Vec<MaterializedStaticCoordinate>,
    pub design: SamplingDesign,
}

pub fn default_sampling_scale() -> String {
    "linear".to_owned()
}

pub fn default_sampling_kind() -> String {
    "real".to_owned()
}

pub fn parse_sampling_seed(value: &Value) -> Result<String> {
    let seed = value
        .as_str()
        .map(str::to_owned)
        .or_else(|| value.as_number().map(ToString::to_string))
        .context("sampling sweep seed must be a non-negative integer")?;
    ensure!(
        !seed.is_empty()
            && seed.len() <= QMC_MAX_SEED_DIGITS
            && seed.bytes().all(|byte| byte.is_ascii_digit())
            && (seed == "0" || !seed.starts_with('0')),
        "sampling sweep seed must be a canonical non-negative decimal integer within the qmc/v1 frame bound"
    );
    Ok(seed)
}

pub fn parse_sampling_sweep(authored: &Value) -> Result<SamplingSweep> {
    let fields = authored.as_object().context("sweep: must be a mapping")?;
    let type_name = fields
        .get("type")
        .and_then(Value::as_str)
        .context("sweep.type: must be a string")?;
    let allowed = match type_name {
        "sobol" => [
            "type",
            "samples",
            "seed",
            "dimensions",
            "label_format",
            "labelFormat",
            "scramble",
            "cooldown_seconds",
            "cooldownSeconds",
            "sla_filters",
            "slaFilters",
            "post_process",
            "postProcess",
            "recipe_name",
            "recipeName",
            "iteration_order",
            "iterationOrder",
            "same_seed",
            "sameSeed",
        ]
        .as_slice(),
        "latin_hypercube" => [
            "type",
            "samples",
            "seed",
            "dimensions",
            "label_format",
            "labelFormat",
            "optimization",
            "cooldown_seconds",
            "cooldownSeconds",
            "sla_filters",
            "slaFilters",
            "post_process",
            "postProcess",
            "recipe_name",
            "recipeName",
            "iteration_order",
            "iterationOrder",
            "same_seed",
            "sameSeed",
        ]
        .as_slice(),
        other => bail!("unknown sweep type {other:?}"),
    };
    for key in fields.keys() {
        ensure!(
            allowed.contains(&key.as_str()),
            "{type_name} sweep: unknown field {key:?}"
        );
    }
    // The sampling-sweep hand reads take the same pydantic-lax coercion the
    // typed leaves get (the oracle's sweep fields are plain lax-mode
    // int/float/bool): numeric strings and integral floats coerce.
    let samples = fields
        .get("samples")
        .and_then(|value| {
            crate::resolve::options::config::yaml_value::lax_int_value(value)
                .and_then(|v| u64::try_from(v).ok())
        })
        .context("sampling sweep samples must be an integer")?;
    ensure!(
        (2..=1_048_576).contains(&samples),
        "sampling sweep samples must be between 2 and 1048576"
    );
    let seed = fields
        .get("seed")
        .filter(|value| !value.is_null())
        .map(parse_sampling_seed)
        .transpose()?;
    let mut dimensions = fields
        .get("dimensions")
        .cloned()
        .context("sampling sweep requires dimensions")
        .and_then(|value| {
            crate::resolve::options::config::yaml_value::decode_tree::<Vec<SamplingDimension>>(
                &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                    value,
                ),
            )
            .context("decode sampling sweep dimensions")
        })?;
    ensure!(
        !dimensions.is_empty(),
        "sampling sweep dimensions must not be empty"
    );
    let max_dimensions = if type_name == "sobol" {
        QMC_MAX_SOBOL_DIMENSIONS
    } else {
        QMC_MAX_DIMENSIONS
    };
    ensure!(
        dimensions.len() <= max_dimensions,
        "{type_name} sweep supports at most {max_dimensions} dimensions"
    );
    let coordinate_count = (samples as usize)
        .checked_mul(dimensions.len())
        .context("sampling sweep coordinate volume overflows")?;
    ensure!(
        coordinate_count <= QMC_MAX_COORDINATES,
        "sampling sweep coordinate volume exceeds the qmc/v1 limit of {QMC_MAX_COORDINATES}"
    );
    let mut paths = BTreeSet::new();
    for dimension in &mut dimensions {
        dimension.path = validate_sampling_dimension_path(&dimension.path)?;
        ensure!(
            paths.insert(dimension.path.clone()),
            "sampling sweep dimensions must have unique paths; duplicate {:?}",
            dimension.path
        );
        ensure!(
            matches!(dimension.scale.as_str(), "linear" | "log"),
            "sampling dimension {:?}: scale must be linear or log",
            dimension.path
        );
        ensure!(
            matches!(dimension.kind.as_str(), "int" | "real"),
            "sampling dimension {:?}: kind must be int or real",
            dimension.path
        );
        ensure!(
            dimension.lo.is_some() == dimension.hi.is_some(),
            "sampling dimension {:?}: lo and hi must be set together",
            dimension.path
        );
        let has_range = dimension.lo.is_some();
        let has_choices = dimension
            .choices
            .as_ref()
            .is_some_and(|choices| !choices.is_empty());
        ensure!(
            has_range != has_choices,
            "sampling dimension {:?}: provide either (lo, hi) or choices, not both/neither",
            dimension.path
        );
        if let Some(choices) = &dimension.choices {
            ensure!(
                !choices.is_empty(),
                "sampling dimension {:?}: choices must not be empty",
                dimension.path
            );
            ensure!(
                choices.iter().all(is_scalar_json),
                "sampling dimension {:?}: choices must contain scalar values",
                dimension.path
            );
            ensure!(
                choices.iter().all(is_finite_json_number),
                "sampling dimension {:?}: choices must contain finite numeric values",
                dimension.path
            );
        }
        if let (Some(lo), Some(hi)) = (dimension.lo, dimension.hi) {
            ensure!(
                lo.is_finite() && hi.is_finite(),
                "sampling dimension {:?}: lo/hi must be finite",
                dimension.path
            );
            ensure!(
                hi > lo,
                "sampling dimension {:?}: hi must be greater than lo",
                dimension.path
            );
            ensure!(
                dimension.scale != "log" || lo > 0.0,
                "sampling dimension {:?}: log scale requires lo > 0",
                dimension.path
            );
            if dimension.kind == "int" {
                ensure!(
                    lo.ceil() <= hi.floor(),
                    "sampling dimension {:?}: integer range contains no integers",
                    dimension.path
                );
                ensure!(
                    lo.ceil() >= i64::MIN as f64 && hi.floor() < 9_223_372_036_854_775_808.0,
                    "sampling dimension {:?}: integer ranges must fit the signed 64-bit Config-v2 value domain",
                    dimension.path
                );
            }
        }
    }
    let label_format = fields
        .get("label_format")
        .or_else(|| fields.get("labelFormat"))
        .and_then(Value::as_str)
        .unwrap_or("index");
    ensure!(
        matches!(label_format, "index" | "kv"),
        "sampling sweep label_format must be index or kv"
    );
    let engine = match type_name {
        "sobol" => {
            let scramble = fields
                .get("scramble")
                .map(|value| {
                    crate::resolve::options::config::yaml_value::lax_bool_value(value)
                        .context("sobol sweep scramble must be a boolean")
                })
                .transpose()?
                .unwrap_or(true);
            SamplingEngine::Sobol { scramble }
        }
        "latin_hypercube" => {
            let optimization = fields
                .get("optimization")
                .filter(|value| !value.is_null())
                .map(|value| {
                    value
                        .as_str()
                        .context("latin_hypercube optimization must be null, random-cd, or lloyd")
                        .map(str::to_owned)
                })
                .transpose()?;
            ensure!(
                optimization
                    .as_deref()
                    .is_none_or(|value| matches!(value, "random-cd" | "lloyd")),
                "latin_hypercube optimization must be null, random-cd, or lloyd"
            );
            SamplingEngine::LatinHypercube {
                optimization: if fields.contains_key("optimization") {
                    optimization
                } else {
                    Some("random-cd".to_owned())
                },
            }
        }
        other => bail!("unknown sampling sweep type {other:?}"),
    };
    let controls = parse_static_sweep_controls(authored, "sampling sweep")?;
    Ok(SamplingSweep {
        type_name: type_name.to_owned(),
        samples: samples as usize,
        seed,
        dimensions,
        label_format: label_format.to_owned(),
        engine,
        controls,
    })
}

/// Parse the `_SweepBase`/`_GridSweepBase` control block shared by every
/// non-adaptive sweep variant: `cooldownSeconds`, `slaFilters`,
/// `postProcess`, `recipeName`, `iterationOrder`, and `sameSeed`.
///
/// The oracle declares these on `_SweepBase`
/// (the Python sweep config module), inherited by grid, zip,
/// scenarios, and the QMC sampling sweeps, and applies `sla_filters` at
/// aggregation time (the Python sweep aggregator).
/// Every authored sweep type therefore resolves the block the same way;
/// `noun` names the owning sweep in diagnostics.
/// Canonicalize one authored sweep mode the way the oracle's `SweepMode`
/// `CaseInsensitiveStrEnum` does (the Python base-enums module):
/// lowercase and fold dashes to underscores. The YAML `iterationOrder` field
/// and the `--parameter-sweep-mode` flag name the same enum, so both must
/// accept the same spellings.
pub fn canonical_sweep_mode(value: &str) -> String {
    value.to_ascii_lowercase().replace('-', "_")
}

pub fn parse_static_sweep_controls(authored: &Value, noun: &str) -> Result<StaticSweepControls> {
    let fields = authored.as_object().context("sweep: must be a mapping")?;
    let cooldown_seconds = fields
        .get("cooldown_seconds")
        .or_else(|| fields.get("cooldownSeconds"))
        .map(|value| {
            crate::resolve::options::config::yaml_value::lax_float_value(value)
                .with_context(|| format!("{noun} cooldownSeconds must be a number"))
        })
        .transpose()?
        .unwrap_or(0.0);
    ensure!(
        cooldown_seconds.is_finite() && cooldown_seconds >= 0.0,
        "{noun}.cooldownSeconds must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got {cooldown_seconds:?})"
    );
    cooldown_duration(
        cooldown_seconds,
        &format!("{noun}.cooldownSeconds"),
        CooldownBound::Duration,
    )?;
    let sla_filters = fields
        .get("sla_filters")
        .or_else(|| fields.get("slaFilters"))
        .map(|authored| parse_sla_filters(authored, noun))
        .transpose()?
        .unwrap_or_default();
    // A non-adaptive sweep's `slaFilters` are the oracle's plain `SLAFilter`
    // list: it checks only that the tag is non-blank and defaults an omitted
    // stat to p95, with no metric-catalog lookup. The catalog check belongs to
    // the adaptive-search planner, which must gate on a real metric.
    validate_static_sweep_sla_filters(&sla_filters)?;
    let post_process = fields
        .get("post_process")
        .or_else(|| fields.get("postProcess"))
        .filter(|value| !value.is_null())
        .cloned()
        .map(|value| {
            crate::resolve::options::config::yaml_value::decode_tree::<ConfigPostProcess>(
                &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                    value,
                ),
            )
            .with_context(|| format!("decode {noun} postProcess"))
        })
        .transpose()?;
    if let Some(post_process) = &post_process {
        validate_config_post_process(noun, post_process)?;
    }
    let recipe_name = fields
        .get("recipe_name")
        .or_else(|| fields.get("recipeName"))
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_str()
                .with_context(|| format!("{noun} recipeName must be a string"))
                .map(str::to_owned)
        })
        .transpose()?;
    let iteration_order = fields
        .get("iteration_order")
        .or_else(|| fields.get("iterationOrder"))
        .map(|value| {
            let value = value
                .as_str()
                .with_context(|| format!("{noun} iterationOrder must be a string"))?;
            // The oracle's `SweepMode` is a `CaseInsensitiveStrEnum` whose
            // `_missing_` lowercases and folds dashes to underscores before
            // lookup (the Python base-enums module), so
            // `Independent` and `INDEPENDENT` are the same authored order. The
            // `--parameter-sweep-mode` flag names the same enum and is
            // canonicalized the same way.
            match canonical_sweep_mode(value).as_str() {
                "repeated" => Ok(ParameterSweepMode::Repeated),
                "independent" => Ok(ParameterSweepMode::Independent),
                _ => bail!("{noun} iterationOrder must be repeated or independent"),
            }
        })
        .transpose()?
        .unwrap_or(ParameterSweepMode::Repeated);
    let same_seed = fields
        .get("same_seed")
        .or_else(|| fields.get("sameSeed"))
        .map(|value| {
            crate::resolve::options::config::yaml_value::lax_bool_value(value)
                .with_context(|| format!("{noun} sameSeed must be a boolean"))
        })
        .transpose()?
        .unwrap_or(false);
    Ok(StaticSweepControls {
        cooldown_seconds,
        sla_filters,
        post_process,
        recipe_name,
        iteration_order,
        same_seed,
    })
}

/// Decode one authored `slaFilters` list for a non-adaptive sweep. `owner`
/// names the surface in diagnostics.
pub fn parse_sweep_sla_filters(authored: &Value, owner: &str) -> Result<Vec<SlaFilter>> {
    parse_sla_filters(authored, owner)
}

fn parse_sla_filters(authored: &Value, noun: &str) -> Result<Vec<SlaFilter>> {
    let mut authored = authored.clone();
    let filters = authored
        .as_array_mut()
        .with_context(|| format!("{noun} slaFilters must be an array"))?;
    for filter in filters {
        let filter = filter
            .as_object_mut()
            .with_context(|| format!("{noun} slaFilters entries must be mappings"))?;
        if let Some(metric) = filter.remove("metricTag") {
            ensure!(
                !filter.contains_key("metric_tag"),
                "{noun} SLA filter authors metricTag twice"
            );
            filter.insert("metric_tag".to_owned(), metric);
        }
        // The oracle's `SLAFilter.stat` defaults to `p95`
        // (the Python adaptive sweep config), so an omitted stat is
        // the 95th percentile rather than a decode error.
        filter
            .entry("stat".to_owned())
            .or_insert_with(|| Value::from("p95"));
    }
    crate::resolve::options::config::yaml_value::decode_tree(
        &crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(authored),
    )
    .with_context(|| format!("decode {noun} slaFilters"))
}

/// Validate and canonicalize a sweep dot-path, mirroring the oracle's
/// `_validate_dotted_path`: a bare phase-field
/// alias rewrites to its canonical `phases.profiling.X` form
/// (`normalize_search_path`), empty dotted segments are rejected,
/// `sweep`/`multi_run`/`random_seed` first segments are non-sweepable, and the
/// redundant `benchmark.` prefix is refused. The returned canonical path is
/// what coordinates, variation labels, and audit artifacts carry.
pub fn resolve_sweep_dot_path(path: &str, noun: &str) -> Result<String> {
    let path = normalize_search_path(path);
    ensure!(!path.is_empty(), "{noun} path must not be empty");
    ensure!(
        !path.starts_with('.') && !path.ends_with('.') && !path.contains(".."),
        "{noun} path {path:?} must contain non-empty dotted segments"
    );
    let first = path.split('.').next().unwrap_or_default();
    ensure!(
        !matches!(first, "sweep" | "multi_run" | "random_seed"),
        "{noun} path {path:?} targets non-sweepable top-level field {first:?}"
    );
    ensure!(
        first != "benchmark",
        "{noun} path {path:?} must not include the redundant benchmark prefix"
    );
    Ok(path.to_owned())
}

pub fn validate_sampling_dimension_path(path: &str) -> Result<String> {
    resolve_sweep_dot_path(path, "sampling dimension")
}

pub fn resolve_static_sweep_parameter_path(path: &str) -> Result<String> {
    resolve_sweep_dot_path(path, "static sweep parameter")
}

pub fn is_scalar_json(value: &Value) -> bool {
    matches!(
        value,
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_)
    )
}

pub fn is_finite_json_number(value: &Value) -> bool {
    value.as_f64().is_none_or(f64::is_finite)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The oracle's `_SWEEP_PATH_ALIASES` table: every bare sweep spelling
    /// `_resolve_path_alias` rewrites,
    /// and the canonical path it becomes. All four sweep surfaces (grid, zip,
    /// QMC, adaptive) resolve their spellings through this same table, so a
    /// divergence here is a parity break in every one of them (pinned ai-dynamo/aiperf @ 62510dc2b).
    const ORACLE_SWEEP_PATH_ALIASES: &[(&str, &str)] = &[
        ("concurrency", "phases.profiling.concurrency"),
        (
            "prefill_concurrency",
            "phases.profiling.prefill_concurrency",
        ),
        ("rate", "phases.profiling.rate"),
        ("requests", "phases.profiling.requests"),
        ("duration", "phases.profiling.duration"),
        ("sessions", "phases.profiling.sessions"),
        ("users", "phases.profiling.users"),
        ("smoothness", "phases.profiling.smoothness"),
        ("grace_period", "phases.profiling.grace_period"),
        ("concurrency_ramp", "phases.profiling.concurrency_ramp"),
        ("prefill_ramp", "phases.profiling.prefill_ramp"),
        ("rate_ramp", "phases.profiling.rate_ramp"),
        ("rate_series", "phases.profiling.rate_series"),
    ];

    /// The oracle's `_validate_dotted_path` rejection matrix
    /// (the Python dotted-path loader): the empty path, a
    /// leading dot, a trailing dot, consecutive dots, the non-sweepable
    /// envelope first segments, and the redundant `benchmark.` prefix.
    const ORACLE_REJECTED_PATHS: &[&str] = &[
        "",
        ".phases.profiling.rate",
        "phases.profiling.rate.",
        "phases..rate",
        "sweep.type",
        "multi_run.numRuns",
        "random_seed",
        "random_seed.x",
        "benchmark.phases.profiling.rate",
        // Bare first segments: the oracle rejects these on the first-segment
        // rule alone, with no dot to inspect.
        "sweep",
        "multi_run",
        "benchmark",
    ];

    /// The resolved parameter paths of a static grid/zip sweep.
    fn static_paths(kind: &str, path: &str) -> Result<Vec<String>> {
        let mut parameters = serde_json::Map::new();
        parameters.insert(path.to_owned(), json!([1]));
        let coordinates = crate::resolve::config::materialize::static_sweep_coordinates(&json!({
            "type": kind,
            "parameters": Value::Object(parameters),
        }))?;
        let mut resolved = Vec::new();
        for coordinate in coordinates {
            resolved.extend(coordinate.values.into_keys());
        }
        Ok(resolved)
    }

    /// The resolved dimension paths of a QMC sampling sweep.
    fn sampling_paths(kind: &str, path: &str) -> Result<Vec<String>> {
        let sweep = parse_sampling_sweep(&json!({
            "type": kind,
            "samples": 2,
            "dimensions": [{"path": path, "lo": 1, "hi": 2}],
        }))?;
        Ok(sweep
            .dimensions
            .into_iter()
            .map(|dimension| dimension.path)
            .collect())
    }

    /// One adaptive dimension decoded and validated through the production
    /// Config-v2 sweep entry.
    fn adaptive_dimension(
        path: &str,
        lo: f64,
        hi: f64,
        kind: &str,
    ) -> Result<crate::resolve::config::document::ConfigAdaptiveSearch> {
        crate::resolve::config::analysis::decode_adaptive_search(Some(&json!({
            "type": "adaptive_search",
            "maxIterations": 6,
            "searchSpace": [{"path": path, "lo": lo, "hi": hi, "kind": kind}],
            "objectives": [{"metric": "output_token_throughput", "direction": "maximize"}],
        })))?
        .context("adaptive_search sweep decodes")
    }

    /// The resolved dimension paths of an adaptive search, decoded and
    /// validated through the production sweep entry.
    fn adaptive_paths(kind: &str, path: &str) -> Result<Vec<String>> {
        Ok(adaptive_dimension(path, 1.0, 2.0, kind)?
            .search_space
            .into_iter()
            .map(|dimension| dimension.path)
            .collect())
    }

    #[test]
    fn adaptive_field_bounds_match_the_oracle_for_every_phase_and_source() {
        let cases = [
            ("rate", 0.0, 10.0, "real", "lower bound must be > 0"),
            ("smoothness", 0.0, 10.0, "real", "lower bound must be > 0"),
            ("rate_ramp", 0.0, 10.0, "real", "lower bound must be > 0"),
            (
                "rate_ramp.duration",
                0.0,
                10.0,
                "real",
                "lower bound must be > 0",
            ),
            ("users", 0.0, 10.0, "int", "lower bound must be >= 1"),
            ("users", 1.0, 10.0, "real", "'users' must use ':int' kind"),
            (
                "rate_series",
                1.0,
                10.0,
                "real",
                "rate_series is a piecewise-linear rate schedule",
            ),
            (
                "cancellation.rate",
                -1.0,
                100.0,
                "real",
                "cancellation rate bounds must be within [0, 100]",
            ),
            (
                "cancellation.rate",
                0.0,
                101.0,
                "real",
                "cancellation rate bounds must be within [0, 100]",
            ),
        ];
        for phase in ["profiling", "warmup", "measured"] {
            for (leaf, lo, hi, kind, message) in cases {
                let path = format!("phases.{phase}.{leaf}");
                let yaml_error = adaptive_dimension(&path, lo, hi, kind)
                    .expect_err("Config-v2 must enforce the shared field rule");
                let yaml_message = format!("{yaml_error:#}");
                assert!(
                    yaml_message.contains(&format!("search-space dim '{path}': {message}")),
                    "Config-v2 {path}: {yaml_message}"
                );

                let raw = format!("{path}:{lo},{hi}:{kind}");
                let cli_error = crate::resolve::config::document::parse_search_dimension(&raw)
                    .expect_err("CLI must enforce the shared field rule");
                let cli_message = format!("{cli_error:#}");
                assert!(
                    cli_message.contains(&format!(
                        "--search-space {}: search-space dim '{path}': {message}",
                        aiperf_core::cpython_compat::repr::python_repr_str(&raw)
                    )),
                    "CLI {raw}: {cli_message}"
                );
                assert!(
                    !cli_message.contains("validation error")
                        && !cli_message.contains("input_value")
                        && !cli_message.contains("errors.pydantic.dev"),
                    "CLI internals leaked for {raw}: {cli_message}"
                );
            }
        }
    }

    #[test]
    fn cli_search_dimensions_check_generic_bounds_before_field_rules() {
        for (raw, message) in [
            (
                "users:NaN,10",
                "--search-space 'users:NaN,10': lo/hi must be finite, got nan.",
            ),
            (
                "users:10,NaN",
                "--search-space 'users:10,NaN': lo/hi must be finite, got nan.",
            ),
            (
                "rate:0,0",
                "--search-space 'rate:0,0': hi (0.0) must be > lo (0.0).",
            ),
            (
                "rate:inf,0",
                "--search-space 'rate:inf,0': hi (0.0) must be > lo (inf).",
            ),
        ] {
            let error = crate::resolve::config::document::parse_search_dimension(raw)
                .expect_err("generic bounds precede leaf-domain rules");
            assert_eq!(format!("{error:#}"), message);
        }
    }

    #[test]
    fn cli_field_error_preserves_authored_alias_and_python_repr_wrapper() {
        let error = crate::resolve::config::document::parse_search_dimension("rate:0,10")
            .expect_err("the shared rate rule rejects a zero lower bound");
        assert_eq!(
            format!("{error:#}"),
            "--search-space 'rate:0,10': search-space dim 'phases.profiling.rate': lower bound must be > 0 (got 0.0)."
        );
    }

    #[test]
    fn cli_field_errors_use_python_float_repr() {
        let error = crate::resolve::config::document::parse_search_dimension(
            "phases.profiling.cancellation.rate:-0.0000001,100",
        )
        .expect_err("the shared cancellation rule rejects a negative lower bound");
        assert_eq!(
            format!("{error:#}"),
            "--search-space 'phases.profiling.cancellation.rate:-0.0000001,100': search-space dim 'phases.profiling.cancellation.rate': cancellation rate bounds must be within [0, 100] (got -1e-07, 100.0)."
        );
    }

    #[test]
    fn cli_path_validation_precedes_shared_leaf_rules() {
        let error = crate::resolve::config::document::parse_search_dimension("phases..rate:0,10")
            .expect_err("the malformed path is rejected before the zero rate bound");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "--search-space 'phases..rate:0,10': adaptive_search searchSpace path \
                 \"phases..rate\" must not contain consecutive dots"
            ),
            "{message}"
        );
        assert!(!message.contains("lower bound must be > 0"), "{message}");
    }

    #[test]
    fn yaml_users_lower_bound_precedes_integral_bounds() {
        let error = adaptive_dimension("phases.profiling.users", 0.5, 10.0, "int")
            .expect_err("the shared users lower bound rejects 0.5");
        let message = format!("{error:#}");
        assert!(
            message.contains(
                "search-space dim 'phases.profiling.users': lower bound must be >= 1 (got 0.5)."
            ),
            "{message}"
        );
        assert!(
            !message.contains("integer dimensions require integral bounds"),
            "{message}"
        );
    }

    #[test]
    fn adaptive_field_bounds_accept_oracle_boundary_values_for_every_phase_and_source() {
        for phase in ["profiling", "warmup", "measured"] {
            for (leaf, lo, hi, kind) in [
                ("rate", 0.01, 10.0, "real"),
                ("rate_ramp.duration", 0.01, 10.0, "real"),
                ("users", 1.0, 10.0, "int"),
                ("cancellation.rate", 0.0, 100.0, "real"),
                ("unrelated", -10.0, 0.0, "real"),
            ] {
                let path = format!("phases.{phase}.{leaf}");
                adaptive_dimension(&path, lo, hi, kind)
                    .unwrap_or_else(|error| panic!("Config-v2 rejected {path}: {error:#}"));
                let raw = format!("{path}:{lo},{hi}:{kind}");
                crate::resolve::config::document::parse_search_dimension(&raw)
                    .unwrap_or_else(|error| panic!("CLI rejected {raw}: {error:#}"));
            }
        }
    }

    #[test]
    fn sweep_path_alias_table_matches_the_oracle() {
        for (alias, canonical) in ORACLE_SWEEP_PATH_ALIASES {
            assert_eq!(
                resolve_sweep_dot_path(alias, "sweep path").expect(alias),
                *canonical,
                "alias {alias}"
            );
        }
        // Spellings the oracle's `_resolve_path_alias` leaves alone: `--variant`
        // keys that are not sweep-path aliases, canonical paths, unrelated
        // dotted paths, and near-misses of the forbidden first segments (the
        // oracle's first-segment test is exact and case-sensitive).
        for unchanged in [
            "benchmark_duration",
            "request_rate",
            "request_count",
            "num_users",
            "num_conversations",
            "phases.profiling.rate",
            "datasets.main.prompts.isl",
            "variables.tag",
            // A dotted path whose first segment is an alias name is not sugar:
            // the oracle rewrites only the standalone token.
            "concurrency.value",
            "Sweep.type",
            "benchmarkx.rate",
        ] {
            assert_eq!(
                resolve_sweep_dot_path(unchanged, "sweep path").expect(unchanged),
                unchanged,
                "{unchanged}"
            );
        }
    }

    #[test]
    fn every_sweep_surface_rejects_the_oracle_malformed_paths() {
        // All four surfaces reject through the oracle's shared grammar: the
        // static and QMC legs via `resolve_sweep_dot_path`, the adaptive leg
        // via `validate_search_space_path` (the oracle's
        // `_validate_dotted_path`). Both are production outcomes, so this
        // asserts the surface verdict rather than one shared function.
        for path in ORACLE_REJECTED_PATHS {
            for kind in ["grid", "zip"] {
                assert!(
                    static_paths(kind, path).is_err(),
                    "{kind} accepted {path:?}"
                );
            }
            for kind in ["sobol", "latin_hypercube"] {
                assert!(
                    sampling_paths(kind, path).is_err(),
                    "{kind} accepted {path:?}"
                );
            }
            assert!(
                adaptive_paths("real", path).is_err(),
                "adaptive_search accepted {path:?}"
            );
        }
    }

    #[test]
    fn every_sweep_surface_resolves_the_oracle_alias_table() {
        for (alias, canonical) in ORACLE_SWEEP_PATH_ALIASES {
            let expected = vec![(*canonical).to_owned()];
            for kind in ["grid", "zip"] {
                assert_eq!(
                    static_paths(kind, alias).expect(alias),
                    expected,
                    "{kind} alias {alias}"
                );
            }
            for kind in ["sobol", "latin_hypercube"] {
                assert_eq!(
                    sampling_paths(kind, alias).expect(alias),
                    expected,
                    "{kind} alias {alias}"
                );
            }
            // The adaptive surface resolves the same alias table, then applies
            // the shared dimension model's field rules. `rate_series` is the
            // one alias that is grammar-valid but not a scalar search dimension
            // (upstream a07eb037); every other alias remains accepted when its
            // declared kind and these valid bounds satisfy its field grammar.
            let dimension_kind =
                match crate::resolve::options::canonical_options::sweep::axis(canonical) {
                    Some(axis) if axis.grammar.is_integer() => "int",
                    _ => "real",
                };
            if *alias == "rate_series" {
                let error = adaptive_paths(dimension_kind, alias)
                    .expect_err("rate_series is not an adaptive scalar");
                assert!(
                    format!("{error:#}").contains("piecewise-linear"),
                    "adaptive_search alias {alias}: {error:#}"
                );
                continue;
            }
            assert_eq!(
                adaptive_paths(dimension_kind, alias).expect(alias),
                expected,
                "adaptive_search alias {alias}"
            );
        }
    }

    #[test]
    fn every_sweep_surface_accepts_the_canonical_spelling_unchanged() {
        for (canonical, kind) in [
            ("phases.profiling.rate", "real"),
            ("phases.profiling.concurrency", "int"),
        ] {
            let expected = vec![canonical.to_owned()];
            for sweep_kind in ["grid", "zip"] {
                assert_eq!(
                    static_paths(sweep_kind, canonical).expect(canonical),
                    expected,
                    "{sweep_kind} {canonical}"
                );
            }
            assert_eq!(
                sampling_paths("sobol", canonical).expect(canonical),
                expected,
                "sobol {canonical}"
            );
            assert_eq!(
                adaptive_paths(kind, canonical).expect(canonical),
                expected,
                "adaptive_search {canonical}"
            );
        }
    }

    fn static_grid(sla_filters: Value) -> Value {
        json!({
            "type": "grid",
            "parameters": {"phases.profiling.concurrency": [1, 2]},
            "slaFilters": sla_filters,
        })
    }

    /// The oracle's `SLAFilter.metric_tag` is any non-blank string; it never
    /// consults the metric catalog (the Python adaptive sweep config).
    #[test]
    fn static_sweep_accepts_a_metric_tag_outside_the_catalog() {
        let controls = parse_static_sweep_controls(
            &static_grid(json!([{
                "metricTag": "not_a_catalog_metric",
                "stat": "p95",
                "op": "lt",
                "threshold": 200.0
            }])),
            "static sweep",
        )
        .expect("the oracle accepts a non-catalog metric tag");
        assert_eq!(controls.sla_filters.len(), 1);
        assert_eq!(controls.sla_filters[0].metric_tag, "not_a_catalog_metric");
    }

    /// The oracle's `SLAFilter.stat` is a `Literal` with `default="p95"`
    /// (the Python adaptive sweep config).
    #[test]
    fn static_sweep_defaults_an_omitted_stat_to_p95() {
        let controls = parse_static_sweep_controls(
            &static_grid(json!([{
                "metricTag": "time_to_first_token",
                "op": "lt",
                "threshold": 200.0
            }])),
            "static sweep",
        )
        .expect("an omitted stat takes the oracle's p95 default");
        assert_eq!(controls.sla_filters[0].stat, "p95");
    }

    /// Dropping the catalog check must not drop the rest of the oracle's
    /// contract: `op` is still a `Literal`, and the aggregate's breach matcher
    /// would otherwise reach its `unreachable!` arm.
    #[test]
    fn static_sweep_still_refuses_an_unknown_operator() {
        let error = parse_static_sweep_controls(
            &static_grid(json!([{
                "metricTag": "time_to_first_token",
                "stat": "p95",
                "op": "eq",
                "threshold": 200.0
            }])),
            "static sweep",
        )
        .expect_err("the oracle's op is a Literal");
        assert!(
            error
                .to_string()
                .contains("sweep SLA filter op is not supported"),
            "{error}"
        );
    }

    #[test]
    fn sampling_sweep_rejects_choices_with_a_single_bound() {
        for kind in ["sobol", "latin_hypercube"] {
            let authored = json!({
                "type": kind,
                "samples": 2,
                "dimensions": [{"path": "variables.x", "choices": [1, 2]}],
            });
            parse_sampling_sweep(&authored).expect("choices alone are valid");
            for bound in ["lo", "hi"] {
                let mut incomplete = authored.clone();
                incomplete["dimensions"][0][bound] = json!(10);
                let error = parse_sampling_sweep(&incomplete)
                    .expect_err("choices must not hide a lone bound");
                assert!(error.to_string().contains("lo and hi must be set together"));
            }
        }
    }

    /// The oracle applies no metric-catalog check to any sweep kind, so a
    /// sampling sweep accepts a tag the native catalog does not know.
    #[test]
    fn sampling_sweep_accepts_a_metric_tag_outside_the_catalog() {
        let authored = json!({
            "type": "sobol",
            "samples": 2,
            "seed": 7,
            "dimensions": [{"path": "variables.x", "lo": 0.0, "hi": 1.0}],
            "slaFilters": [{
                "metricTag": "not_a_catalog_metric",
                "stat": "p95",
                "op": "lt",
                "threshold": 200.0
            }],
        });
        let sweep = parse_sampling_sweep(&authored).expect("the oracle accepts a non-catalog tag");
        assert_eq!(
            sweep.controls.sla_filters[0].metric_tag,
            "not_a_catalog_metric"
        );
    }

    /// The oracle's `_validate_metric_tag` refuses a blank/whitespace tag
    /// (the Python adaptive sweep config). Dropping the catalog check
    /// must not drop this one: a blank tag matches no metric, so every row
    /// would breach and the sweep would silently report an empty feasible set.
    #[test]
    fn static_sweep_refuses_a_blank_metric_tag() {
        for tag in ["", "   "] {
            let error = parse_static_sweep_controls(
                &static_grid(json!([{
                    "metricTag": tag,
                    "stat": "p95",
                    "op": "lt",
                    "threshold": 200.0
                }])),
                "static sweep",
            )
            .expect_err("the oracle refuses a blank metric tag");
            assert!(
                error
                    .to_string()
                    .contains("metricTag must be a non-empty, non-whitespace string"),
                "{tag:?}: {error}"
            );
        }
    }

    /// The remaining oracle rejections from the boundary transcript, pinned on
    /// the static path so a later decode-layer change cannot silently flip one.
    #[test]
    fn static_sweep_refuses_the_other_oracle_rejections() {
        for (case, filter, expected) in [
            (
                "explicit null stat",
                json!({"metricTag": "time_to_first_token", "stat": null, "op": "lt", "threshold": 200.0}),
                "decode static sweep slaFilters",
            ),
            (
                "unknown stat literal",
                json!({"metricTag": "time_to_first_token", "stat": "median", "op": "lt", "threshold": 200.0}),
                "sweep SLA filter stat is not supported",
            ),
            (
                "unknown extra key",
                json!({"metricTag": "time_to_first_token", "stat": "p95", "op": "lt", "threshold": 200.0, "bogus": 1}),
                "decode static sweep slaFilters",
            ),
        ] {
            let error = parse_static_sweep_controls(&static_grid(json!([filter])), "static sweep")
                .expect_err(case);
            assert!(error.to_string().contains(expected), "{case}: {error}");
        }
    }

    /// A non-finite threshold is refused by the oracle
    /// (the Python adaptive sweep config). JSON cannot carry
    /// infinity, so this is asserted against the shared contract directly.
    #[test]
    fn validate_sweep_sla_filters_refuses_a_non_finite_threshold() {
        let filter = SlaFilter {
            metric_tag: "time_to_first_token".to_owned(),
            stat: "p95".to_owned(),
            op: "lt".to_owned(),
            threshold: f64::INFINITY,
        };
        let error = validate_static_sweep_sla_filters(std::slice::from_ref(&filter))
            .expect_err("the oracle refuses a non-finite threshold");
        assert!(
            error.to_string().contains("threshold must be finite"),
            "{error}"
        );
    }
}
