// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Search-recipe post-processing over a published sweep aggregate: the
//! degradation knee, TTFT curve, ITL surface, SLA breach and Pareto artifacts,
//! with failures quarantined beside the standard aggregate, plus the SLA
//! row-breach analysis the static sweep aggregate applies.

use std::path::Path;

use aiperf_core::config::model::phase::SlaFilter;
use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::SweepAggregate;
use aiperf_core::model::report::aggregate_output::SweepMetricAggregate;
use aiperf_core::registry::registry_id::normalize_ident;
use aiperf_workloads::resolve::config::document::ConfigSearchTier;
use aiperf_workloads::resolve::config::sampling::StaticSweepControls;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::sweep::artifacts::PinnedArtifactRoot;

#[derive(Clone, Debug)]
pub struct RecipePostProcess {
    pub kind: RecipePostProcessKind,
    /// Ordered recipe filters followed by direct CLI filters.
    pub filters: Vec<SlaFilter>,
    /// Ordered authored tier policy retained for static recipe artifacts.
    pub tiers: Vec<ConfigSearchTier>,
}

#[derive(Clone, Debug)]
pub enum RecipePostProcessKind {
    DegradationKnee {
        threshold: f64,
        metric: String,
        stat: String,
    },
    TtftCurve,
    ItlSurface,
    SlaBreach {
        filters: Vec<SlaFilter>,
    },
    Pareto,
}

impl RecipePostProcessKind {
    pub fn handler_name(&self) -> &'static str {
        match self {
            Self::DegradationKnee { .. } => "degradation_knee_detect",
            Self::TtftCurve => "ttft_curve_fit",
            Self::ItlSurface => "itl_surface_fit",
            Self::SlaBreach { .. } => "sla_breach_knee",
            Self::Pareto => "pareto_sweep_export",
        }
    }

    pub fn artifact_filename(&self) -> &'static str {
        match self {
            Self::DegradationKnee { .. } => "degradation_knee.json",
            Self::TtftCurve => "prefill_curve.json",
            Self::ItlSurface => "decode_itl_surface.json",
            Self::SlaBreach { .. } => "sla_breach.json",
            Self::Pareto => "pareto_sweep.json",
        }
    }
}

/// One compiled `search_recipe_post_process` handler.
///
/// The oracle's plugin registry declares this category and resolves a
/// `PostProcessSpec.handler` through it, so its introspection and
/// refusal surfaces read the same declaration. Native AIPerf compiles the
/// handlers, so this table is that declaration: it is the one owner of the
/// accepted name set, read by `sampling_recipe_post_process` validation and by
/// `aiperf plugins` introspection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PostProcessHandlerDescriptor {
    /// The name a `postProcess.handler` accepts.
    pub name: &'static str,
    /// The product description (oracle `plugins.yaml`
    /// `search_recipe_post_process` description, whitespace-collapsed to one
    /// line).
    pub description: &'static str,
}

/// Every compiled post-process handler, in the oracle's declaration order.
pub const POST_PROCESS_HANDLERS: &[PostProcessHandlerDescriptor] = &[
    PostProcessHandlerDescriptor {
        name: "degradation_knee_detect",
        description: "Find the first swept value where the chosen metric exceeds baseline * \
                      (1 + threshold_pct). Used by the concurrency-ramp recipe.",
    },
    PostProcessHandlerDescriptor {
        name: "pareto_sweep_export",
        description: "Emit a Pareto-frontier JSON artifact for the pareto-sweep recipe. Marks \
                      each (isl, osl, concurrency) cell with a pareto_optimal flag.",
    },
    PostProcessHandlerDescriptor {
        name: "ttft_curve_fit",
        description: "Fit TTFT vs ISL with linear regression; refit quadratic when r^2 is below \
                      the configured floor (default 0.85). Used by the prefill-ttft-curve recipe.",
    },
    PostProcessHandlerDescriptor {
        name: "itl_surface_fit",
        description: "Build an axis-aligned ITL(concurrency, OSL) surface from a 2D grid sweep. \
                      Emits raw points + grid with nulls for unmeasured cells. Used by the \
                      decode-itl-curve recipe.",
    },
    PostProcessHandlerDescriptor {
        name: "sla_breach_knee",
        description: "Locate the SLA feasibility boundary along a swept parameter and emit \
                      max_passing / first_failing values plus per-point breach detail. Used by \
                      the max-concurrency-under-sla grid path.",
    },
];

/// The accepted post-process handler names, sorted, for refusal diagnostics.
pub fn post_process_handler_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = POST_PROCESS_HANDLERS
        .iter()
        .map(|handler| handler.name)
        .collect();
    names.sort_unstable();
    names
}

/// Normalize a `postProcess.handler` the way the oracle's `_normalize_name`
/// does: lowercase and fold `-` to `_`.
///
/// The oracle resolves the handler through `_PluginRegistry.get_entry`, which
/// normalizes the requested name against keys normalized at registration, so
/// `TTFT_CURVE_FIT` and `ttft-curve-fit` both name `ttft_curve_fit` upstream.
/// Matching that here keeps the native acceptance set from silently refusing a
/// spelling the oracle accepts.
fn normalize_handler_name(name: &str) -> String {
    normalize_ident(name)
}

impl RecipePostProcess {
    fn validate_retained_policy(&self) -> Result<()> {
        for filter in self
            .filters
            .iter()
            .chain(self.tiers.iter().flat_map(|tier| tier.filters.iter()))
        {
            ensure!(
                filter.threshold.is_finite(),
                "recipe policy threshold must be finite"
            );
        }
        ensure!(
            self.tiers.iter().all(|tier| !tier.label.trim().is_empty()),
            "recipe policy tier label must not be empty"
        );
        Ok(())
    }
}

/// Lower an authored sweep-block `postProcess` into the native recipe
/// post-process. Diagnostics name the static, sampling, or adaptive surface
/// that owns the recipe post-process.
pub fn sampling_recipe_post_process(
    controls: &StaticSweepControls,
    owner: &str,
) -> Result<Option<RecipePostProcess>> {
    let Some(authored) = &controls.post_process else {
        return Ok(None);
    };
    let string_param = |key: &str| -> Result<String> {
        authored
            .params
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .with_context(|| {
                format!(
                    "{owner} postProcess handler {:?} requires string param {key:?}",
                    authored.handler
                )
            })
    };
    // The catalog is the acceptance gate, so `aiperf plugins` cannot advertise
    // a name this function refuses. The dispatch below only constructs the
    // kind for a name the catalog already accepted.
    let requested = normalize_handler_name(&authored.handler);
    let Some(registered) = POST_PROCESS_HANDLERS
        .iter()
        .find(|handler| handler.name == requested.as_str())
    else {
        bail!(
            "{owner} postProcess handler {:?} is not a registered \
             search_recipe_post_process type; available types: {}",
            authored.handler,
            post_process_handler_names().join(", ")
        );
    };
    let kind = match registered.name {
        "degradation_knee_detect" => RecipePostProcessKind::DegradationKnee {
            threshold: authored
                .params
                .get("threshold_pct")
                .and_then(Value::as_f64)
                .with_context(|| {
                    format!("{owner} degradation_knee_detect requires numeric threshold_pct")
                })?,
            metric: string_param("metric_tag")?,
            stat: string_param("stat")?,
        },
        "ttft_curve_fit" => RecipePostProcessKind::TtftCurve,
        "itl_surface_fit" => RecipePostProcessKind::ItlSurface,
        "sla_breach_knee" => RecipePostProcessKind::SlaBreach {
            filters: controls.sla_filters.clone(),
        },
        "pareto_sweep_export" => RecipePostProcessKind::Pareto,
        name => bail!(
            "{owner} postProcess handler {name:?} is registered in \
             POST_PROCESS_HANDLERS but has no native dispatch"
        ),
    };
    ensure!(
        authored.output_filename == kind.artifact_filename(),
        "{owner} postProcess outputFilename {:?} must be {:?} for handler {:?}",
        authored.output_filename,
        kind.artifact_filename(),
        authored.handler
    );
    Ok(Some(RecipePostProcess {
        kind,
        filters: controls.sla_filters.clone(),
        tiers: Vec::new(),
    }))
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RecipePostProcessErrorClass {
    Value,
    JsonDecode,
    FileSystem,
}

#[derive(Debug)]
pub(crate) struct RecipePostProcessError {
    class: RecipePostProcessErrorClass,
    error: anyhow::Error,
}

impl RecipePostProcessError {
    fn value(error: anyhow::Error) -> Self {
        Self {
            class: RecipePostProcessErrorClass::Value,
            error,
        }
    }

    fn json_decode(error: serde_json::Error) -> Self {
        Self {
            class: RecipePostProcessErrorClass::JsonDecode,
            error: anyhow::Error::new(error)
                .context("decode native sweep aggregate for recipe post-processing"),
        }
    }

    fn file_system(error: anyhow::Error) -> Self {
        Self {
            class: RecipePostProcessErrorClass::FileSystem,
            error,
        }
    }

    fn python_type(&self) -> &'static str {
        match self.class {
            RecipePostProcessErrorClass::Value => "ValueError",
            RecipePostProcessErrorClass::JsonDecode => "JSONDecodeError",
            RecipePostProcessErrorClass::FileSystem => {
                let kind = self
                    .error
                    .chain()
                    .find_map(|error| error.downcast_ref::<std::io::Error>())
                    .map(std::io::Error::kind);
                match kind {
                    Some(std::io::ErrorKind::NotFound) => "FileNotFoundError",
                    Some(std::io::ErrorKind::PermissionDenied) => "PermissionError",
                    Some(std::io::ErrorKind::AlreadyExists) => "FileExistsError",
                    Some(std::io::ErrorKind::NotADirectory) => "NotADirectoryError",
                    Some(std::io::ErrorKind::IsADirectory) => "IsADirectoryError",
                    Some(_) => "OSError",
                    // Security-policy rejections, such as a bounded-read
                    // violation, are input errors rather than OS failures.
                    None => "ValueError",
                }
            }
        }
    }
}

impl std::fmt::Display for RecipePostProcessError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.error, formatter)
    }
}

pub(crate) type RecipePostProcessResult<T> = std::result::Result<T, RecipePostProcessError>;

pub(crate) fn publish_recipe_post_process(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
) -> RecipePostProcessResult<()> {
    const MAX_RECIPE_AGGREGATE_BYTES: usize = 64 * 1024 * 1024;
    let relative = aggregate_relative.join("profile_export_aiperf_sweep.json");
    let bytes = artifacts
        .read_bounded(&relative, MAX_RECIPE_AGGREGATE_BYTES)
        .context("read bounded native sweep aggregate for recipe post-processing")
        .map_err(RecipePostProcessError::file_system)?;
    let aggregate: Value =
        serde_json::from_slice(&bytes).map_err(RecipePostProcessError::json_decode)?;
    publish_recipe_post_process_view(
        artifacts,
        aggregate_relative,
        post_process,
        &aggregate,
        false,
    )
}

fn publish_recipe_post_process_from_aggregate(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
    aggregate: &SweepAggregate,
) -> RecipePostProcessResult<()> {
    publish_recipe_post_process_view(
        artifacts,
        aggregate_relative,
        post_process,
        aggregate,
        false,
    )
}

fn publish_recipe_post_process_view<A: RecipeAggregateView + ?Sized>(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
    aggregate: &A,
    allow_identical: bool,
) -> RecipePostProcessResult<()> {
    post_process
        .validate_retained_policy()
        .map_err(RecipePostProcessError::value)?;
    let (declared_filename, payload) = match &post_process.kind {
        RecipePostProcessKind::DegradationKnee {
            threshold,
            metric,
            stat,
        } => (
            "degradation_knee.json",
            recipe_degradation(aggregate, *threshold, metric, stat)
                .map_err(RecipePostProcessError::value)?,
        ),
        RecipePostProcessKind::TtftCurve => {
            let points = recipe_metric_points(
                aggregate,
                "datasets.main.prompts.isl",
                "time_to_first_token",
                "avg",
            )
            .map_err(RecipePostProcessError::value)?;
            let payload = recipe_ttft_curve(points).map_err(RecipePostProcessError::value)?;
            ("prefill_curve.json", payload)
        }
        RecipePostProcessKind::ItlSurface => {
            let payload = recipe_itl_surface(aggregate).map_err(RecipePostProcessError::value)?;
            ("decode_itl_surface.json", payload)
        }
        RecipePostProcessKind::SlaBreach { filters } => (
            "sla_breach.json",
            recipe_sla_breach(aggregate, filters).map_err(RecipePostProcessError::value)?,
        ),
        RecipePostProcessKind::Pareto => (
            "pareto_sweep.json",
            recipe_pareto(aggregate).map_err(RecipePostProcessError::value)?,
        ),
    };
    debug_assert_eq!(declared_filename, post_process.kind.artifact_filename());
    let rendered = serde_json::to_vec_pretty(&payload)
        .context("render recipe post-process JSON")
        .map_err(RecipePostProcessError::value)?;
    let relative = aggregate_relative.join(post_process.kind.artifact_filename());
    if allow_identical {
        match artifacts.read_bounded(&relative, rendered.len()) {
            Ok(existing) if existing == rendered => return Ok(()),
            Ok(_) => {
                return Err(RecipePostProcessError::value(anyhow::anyhow!(
                    "adaptive recipe artifact differs at {}",
                    relative.display()
                )));
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) => {}
            Err(error) => return Err(RecipePostProcessError::file_system(error)),
        }
    }
    artifacts
        .publish_new_atomic(&relative, &rendered)
        .map_err(RecipePostProcessError::file_system)
}

pub fn publish_recipe_post_process_quarantined(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
) {
    quarantine_recipe_post_process_result(
        artifacts,
        aggregate_relative,
        post_process,
        publish_recipe_post_process(artifacts, aggregate_relative, post_process),
    );
}

pub fn publish_recipe_post_process_from_aggregate_quarantined(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
    aggregate: &SweepAggregate,
) {
    quarantine_recipe_post_process_result(
        artifacts,
        aggregate_relative,
        post_process,
        publish_recipe_post_process_from_aggregate(
            artifacts,
            aggregate_relative,
            post_process,
            aggregate,
        ),
    );
}

/// Run adaptive recipe post-processing with content-verified retry. A later
/// success archives a stale error sidecar through the same pinned history
/// boundary used by other artifact generations.
pub fn publish_adaptive_recipe_post_process_from_aggregate_quarantined(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
    aggregate: &SweepAggregate,
) {
    let result = publish_recipe_post_process_view(
        artifacts,
        aggregate_relative,
        post_process,
        aggregate,
        true,
    )
    .and_then(|()| {
        let sidecar = aggregate_relative.join("post_process_errors.json");
        match artifacts.open_file(&sidecar) {
            Ok(_) => {
                let (archive, _) = artifacts
                    .create_history_generation()
                    .map_err(RecipePostProcessError::file_system)?;
                artifacts
                    .archive_file(&sidecar, &archive)
                    .map_err(RecipePostProcessError::file_system)
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                Ok(())
            }
            Err(error) => Err(RecipePostProcessError::file_system(error)),
        }
    });
    quarantine_recipe_post_process_result(artifacts, aggregate_relative, post_process, result);
}

fn quarantine_recipe_post_process_result(
    artifacts: &PinnedArtifactRoot,
    aggregate_relative: &Path,
    post_process: &RecipePostProcess,
    result: RecipePostProcessResult<()>,
) {
    let Err(error) = result else {
        return;
    };
    let sidecar = aggregate_relative.join("post_process_errors.json");
    let payload = serde_json::json!({
        "handler": post_process.kind.handler_name(),
        "output_filename": post_process.kind.artifact_filename(),
        "error": error.to_string(),
        "type": error.python_type(),
    });
    let sidecar_result = serde_json::to_vec_pretty(&payload)
        .context("render recipe post-process error sidecar")
        .and_then(|bytes| artifacts.publish_new_atomic(&sidecar, &bytes));
    if let Err(sidecar_error) = sidecar_result {
        tracing::warn!(
            handler = post_process.kind.handler_name(),
            %error,
            %sidecar_error,
            "recipe post-process failed and its error sidecar could not be published; standard sweep aggregates are unaffected"
        );
    } else {
        tracing::warn!(
            handler = post_process.kind.handler_name(),
            %error,
            sidecar = %sidecar.display(),
            "recipe post-process failed; standard sweep aggregates are unaffected"
        );
    }
}

pub(crate) trait RecipeAggregateView {
    fn row_count(&self) -> Option<usize>;
    fn parameter(&self, row: usize, full: &str, leaf: &str) -> Option<Value>;
    /// Select a multi-trial mean or the requested single-trial statistic. The
    /// outer option identifies the metric; the inner option retains unavailability.
    fn aggregate_metric_mean(&self, row: usize, metric: &str, stat: &str) -> Option<Option<f64>>;
    fn metric_stat(&self, row: usize, metric: &str, stat: &str) -> Option<f64>;
}

impl RecipeAggregateView for Value {
    fn row_count(&self) -> Option<usize> {
        self.get("per_combination_metrics")
            .and_then(Value::as_array)
            .map(Vec::len)
    }

    fn parameter(&self, row: usize, full: &str, leaf: &str) -> Option<Value> {
        self.get("per_combination_metrics")
            .and_then(Value::as_array)?
            .get(row)?
            .get("parameters")?
            .get(full)
            .or_else(|| {
                self.get("per_combination_metrics")
                    .and_then(Value::as_array)?
                    .get(row)?
                    .get("parameters")?
                    .get(leaf)
            })
            .cloned()
    }

    fn aggregate_metric_mean(&self, row: usize, metric: &str, stat: &str) -> Option<Option<f64>> {
        let row = self
            .get("per_combination_metrics")
            .and_then(Value::as_array)?
            .get(row)?;
        let metrics = row.get("metrics")?;
        let flat = format!("{metric}_{stat}");
        if let Some(block) = metrics
            .get(&flat)
            .filter(|block| block.get("mean").is_some())
        {
            return Some(block.get("mean")?.as_f64());
        }
        let block = metrics.get(metric)?;
        Some(block.get(stat).and_then(Value::as_f64))
    }

    fn metric_stat(&self, row: usize, metric: &str, stat: &str) -> Option<f64> {
        let row = self
            .get("per_combination_metrics")
            .and_then(Value::as_array)?
            .get(row)?;
        let metrics = row.get("metrics")?;
        let flat = format!("{metric}_{stat}");
        if let Some(block) = metrics.get(&flat) {
            return block
                .get(stat)
                .or_else(|| block.get("mean"))
                .and_then(Value::as_f64);
        }
        metrics.get(metric)?.get(stat).and_then(Value::as_f64)
    }
}

fn aggregate_number_value(value: AggregateNumber) -> Option<f64> {
    match value {
        AggregateNumber::Finite(value) => Some(value),
        AggregateNumber::PositiveInfinity => Some(f64::INFINITY),
        _ => None,
    }
}

impl RecipeAggregateView for SweepAggregate {
    fn row_count(&self) -> Option<usize> {
        Some(self.per_combination_metrics.len())
    }

    fn parameter(&self, row: usize, full: &str, leaf: &str) -> Option<Value> {
        let parameters = &self.per_combination_metrics.get(row)?.parameters;
        parameters
            .get(full)
            .or_else(|| parameters.get(leaf))
            .cloned()
    }

    fn aggregate_metric_mean(&self, row: usize, metric: &str, stat: &str) -> Option<Option<f64>> {
        let metrics = &self.per_combination_metrics.get(row)?.metrics;
        let flat = format!("{metric}_{stat}");
        match metrics.get(&flat).or_else(|| metrics.get(metric))? {
            SweepMetricAggregate::Confidence(metric) => Some(aggregate_number_value(metric.mean)),
            SweepMetricAggregate::SingleRun(metric) => Some(
                metric
                    .stats
                    .iter()
                    .find_map(|(candidate, value)| (candidate.as_str() == stat).then_some(*value)),
            ),
        }
    }

    fn metric_stat(&self, row: usize, metric: &str, stat: &str) -> Option<f64> {
        self.aggregate_metric_mean(row, metric, stat).flatten()
    }
}

fn recipe_degradation<A: RecipeAggregateView + ?Sized>(
    aggregate: &A,
    threshold: f64,
    metric: &str,
    stat: &str,
) -> Result<Value> {
    let points = recipe_metric_points(aggregate, "phases.profiling.concurrency", metric, stat)?;
    let (baseline_x, baseline_y) = points[0];
    let baseline_y = baseline_y
        .filter(|value| value.is_finite())
        .context("degradation recipe baseline is unavailable or non-finite")?;
    ensure!(
        baseline_y > 0.0,
        "degradation recipe baseline must be positive"
    );
    let cutoff = baseline_y * (1.0 + threshold);
    let knee = points
        .iter()
        .copied()
        .skip(1)
        .find(|(_, value)| value.is_some_and(|value| value > cutoff));
    Ok(serde_json::json!({
        "baseline_concurrency": recipe_axis_value(baseline_x),
        format!("baseline_{stat}"): baseline_y,
        "knee_concurrency": knee.map(|point| recipe_axis_value(point.0)),
        format!("knee_{stat}"): knee.and_then(|point| point.1),
        "threshold_pct": threshold,
        "swept_metric": metric,
        "stat": stat,
        "swept_param": "phases.profiling.concurrency",
        "all_points": points.into_iter().map(|(x, y)| serde_json::json!({
            "concurrency": recipe_axis_value(x),
            stat: y,
        })).collect::<Vec<_>>(),
    }))
}

fn recipe_axis_value(value: f64) -> Value {
    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64 {
        Value::from(value as i64)
    } else {
        Value::from(value)
    }
}

fn recipe_metric_points<A: RecipeAggregateView + ?Sized>(
    aggregate: &A,
    parameter: &str,
    metric: &str,
    stat: &str,
) -> Result<Vec<(f64, Option<f64>)>> {
    let leaf = parameter.rsplit('.').next().unwrap_or(parameter);
    let row_count = aggregate
        .row_count()
        .context("recipe aggregate lacks per-combination rows")?;
    let mut points = (0..row_count)
        .filter_map(|row| {
            let x = aggregate.parameter(row, parameter, leaf)?.as_f64()?;
            aggregate
                .aggregate_metric_mean(row, metric, stat)
                .map(|y| (x, y))
        })
        .collect::<Vec<_>>();
    points.sort_by(|left, right| left.0.total_cmp(&right.0));
    ensure!(
        !points.is_empty(),
        "recipe aggregate lacks required metric points"
    );
    Ok(points)
}

fn linear_fit(points: &[(f64, f64)]) -> Result<(Vec<f64>, f64)> {
    let count = points.len() as f64;
    let mean_x = points.iter().map(|point| point.0).sum::<f64>() / count;
    let mean_y = points.iter().map(|point| point.1).sum::<f64>() / count;
    let variance = points
        .iter()
        .map(|point| (point.0 - mean_x).powi(2))
        .sum::<f64>();
    ensure!(variance > 0.0, "recipe curve x values are not distinct");
    let slope = points
        .iter()
        .map(|point| (point.0 - mean_x) * (point.1 - mean_y))
        .sum::<f64>()
        / variance;
    let intercept = mean_y - slope * mean_x;
    let residual = points
        .iter()
        .map(|point| (point.1 - (slope * point.0 + intercept)).powi(2))
        .sum::<f64>();
    let total = points
        .iter()
        .map(|point| (point.1 - mean_y).powi(2))
        .sum::<f64>();
    let r_squared = if total == 0.0 {
        0.0
    } else {
        1.0 - residual / total
    };
    Ok((vec![slope, intercept], r_squared))
}

fn quadratic_fit(points: &[(f64, f64)]) -> Result<(Vec<f64>, f64)> {
    let n = points.len() as f64;
    let mean_x = points.iter().map(|(x, _)| x).sum::<f64>() / n;
    let scale = points
        .iter()
        .map(|(x, _)| (x - mean_x).abs())
        .fold(0.0_f64, f64::max);
    ensure!(
        scale > 0.0,
        "recipe curve x values cannot support a quadratic fit"
    );
    let normalized = points
        .iter()
        .map(|(x, y)| ((x - mean_x) / scale, *y))
        .collect::<Vec<_>>();
    let sx = normalized.iter().map(|(x, _)| x).sum::<f64>();
    let sx2 = normalized.iter().map(|(x, _)| x * x).sum::<f64>();
    let sx3 = normalized.iter().map(|(x, _)| x * x * x).sum::<f64>();
    let sx4 = normalized.iter().map(|(x, _)| x * x * x * x).sum::<f64>();
    let sy = points.iter().map(|(_, y)| y).sum::<f64>();
    let sxy = normalized.iter().map(|(x, y)| x * y).sum::<f64>();
    let sx2y = normalized.iter().map(|(x, y)| x * x * y).sum::<f64>();
    let mut matrix = [[sx4, sx3, sx2, sx2y], [sx3, sx2, sx, sxy], [sx2, sx, n, sy]];
    for pivot in 0..3 {
        let best = (pivot..3)
            .max_by(|left, right| {
                matrix[*left][pivot]
                    .abs()
                    .total_cmp(&matrix[*right][pivot].abs())
            })
            .context("quadratic recipe fit has no pivot")?;
        matrix.swap(pivot, best);
        ensure!(
            matrix[pivot][pivot].abs() > f64::EPSILON,
            "recipe curve x values cannot support a quadratic fit"
        );
        let pivot_values = matrix[pivot];
        for row in pivot + 1..3 {
            let factor = matrix[row][pivot] / matrix[pivot][pivot];
            for (value, pivot_value) in matrix[row][pivot..].iter_mut().zip(&pivot_values[pivot..])
            {
                *value -= factor * pivot_value;
            }
        }
    }
    let mut normalized_coefficients = [0.0; 3];
    for row in (0..3).rev() {
        let known = ((row + 1)..3)
            .map(|column| matrix[row][column] * normalized_coefficients[column])
            .sum::<f64>();
        normalized_coefficients[row] = (matrix[row][3] - known) / matrix[row][row];
    }
    let [quadratic, linear, intercept] = normalized_coefficients;
    let coefficients = [
        quadratic / scale.powi(2),
        linear / scale - 2.0 * quadratic * mean_x / scale.powi(2),
        quadratic * mean_x.powi(2) / scale.powi(2) - linear * mean_x / scale + intercept,
    ];
    let mean = sy / n;
    let residual = points
        .iter()
        .map(|(x, y)| {
            (y - (coefficients[0] * x * x + coefficients[1] * x + coefficients[2])).powi(2)
        })
        .sum::<f64>();
    let total = points.iter().map(|(_, y)| (y - mean).powi(2)).sum::<f64>();
    let r_squared = if total == 0.0 {
        0.0
    } else {
        1.0 - residual / total
    };
    Ok((coefficients.to_vec(), r_squared))
}

fn recipe_ttft_curve(points: Vec<(f64, Option<f64>)>) -> Result<Value> {
    const R_SQUARED_FLOOR: f64 = 0.85;
    ensure!(points.len() >= 2, "TTFT curve requires at least two points");
    let finite = points
        .iter()
        .copied()
        .filter_map(|(x, y)| y.filter(|y| x.is_finite() && y.is_finite()).map(|y| (x, y)))
        .collect::<Vec<_>>();
    let raw_points = points
        .iter()
        .map(|(isl, ttft)| serde_json::json!({"isl": isl, "ttft_ms": ttft}))
        .collect::<Vec<_>>();
    if finite.len() < 2 {
        return Ok(serde_json::json!({
            "fit_form": "linear", "coefficients": [], "r_squared": 0.0,
            "below_floor": true, "r_squared_floor": R_SQUARED_FLOOR,
            "error_reason": format!("ttft_curve_fit: fewer than 2 finite trial points after dropping non-finite metric values (got {} of {}); check that swept cells produced successful requests.", finite.len(), points.len()),
            "raw_points": raw_points, "swept_metric": "time_to_first_token",
            "stat": "avg", "swept_param": "datasets.main.prompts.isl",
        }));
    }
    let (linear_coefficients, linear_r2) = linear_fit(&finite)?;
    let (fit_form, coefficients, r_squared) = if linear_r2 < R_SQUARED_FLOOR && finite.len() >= 3 {
        let (quadratic_coefficients, quadratic_r2) = quadratic_fit(&finite)?;
        if quadratic_r2 > linear_r2 {
            ("quadratic", quadratic_coefficients, quadratic_r2)
        } else {
            ("linear", linear_coefficients, linear_r2)
        }
    } else {
        ("linear", linear_coefficients, linear_r2)
    };
    let below_floor = !r_squared.is_finite()
        || coefficients.iter().any(|value| !value.is_finite())
        || r_squared < R_SQUARED_FLOOR;
    Ok(serde_json::json!({
        "fit_form": fit_form, "coefficients": coefficients, "r_squared": r_squared,
        "below_floor": below_floor, "r_squared_floor": R_SQUARED_FLOOR,
        "raw_points": raw_points, "swept_metric": "time_to_first_token",
        "stat": "avg", "swept_param": "datasets.main.prompts.isl",
    }))
}

fn recipe_itl_surface<A: RecipeAggregateView + ?Sized>(aggregate: &A) -> Result<Value> {
    let row_count = aggregate
        .row_count()
        .context("surface recipe aggregate lacks rows")?;
    let mut triples = Vec::new();
    let mut candidate_count = 0_usize;
    let mut dropped_non_finite = 0_usize;
    let mut dropped_negative = 0_usize;
    for row in 0..row_count {
        let Some((concurrency, osl, value)) = (|| {
            let concurrency = aggregate
                .parameter(row, "phases.profiling.concurrency", "concurrency")?
                .as_f64()?;
            let osl = aggregate
                .parameter(row, "datasets.main.prompts.osl", "osl")?
                .as_f64()?;
            let value = aggregate
                .aggregate_metric_mean(row, "inter_token_latency", "avg")?
                .filter(|value| value.is_finite());
            Some((concurrency, osl, value))
        })() else {
            continue;
        };
        candidate_count += 1;
        let Some(value) = value else {
            dropped_non_finite += 1;
            continue;
        };
        if value < 0.0 {
            dropped_negative += 1;
            continue;
        }
        triples.push((concurrency, osl, value));
    }
    ensure!(
        candidate_count > 0,
        "itl_surface_fit: sweep aggregate has no candidate rows"
    );
    triples.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.total_cmp(&right.1)));
    let raw_points = triples
        .iter()
        .map(|(concurrency, osl, value)| {
            serde_json::json!({
                "concurrency": concurrency, "osl": osl, "itl_ms": value,
            })
        })
        .collect::<Vec<_>>();
    if triples.len() < 2 {
        return Ok(serde_json::json!({
            "swept_metric": "inter_token_latency", "stat": "avg",
            "swept_params": ["phases.profiling.concurrency", "datasets.main.prompts.osl"],
            "raw_points": raw_points,
            "surface": {"concurrency_axis": [], "osl_axis": [], "itl_grid": []},
            "surface_fit_failed": true,
            "error_reason": format!("itl_surface_fit: fewer than 2 finite-positive rows after dropping non-finite/negative ITL (kept {}, dropped {} non-finite + {} negative); check that streaming was enabled and that swept cells produced successful requests.", triples.len(), dropped_non_finite, dropped_negative),
        }));
    }
    let mut concurrency_axis = triples.iter().map(|point| point.0).collect::<Vec<_>>();
    concurrency_axis.sort_by(f64::total_cmp);
    concurrency_axis.dedup_by(|left, right| left.total_cmp(right).is_eq());
    let mut osl_axis = triples.iter().map(|point| point.1).collect::<Vec<_>>();
    osl_axis.sort_by(f64::total_cmp);
    osl_axis.dedup_by(|left, right| left.total_cmp(right).is_eq());
    let grid = concurrency_axis
        .iter()
        .map(|concurrency| {
            osl_axis
                .iter()
                .map(|osl| {
                    triples
                        .iter()
                        .rev()
                        .find(|point| point.0 == *concurrency && point.1 == *osl)
                        .map(|point| point.2)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Ok(serde_json::json!({
        "swept_metric": "inter_token_latency", "stat": "avg",
        "swept_params": ["phases.profiling.concurrency", "datasets.main.prompts.osl"],
        "raw_points": raw_points,
        "surface": {"concurrency_axis": concurrency_axis, "osl_axis": osl_axis, "itl_grid": grid},
        "surface_fit_failed": false,
    }))
}

type RecipeParetoCell = (u64, u64, u64, Option<f64>, Option<f64>, bool);

fn recipe_pareto_cells<A: RecipeAggregateView + ?Sized>(
    aggregate: &A,
) -> Result<Vec<RecipeParetoCell>> {
    let row_count = aggregate
        .row_count()
        .context("Pareto recipe aggregate lacks rows")?;
    let cells = (0..row_count)
        .filter_map(|row| {
            let integer = |full: &str, leaf: &str| aggregate.parameter(row, full, leaf)?.as_u64();
            Some((
                integer("datasets.main.prompts.isl", "isl")?,
                integer("datasets.main.prompts.osl", "osl")?,
                integer("phases.profiling.concurrency", "concurrency")?,
                aggregate
                    .aggregate_metric_mean(row, "time_to_first_token", "p95")?
                    .filter(|value| value.is_finite()),
                aggregate
                    .aggregate_metric_mean(row, "output_token_throughput", "avg")?
                    .filter(|value| value.is_finite()),
                false,
            ))
        })
        .collect::<Vec<_>>();
    ensure!(
        !cells.is_empty(),
        "Pareto recipe aggregate lacks finite cells"
    );
    Ok(cells)
}

fn recipe_pareto<A: RecipeAggregateView + ?Sized>(aggregate: &A) -> Result<Value> {
    let mut cells = recipe_pareto_cells(aggregate)?;
    for index in 0..cells.len() {
        let dominated = (0..cells.len()).any(|other| {
            let (Some(x), Some(y), Some(other_x), Some(other_y)) = (
                cells[index].3,
                cells[index].4,
                cells[other].3,
                cells[other].4,
            ) else {
                return false;
            };
            other != index && other_x <= x && other_y >= y && (other_x < x || other_y > y)
        });
        cells[index].5 = cells[index].3.is_some() && cells[index].4.is_some() && !dominated;
    }
    Ok(serde_json::json!({
        "x_metric": "time_to_first_token",
        "x_stat": "p95",
        "y_metric": "output_token_throughput",
        "y_stat": "avg",
        "cells": cells.into_iter().map(|(isl, osl, concurrency, x, y, optimal)| serde_json::json!({
            "isl": isl,
            "osl": osl,
            "concurrency": concurrency,
            "x": x,
            "y": y,
            "pareto_optimal": optimal,
        })).collect::<Vec<_>>(),
    }))
}

pub(crate) fn recipe_filter_json(filter: &SlaFilter) -> Value {
    serde_json::json!({
        "metric_tag": filter.metric_tag,
        "stat": filter.stat,
        "op": filter.op,
        "threshold": filter.threshold,
    })
}

pub(crate) fn recipe_row_breaches<A: RecipeAggregateView + ?Sized>(
    aggregate: &A,
    row: usize,
    filters: &[SlaFilter],
) -> Result<Vec<Value>> {
    let mut breaches = Vec::new();
    for filter in filters {
        let observed = recipe_filter_observed(aggregate, row, filter);
        let passed = match observed {
            None => false,
            Some(value) => match filter.op.as_str() {
                "lt" => value < filter.threshold,
                "le" => value <= filter.threshold,
                "gt" => value > filter.threshold,
                "ge" => value >= filter.threshold,
                op => bail!(
                    "SLA filter on {} has unsupported operator {op:?}",
                    filter.metric_tag
                ),
            },
        };
        if !passed {
            breaches.push(serde_json::json!({
                "metric_tag": filter.metric_tag,
                "stat": filter.stat,
                "op": filter.op,
                "threshold": filter.threshold,
                "observed": observed,
            }));
        }
    }
    Ok(breaches)
}

/// Read one filter's observed value from a sweep aggregate row.
///
/// The aggregate's metric map is keyed by **catalog** tags, while an authored
/// SLA filter may use any accepted adaptive-SLA spelling (`ttft`, `itl`,
/// `tpot`, `throughput`, `error_rate`, ...). Resolving the spelling through
/// [`aiperf_core::model::metrics::canonical_sla_metric_tag`] keeps this post-process
/// agreeing with the adaptive window evaluator, which honours the same
/// aliases. Without the resolution an alias finds no column, `observed` is
/// `null`, and every swept point is silently reported infeasible even when the
/// measured value satisfies the threshold.
fn recipe_filter_observed<A: RecipeAggregateView + ?Sized>(
    aggregate: &A,
    row: usize,
    filter: &SlaFilter,
) -> Option<f64> {
    if let Some(observed) = aggregate.metric_stat(row, &filter.metric_tag, &filter.stat) {
        return Some(observed);
    }
    let canonical = aiperf_core::model::metrics::canonical_sla_metric_tag(&filter.metric_tag)?;
    if canonical == filter.metric_tag {
        return None;
    }
    aggregate.metric_stat(row, canonical, &filter.stat)
}

fn recipe_sla_breach<A: RecipeAggregateView + ?Sized>(
    aggregate: &A,
    filters: &[SlaFilter],
) -> Result<Value> {
    let row_count = aggregate
        .row_count()
        .context("SLA breach recipe aggregate lacks rows")?;
    let swept_param = "phases.profiling.concurrency";
    let leaf = "concurrency";
    let mut rows = (0..row_count)
        .filter_map(|row| {
            let value = aggregate.parameter(row, swept_param, leaf)?;
            let numeric = value.as_f64()?;
            Some((numeric, value, row))
        })
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| left.0.total_cmp(&right.0));

    let mut points: Vec<Value> = Vec::new();
    for (numeric, raw, row) in rows {
        let breaches = recipe_row_breaches(aggregate, row, filters)?;
        if let Some(previous) = points
            .last_mut()
            .filter(|point| point.get(leaf).and_then(Value::as_f64) == Some(numeric))
        {
            if !breaches.is_empty() {
                previous["feasible"] = Value::Bool(false);
                previous["breaches"]
                    .as_array_mut()
                    .context("SLA breach point has invalid breach list")?
                    .extend(breaches);
            }
        } else {
            points.push(serde_json::json!({
                leaf: raw,
                "feasible": breaches.is_empty(),
                "breaches": breaches,
            }));
        }
    }
    let max_passing = points
        .iter()
        .filter(|point| point["feasible"] == Value::Bool(true))
        .max_by(|left, right| {
            left[leaf]
                .as_f64()
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&right[leaf].as_f64().unwrap_or(f64::NEG_INFINITY))
        })
        .map(|point| point[leaf].clone());
    let first_failing_point = points
        .iter()
        .filter(|point| point["feasible"] == Value::Bool(false))
        .min_by(|left, right| {
            left[leaf]
                .as_f64()
                .unwrap_or(f64::INFINITY)
                .total_cmp(&right[leaf].as_f64().unwrap_or(f64::INFINITY))
        });
    let first_failing = first_failing_point.map(|point| point[leaf].clone());
    let first_failing_breach = first_failing_point
        .and_then(|point| point["breaches"].as_array())
        .and_then(|breaches| breaches.first())
        .cloned();
    let mut seen_infeasible = false;
    let mut monotonic = true;
    for point in &points {
        if point["feasible"] == Value::Bool(false) {
            seen_infeasible = true;
        } else if seen_infeasible {
            monotonic = false;
            break;
        }
    }
    Ok(serde_json::json!({
        "swept_param": swept_param,
        "max_passing_concurrency": max_passing,
        "first_failing_concurrency": first_failing,
        "first_failing_breach": first_failing_breach,
        "all_points": points,
        "monotonicity_check": monotonic,
        "filters": filters.iter().map(recipe_filter_json).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use aiperf_core::model::report::aggregate_output::FailedTrial;
    use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
    use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
    use aiperf_core::model::report::aggregate_output::SummaryStat;
    use aiperf_core::model::report::aggregate_output::SweepCellAggregate;
    use aiperf_workloads::resolve::config::sweep::ParameterSweepMode;
    use serde_json::json;

    use super::*;
    use crate::sweep::publish::{publish_static_sweep_aggregate, static_sweep_relative};

    fn controls_with_handler(handler: &str, output_filename: &str) -> StaticSweepControls {
        StaticSweepControls {
            cooldown_seconds: 0.0,
            sla_filters: Vec::new(),
            post_process: Some(
                aiperf_workloads::resolve::config::document::ConfigPostProcess {
                    handler: handler.to_owned(),
                    params: BTreeMap::new(),
                    output_filename: output_filename.to_owned(),
                },
            ),
            recipe_name: None,
            iteration_order: ParameterSweepMode::Independent,
            same_seed: false,
        }
    }

    #[test]
    fn post_process_catalog_matches_the_oracle_declaration() {
        // The oracle's plugin registry declares the
        // `search_recipe_post_process` category.
        assert_eq!(
            post_process_handler_names(),
            vec![
                "degradation_knee_detect",
                "itl_surface_fit",
                "pareto_sweep_export",
                "sla_breach_knee",
                "ttft_curve_fit",
            ]
        );
    }

    #[test]
    fn post_process_catalog_is_exactly_the_compiled_handlers() {
        // The catalog is the declaration `aiperf plugins` projects; the match
        // in `sampling_recipe_post_process` is the dispatch. They must name the
        // same set or the introspection surface would advertise a handler the
        // product cannot run.
        let compiled = [
            RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            RecipePostProcessKind::TtftCurve,
            RecipePostProcessKind::ItlSurface,
            RecipePostProcessKind::SlaBreach {
                filters: Vec::new(),
            },
            RecipePostProcessKind::Pareto,
        ]
        .map(|kind| kind.handler_name());
        let mut compiled = compiled.to_vec();
        compiled.sort_unstable();
        assert_eq!(post_process_handler_names(), compiled);
    }

    #[test]
    fn every_catalog_name_round_trips_through_the_dispatch() {
        // The catalog is what `aiperf plugins` advertises; the `match` in
        // `sampling_recipe_post_process` is what the product executes. Feeding
        // every advertised name back through the dispatch is what pins those
        // two together: renaming a match arm leaves the catalog and
        // `handler_name()` agreeing while the product refuses a name it
        // advertises.
        for name in post_process_handler_names() {
            let (params, output_filename) = match name {
                "degradation_knee_detect" => (
                    BTreeMap::from([
                        ("metric_tag".to_owned(), json!("request_latency")),
                        ("stat".to_owned(), json!("p99")),
                        ("threshold_pct".to_owned(), json!(0.2)),
                    ]),
                    "degradation_knee.json",
                ),
                "ttft_curve_fit" => (BTreeMap::new(), "prefill_curve.json"),
                "itl_surface_fit" => (BTreeMap::new(), "decode_itl_surface.json"),
                "sla_breach_knee" => (BTreeMap::new(), "sla_breach.json"),
                "pareto_sweep_export" => (BTreeMap::new(), "pareto_sweep.json"),
                other => panic!("catalog name {other:?} has no dispatch expectation"),
            };
            let controls = StaticSweepControls {
                cooldown_seconds: 0.0,
                sla_filters: Vec::new(),
                post_process: Some(
                    aiperf_workloads::resolve::config::document::ConfigPostProcess {
                        handler: name.to_owned(),
                        params,
                        output_filename: output_filename.to_owned(),
                    },
                ),
                recipe_name: None,
                iteration_order: ParameterSweepMode::Independent,
                same_seed: false,
            };

            let parsed = sampling_recipe_post_process(&controls, "sampling sweep")
                .unwrap_or_else(|error| panic!("{name} is advertised but refused: {error:#}"))
                .expect("an authored postProcess yields a kind");
            assert_eq!(parsed.kind.handler_name(), name);
            assert_eq!(parsed.kind.artifact_filename(), output_filename);
        }
    }

    #[test]
    fn post_process_handler_accepts_the_oracle_normalized_spellings() {
        // The oracle resolves `postProcess.handler` through
        // `_PluginRegistry.get_entry`, which lowercases and folds `-` to `_`, so
        // these spellings name `ttft_curve_fit` upstream. A native exact match
        // would refuse them while its refusal claimed to list the registered
        // types, which reads as oracle-faithful when it is not.
        for spelling in ["TTFT_CURVE_FIT", "ttft-curve-fit", "Ttft-Curve-Fit"] {
            let controls = controls_with_handler(spelling, "prefill_curve.json");
            let parsed = sampling_recipe_post_process(&controls, "sampling sweep")
                .unwrap_or_else(|error| panic!("{spelling} must resolve: {error:#}"))
                .expect("an authored postProcess yields a kind");
            assert_eq!(parsed.kind.handler_name(), "ttft_curve_fit", "{spelling}");
        }
    }

    #[test]
    fn every_post_process_descriptor_is_unique_and_described() {
        let mut seen = std::collections::BTreeSet::new();
        for handler in POST_PROCESS_HANDLERS {
            assert!(
                seen.insert(handler.name),
                "duplicate handler {}",
                handler.name
            );
            assert!(
                !handler.description.trim().is_empty(),
                "handler {} has no description",
                handler.name
            );
            assert!(
                !handler.description.contains('\n'),
                "handler {} description must be one line",
                handler.name
            );
        }
    }

    #[test]
    fn unknown_post_process_handler_refusal_names_the_registered_types() {
        let error = sampling_recipe_post_process(
            &controls_with_handler("curve", "curve.json"),
            "sampling sweep",
        )
        .expect_err("an unregistered handler must be refused");

        let message = error.to_string();
        assert!(
            message.contains(
                "sampling sweep postProcess handler \"curve\" is not a registered \
                 search_recipe_post_process type"
            ),
            "{message}"
        );
        for name in post_process_handler_names() {
            assert!(message.contains(name), "{name} missing from: {message}");
        }
    }

    #[test]
    fn degradation_recipe_matches_python_dynamic_schema() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let sweep = artifacts.path().join("sweep_aggregate");
        std::fs::create_dir(&sweep).expect("create sweep directory");
        std::fs::write(
            sweep.join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&serde_json::json!({
                "per_combination_metrics": [
                    {
                        "parameters": {"concurrency": 1},
                        "metrics": {
                            "request_latency_p99": {"mean": 10.0},
                            "request_error_rate": {"avg": 0.0}
                        }
                    },
                    {
                        "parameters": {"concurrency": 2},
                        "metrics": {
                            "request_latency_p99": {"mean": 13.0},
                            "request_error_rate": {"avg": 2.0}
                        }
                    }
                ]
            }))
            .expect("serialize aggregate fixture"),
        )
        .expect("write aggregate fixture");
        let filter = SlaFilter {
            metric_tag: "request_error_rate".to_owned(),
            stat: "avg".to_owned(),
            op: "lt".to_owned(),
            threshold: 1.0,
        };
        let post_process = RecipePostProcess {
            kind: RecipePostProcessKind::DegradationKnee {
                threshold: 0.20,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            filters: vec![filter.clone()],
            tiers: vec![
                ConfigSearchTier {
                    label: "preferred".to_owned(),
                    filters: vec![filter.clone()],
                    ordering_rank: None,
                },
                ConfigSearchTier {
                    label: "fallback".to_owned(),
                    filters: vec![filter],
                    ordering_rank: None,
                },
            ],
        };

        let pinned = PinnedArtifactRoot::open(artifacts.path()).unwrap();
        publish_recipe_post_process(&pinned, Path::new("sweep_aggregate"), &post_process)
            .expect("publish native recipe artifact");
        let artifact: Value = serde_json::from_slice(
            &std::fs::read(sweep.join("degradation_knee.json"))
                .expect("read native recipe artifact"),
        )
        .expect("decode native recipe artifact");

        assert_eq!(
            artifact,
            serde_json::json!({
                "baseline_concurrency": 1,
                "baseline_p99": 10.0,
                "knee_concurrency": 2,
                "knee_p99": 13.0,
                "threshold_pct": 0.2,
                "swept_metric": "request_latency",
                "stat": "p99",
                "swept_param": "phases.profiling.concurrency",
                "all_points": [
                    {"concurrency": 1, "p99": 10.0},
                    {"concurrency": 2, "p99": 13.0},
                ],
            })
        );
    }

    #[test]
    fn recipe_publication_uses_unsanitized_typed_sweep_before_json_rendering() {
        use aiperf_core::model::report::aggregate_output::ConfidenceAggregate;
        use aiperf_core::model::report::aggregate_output::ConfidenceMetric;

        let cell = |concurrency: u64, mean: AggregateNumber| {
            let metric = ConfidenceMetric {
                mean,
                std: AggregateNumber::Finite(0.0),
                min: mean,
                max: mean,
                cv: AggregateNumber::Finite(0.0),
                se: AggregateNumber::Finite(0.0),
                ci_low: mean,
                ci_high: mean,
                t_critical: AggregateNumber::Unavailable,
                unit: "ms".to_owned(),
            };
            SweepCellAggregate::from_confidence(
                format!("concurrency-{concurrency}"),
                vec![(
                    "phases.profiling.concurrency".to_owned(),
                    Value::from(concurrency),
                )],
                ConfidenceAggregate {
                    dataset_provenance: None,

                    submission: None,

                    num_runs: 1,
                    num_successful_runs: 1,
                    failed_runs: Vec::new(),
                    confidence_level: 0.95,
                    run_labels: vec!["run_0001".to_owned()],
                    single_run: true,
                    cooldown_seconds: 0.0,
                    metrics: BTreeMap::from([("request_latency_p99".to_owned(), metric)]),
                },
            )
        };
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        let aggregate = publish_static_sweep_aggregate(
            artifacts.path(),
            Some(&pinned),
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![
                cell(1, AggregateNumber::Finite(10.0)),
                cell(2, AggregateNumber::PositiveInfinity),
                cell(3, AggregateNumber::Finite(14.0)),
            ],
            &[],
            None,
            false,
        )
        .expect("publish typed sweep")
        .expect("successful sweep aggregate");
        let sweep = artifacts.path().join("sweep_aggregate");
        let rendered: Value = serde_json::from_slice(
            &std::fs::read(sweep.join("profile_export_aiperf_sweep.json"))
                .expect("read rendered sweep"),
        )
        .expect("decode rendered sweep");
        assert_eq!(
            rendered["per_combination_metrics"][1]["metrics"]["request_latency_p99"]["mean"],
            Value::Null,
            "public aggregate JSON must remain finite-number safe"
        );

        publish_recipe_post_process_from_aggregate(
            &pinned,
            Path::new("sweep_aggregate"),
            &RecipePostProcess {
                kind: RecipePostProcessKind::DegradationKnee {
                    threshold: 0.2,
                    metric: "request_latency".to_owned(),
                    stat: "p99".to_owned(),
                },
                filters: Vec::new(),
                tiers: Vec::new(),
            },
            &aggregate,
        )
        .expect("publish recipe from typed aggregate");
        let recipe: Value = serde_json::from_slice(
            &std::fs::read(sweep.join("degradation_knee.json")).expect("read degradation recipe"),
        )
        .expect("decode degradation recipe");
        assert_eq!(recipe["knee_concurrency"], 2);
        assert_eq!(recipe["knee_p99"], Value::Null);
    }

    #[test]
    fn single_trial_recipe_artifacts_use_the_requested_statistics() {
        let cell = |concurrency: u64,
                    latency_avg: f64,
                    latency_p99: f64,
                    ttft_avg: f64,
                    ttft_p95: f64,
                    throughput: f64| {
            SweepCellAggregate::from_single_observation(
                format!("concurrency-{concurrency}"),
                vec![
                    ("datasets.main.prompts.isl".to_owned(), Value::from(128)),
                    ("datasets.main.prompts.osl".to_owned(), Value::from(64)),
                    (
                        "phases.profiling.concurrency".to_owned(),
                        Value::from(concurrency),
                    ),
                ],
                RunSummaryObservation {
                    dataset_provenance: None,
                    submission: None,
                    metrics: BTreeMap::from([
                        (
                            "request_latency".to_owned(),
                            SummaryMetricObservation {
                                unit: "ms".to_owned(),
                                stats: BTreeMap::from([
                                    (SummaryStat::Avg, latency_avg),
                                    (SummaryStat::P99, latency_p99),
                                ]),
                            },
                        ),
                        (
                            "time_to_first_token".to_owned(),
                            SummaryMetricObservation {
                                unit: "ms".to_owned(),
                                stats: BTreeMap::from([
                                    (SummaryStat::Avg, ttft_avg),
                                    (SummaryStat::P95, ttft_p95),
                                ]),
                            },
                        ),
                        (
                            "output_token_throughput".to_owned(),
                            SummaryMetricObservation {
                                unit: "tokens/s".to_owned(),
                                stats: BTreeMap::from([(SummaryStat::Avg, throughput)]),
                            },
                        ),
                    ]),
                },
                Vec::new(),
            )
        };

        for use_typed_aggregate in [true, false] {
            let artifacts = tempfile::tempdir().expect("artifact root");
            let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
            let aggregate = publish_static_sweep_aggregate(
                artifacts.path(),
                Some(&pinned),
                false,
                ParameterSweepMode::Independent,
                0.95,
                vec![
                    cell(1, 10.0, 100.0, 5.0, 100.0, 50.0),
                    cell(2, 20.0, 110.0, 4.0, 110.0, 40.0),
                ],
                &[],
                None,
                false,
            )
            .expect("publish single-trial sweep")
            .expect("successful sweep aggregate");
            let recipe = |kind| RecipePostProcess {
                kind,
                filters: Vec::new(),
                tiers: Vec::new(),
            };
            let degradation = recipe(RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            });
            let pareto = recipe(RecipePostProcessKind::Pareto);
            if use_typed_aggregate {
                publish_recipe_post_process_from_aggregate(
                    &pinned,
                    Path::new("sweep_aggregate"),
                    &degradation,
                    &aggregate,
                )
                .expect("publish typed degradation artifact");
                publish_recipe_post_process_from_aggregate(
                    &pinned,
                    Path::new("sweep_aggregate"),
                    &pareto,
                    &aggregate,
                )
                .expect("publish typed Pareto artifact");
            } else {
                publish_recipe_post_process(&pinned, Path::new("sweep_aggregate"), &degradation)
                    .expect("publish serialized degradation artifact");
                publish_recipe_post_process(&pinned, Path::new("sweep_aggregate"), &pareto)
                    .expect("publish serialized Pareto artifact");
            }

            let sweep = artifacts.path().join("sweep_aggregate");
            let degradation: Value = serde_json::from_slice(
                &std::fs::read(sweep.join("degradation_knee.json"))
                    .expect("read raw degradation artifact"),
            )
            .expect("decode raw degradation artifact");
            assert_eq!(
                degradation,
                json!({
                    "baseline_concurrency": 1,
                    "baseline_p99": 100.0,
                    "knee_concurrency": null,
                    "knee_p99": null,
                    "threshold_pct": 0.2,
                    "swept_metric": "request_latency",
                    "stat": "p99",
                    "swept_param": "phases.profiling.concurrency",
                    "all_points": [
                        {"concurrency": 1, "p99": 100.0},
                        {"concurrency": 2, "p99": 110.0},
                    ],
                }),
                "typed aggregate: {use_typed_aggregate}"
            );

            let pareto: Value = serde_json::from_slice(
                &std::fs::read(sweep.join("pareto_sweep.json")).expect("read raw Pareto artifact"),
            )
            .expect("decode raw Pareto artifact");
            assert_eq!(
                pareto,
                json!({
                    "x_metric": "time_to_first_token",
                    "x_stat": "p95",
                    "y_metric": "output_token_throughput",
                    "y_stat": "avg",
                    "cells": [
                        {
                            "isl": 128,
                            "osl": 64,
                            "concurrency": 1,
                            "x": 100.0,
                            "y": 50.0,
                            "pareto_optimal": true,
                        },
                        {
                            "isl": 128,
                            "osl": 64,
                            "concurrency": 2,
                            "x": 110.0,
                            "y": 40.0,
                            "pareto_optimal": false,
                        },
                    ],
                }),
                "typed aggregate: {use_typed_aggregate}"
            );
        }
    }

    #[test]
    fn negative_infinity_confidence_mean_is_unavailable_to_recipe_selection() {
        assert_eq!(
            aggregate_number_value(AggregateNumber::NegativeInfinity),
            None
        );
    }

    #[test]
    fn mean_overflow_preserves_the_original_unavailable_degradation_baseline() {
        use crate::sweep::trials::{ProfileRunResult, aggregate_confidence};

        let confidence = |values: &[f64]| {
            let results = values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    ProfileRunResult::succeeded(
                        index as u32,
                        format!("run_{index}"),
                        std::path::PathBuf::from(format!("run_{index}")),
                        RunSummaryObservation {
                            metrics: BTreeMap::from([(
                                "request_latency".to_owned(),
                                SummaryMetricObservation {
                                    unit: "ms".to_owned(),
                                    stats: BTreeMap::from([(SummaryStat::Avg, *value)]),
                                },
                            )]),
                            ..Default::default()
                        },
                    )
                })
                .collect::<Vec<_>>();
            aggregate_confidence(&results, 0.95, 0.0).expect("aggregate finite observations")
        };
        let overflowed = confidence(&[f64::MAX, -f64::MAX]);
        let metric = &overflowed.metrics["request_latency_avg"];
        assert_eq!(metric.mean, AggregateNumber::Unavailable);
        assert_eq!(metric.min, AggregateNumber::Finite(-f64::MAX));
        assert_eq!(metric.max, AggregateNumber::Finite(f64::MAX));
        for unavailable in [
            metric.std,
            metric.cv,
            metric.se,
            metric.ci_low,
            metric.ci_high,
        ] {
            assert_eq!(unavailable, AggregateNumber::Unavailable);
        }
        assert!(matches!(metric.t_critical, AggregateNumber::Finite(_)));

        let cell = |concurrency, aggregate| {
            SweepCellAggregate::from_confidence(
                format!("concurrency-{concurrency}"),
                vec![(
                    "phases.profiling.concurrency".to_owned(),
                    Value::from(concurrency),
                )],
                aggregate,
            )
        };
        let typed = SweepAggregate::from_cells(
            "repeated",
            0.95,
            vec![cell(1, overflowed), cell(2, confidence(&[10.0, 20.0]))],
        )
        .expect("valid confidence aggregate");
        let serialized = aiperf_results::export::aggregate_sweep::sweep_json_value(&typed);

        fn assert_original_baseline<A: RecipeAggregateView>(aggregate: &A) {
            let points = recipe_metric_points(
                aggregate,
                "phases.profiling.concurrency",
                "request_latency",
                "avg",
            )
            .expect("both metric points remain present");
            assert_eq!(points, vec![(1.0, None), (2.0, Some(15.0))]);
            let error = recipe_degradation(aggregate, 0.2, "request_latency", "avg")
                .expect_err("an unavailable original baseline must not re-base to concurrency 2");
            assert_eq!(
                error.to_string(),
                "degradation recipe baseline is unavailable or non-finite"
            );
        }
        assert_original_baseline(&typed);
        assert_original_baseline(&serialized);
    }

    #[test]
    fn single_trial_recipes_leave_an_undefined_statistic_unavailable() {
        let cell = SweepCellAggregate::from_single_observation(
            "concurrency-1",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(1))],
            RunSummaryObservation {
                dataset_provenance: None,
                submission: None,
                metrics: BTreeMap::from([(
                    "request_latency".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: BTreeMap::from([(SummaryStat::Avg, 10.0)]),
                    },
                )]),
            },
            Vec::new(),
        );
        let typed = SweepAggregate::from_cells("independent", 0.95, vec![cell])
            .expect("valid single-trial aggregate");
        let serialized = json!({"per_combination_metrics": [{
            "parameters": {"concurrency": 1},
            "metrics": {"request_latency": {"mean": 10.0, "avg": 10.0}},
        }]});

        assert_eq!(
            typed.aggregate_metric_mean(0, "request_latency", "p99"),
            Some(None)
        );
        assert_eq!(
            serialized.aggregate_metric_mean(0, "request_latency", "p99"),
            Some(None)
        );
        assert_eq!(typed.metric_stat(0, "request_latency", "p99"), None);
        assert_eq!(serialized.metric_stat(0, "request_latency", "p99"), None);

        let typed_error = recipe_degradation(&typed, 0.2, "request_latency", "p99")
            .expect_err("an undefined typed baseline must fail");
        let serialized_error = recipe_degradation(&serialized, 0.2, "request_latency", "p99")
            .expect_err("an undefined serialized baseline must fail");
        for error in [typed_error, serialized_error] {
            assert_eq!(
                error.to_string(),
                "degradation recipe baseline is unavailable or non-finite"
            );
        }
    }

    #[test]
    fn static_sweep_recipe_and_sla_policy_affect_published_aggregate() {
        use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;

        let cell = |concurrency: u64, throughput: f64, latency: f64| {
            SweepCellAggregate::from_single_observation(
                format!("concurrency-{concurrency}"),
                vec![(
                    "phases.profiling.concurrency".to_owned(),
                    Value::from(concurrency),
                )],
                RunSummaryObservation {
                    dataset_provenance: None,

                    submission: None,

                    metrics: BTreeMap::from([
                        (
                            "request_throughput".to_owned(),
                            SummaryMetricObservation {
                                unit: "requests/s".to_owned(),
                                stats: BTreeMap::from([(SummaryStat::Avg, throughput)]),
                            },
                        ),
                        (
                            "request_latency".to_owned(),
                            SummaryMetricObservation {
                                unit: "ms".to_owned(),
                                stats: BTreeMap::from([(SummaryStat::P99, latency)]),
                            },
                        ),
                    ]),
                },
                Vec::new(),
            )
        };
        let filter = SlaFilter {
            metric_tag: "request_latency".to_owned(),
            stat: "p99".to_owned(),
            op: "le".to_owned(),
            threshold: 100.0,
        };
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        let aggregate = publish_static_sweep_aggregate(
            artifacts.path(),
            Some(&pinned),
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![cell(1, 100.0, 50.0), cell(2, 200.0, 150.0)],
            std::slice::from_ref(&filter),
            None,
            false,
        )
        .expect("publish policy-aware sweep")
        .expect("successful aggregate");

        assert_eq!(
            aggregate
                .best_configurations
                .best_throughput
                .as_ref()
                .unwrap()
                .parameters["concurrency"],
            Value::from(1)
        );
        assert_eq!(
            aggregate.pareto_optimal,
            vec![BTreeMap::from([("concurrency".to_owned(), Value::from(1))])]
        );
        let published: Value = serde_json::from_slice(
            &std::fs::read(
                artifacts
                    .path()
                    .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
            )
            .expect("read policy-aware sweep JSON"),
        )
        .expect("decode policy-aware sweep JSON");
        assert!(published["metadata"].get("recipe_name").is_none());
        assert_eq!(
            published["metadata"]["sla_constraints"],
            json!({
                "active_filters": [{
                    "metric_tag": "request_latency",
                    "stat": "p99",
                    "op": "le",
                    "threshold": 100.0,
                }],
                "feasible_count": 1,
                "infeasible_count": 1,
            })
        );
    }

    #[test]
    fn recipe_post_process_uses_repeated_multirun_aggregate_directory() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let relative = static_sweep_relative(true, ParameterSweepMode::Repeated);
        let sweep = artifacts.path().join(&relative);
        std::fs::create_dir_all(&sweep).expect("create repeated sweep directory");
        std::fs::write(
            sweep.join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&json!({"per_combination_metrics": [
                {"parameters": {"concurrency": 1}, "metrics": {"request_latency_p99": {"mean": 10.0}}},
                {"parameters": {"concurrency": 2}, "metrics": {"request_latency_p99": {"mean": 13.0}}},
            ]}))
            .expect("encode aggregate"),
        )
        .expect("write aggregate");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        let post_process = RecipePostProcess {
            kind: RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            filters: Vec::new(),
            tiers: Vec::new(),
        };

        publish_recipe_post_process(&pinned, &relative, &post_process)
            .expect("publish repeated recipe output");

        assert!(sweep.join("degradation_knee.json").is_file());
        assert!(!artifacts.path().join("sweep_aggregate").exists());
    }

    #[test]
    fn recipe_post_process_runs_for_mixed_success_and_failed_cells() {
        use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
        use aiperf_core::model::report::aggregate_output::SummaryStat;

        let successful = SweepCellAggregate::from_single_observation(
            "concurrency-1",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(1))],
            RunSummaryObservation {
                dataset_provenance: None,

                submission: None,

                metrics: BTreeMap::from([(
                    "request_latency".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: BTreeMap::from([(SummaryStat::Avg, 10.0), (SummaryStat::P99, 10.0)]),
                    },
                )]),
            },
            Vec::new(),
        );
        let failed = SweepCellAggregate::failed(
            "concurrency-2",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(2))],
            vec![FailedTrial {
                label: "run_0001".to_owned(),
                error: Some("connection refused".to_owned()),
            }],
        );
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        publish_static_sweep_aggregate(
            artifacts.path(),
            Some(&pinned),
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![successful, failed],
            &[],
            None,
            false,
        )
        .expect("publish mixed sweep aggregate");
        publish_recipe_post_process_quarantined(
            &pinned,
            Path::new("sweep_aggregate"),
            &RecipePostProcess {
                kind: RecipePostProcessKind::DegradationKnee {
                    threshold: 0.2,
                    metric: "request_latency".to_owned(),
                    stat: "p99".to_owned(),
                },
                filters: Vec::new(),
                tiers: Vec::new(),
            },
        );

        let sweep = artifacts.path().join("sweep_aggregate");
        assert!(sweep.join("profile_export_aiperf_sweep.json").is_file());
        assert!(sweep.join("degradation_knee.json").is_file());
        assert!(!sweep.join("post_process_errors.json").exists());
    }

    #[test]
    fn adaptive_recipe_retry_verifies_output_and_archives_stale_error() {
        use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
        use aiperf_core::model::report::aggregate_output::SummaryStat;

        let successful = SweepCellAggregate::from_single_observation(
            "concurrency-1",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(1))],
            RunSummaryObservation {
                dataset_provenance: None,
                submission: None,
                metrics: BTreeMap::from([(
                    "request_latency".to_owned(),
                    SummaryMetricObservation {
                        unit: "ms".to_owned(),
                        stats: BTreeMap::from([(SummaryStat::Avg, 10.0), (SummaryStat::P99, 10.0)]),
                    },
                )]),
            },
            Vec::new(),
        );
        let aggregate = SweepAggregate::from_cells("independent", 0.95, vec![successful])
            .expect("build adaptive recipe input");
        let post_process = RecipePostProcess {
            kind: RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            filters: Vec::new(),
            tiers: Vec::new(),
        };
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        pinned
            .ensure_directory(Path::new("sweep_aggregate"))
            .expect("create sweep root");
        publish_adaptive_recipe_post_process_from_aggregate_quarantined(
            &pinned,
            Path::new("sweep_aggregate"),
            &post_process,
            &aggregate,
        );
        let recipe = artifacts
            .path()
            .join("sweep_aggregate/degradation_knee.json");
        let expected = std::fs::read(&recipe).expect("read first recipe generation");
        std::fs::write(
            artifacts
                .path()
                .join("sweep_aggregate/post_process_errors.json"),
            b"stale error",
        )
        .unwrap();

        publish_adaptive_recipe_post_process_from_aggregate_quarantined(
            &pinned,
            Path::new("sweep_aggregate"),
            &post_process,
            &aggregate,
        );

        assert_eq!(std::fs::read(&recipe).unwrap(), expected);
        assert!(
            !artifacts
                .path()
                .join("sweep_aggregate/post_process_errors.json")
                .exists()
        );
    }

    #[test]
    fn recipe_post_process_failure_is_quarantined_beside_standard_aggregate() {
        let successful = SweepCellAggregate::from_confidence(
            "missing-metric",
            vec![("phases.profiling.concurrency".to_owned(), Value::from(1))],
            aiperf_core::model::report::aggregate_output::ConfidenceAggregate {
                dataset_provenance: None,

                submission: None,

                num_runs: 1,
                num_successful_runs: 1,
                failed_runs: Vec::new(),
                confidence_level: 0.95,
                run_labels: vec!["run_0001".to_owned()],
                single_run: true,
                cooldown_seconds: 0.0,
                metrics: BTreeMap::new(),
            },
        );
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        publish_static_sweep_aggregate(
            artifacts.path(),
            Some(&pinned),
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![successful],
            &[],
            None,
            false,
        )
        .expect("publish standard aggregate");
        publish_recipe_post_process_quarantined(
            &pinned,
            Path::new("sweep_aggregate"),
            &RecipePostProcess {
                kind: RecipePostProcessKind::DegradationKnee {
                    threshold: 0.2,
                    metric: "request_latency".to_owned(),
                    stat: "p99".to_owned(),
                },
                filters: Vec::new(),
                tiers: Vec::new(),
            },
        );

        let sweep = artifacts.path().join("sweep_aggregate");
        assert!(sweep.join("profile_export_aiperf_sweep.json").is_file());
        assert!(sweep.join("profile_export_aiperf_sweep.csv").is_file());
        assert!(!sweep.join("degradation_knee.json").exists());
        let error: Value = serde_json::from_slice(
            &std::fs::read(sweep.join("post_process_errors.json"))
                .expect("read quarantined post-process error"),
        )
        .expect("decode quarantined post-process error");
        assert_eq!(error["handler"], "degradation_knee_detect");
        assert_eq!(error["output_filename"], "degradation_knee.json");
        assert_eq!(error["type"], "ValueError");
        assert!(
            error["error"]
                .as_str()
                .is_some_and(|error| !error.is_empty())
        );
    }

    #[test]
    fn recipe_post_process_quarantine_records_decode_and_filesystem_error_classes() {
        let post_process = RecipePostProcess {
            kind: RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            filters: Vec::new(),
            tiers: Vec::new(),
        };

        let corrupt_artifacts = tempfile::tempdir().expect("corrupt artifact root");
        let corrupt_sweep = corrupt_artifacts.path().join("sweep_aggregate");
        std::fs::create_dir(&corrupt_sweep).expect("create corrupt sweep directory");
        std::fs::write(
            corrupt_sweep.join("profile_export_aiperf_sweep.json"),
            b"{not-json",
        )
        .expect("write corrupt sweep aggregate");
        let corrupt_pinned =
            PinnedArtifactRoot::open(corrupt_artifacts.path()).expect("pin corrupt artifacts");
        publish_recipe_post_process_quarantined(
            &corrupt_pinned,
            Path::new("sweep_aggregate"),
            &post_process,
        );
        let corrupt_error: Value = serde_json::from_slice(
            &std::fs::read(corrupt_sweep.join("post_process_errors.json"))
                .expect("read corrupt aggregate sidecar"),
        )
        .expect("decode corrupt aggregate sidecar");
        assert_eq!(corrupt_error["type"], "JSONDecodeError");

        let missing_artifacts = tempfile::tempdir().expect("missing artifact root");
        let missing_sweep = missing_artifacts.path().join("sweep_aggregate");
        std::fs::create_dir(&missing_sweep).expect("create missing sweep directory");
        let missing_pinned =
            PinnedArtifactRoot::open(missing_artifacts.path()).expect("pin missing artifacts");
        publish_recipe_post_process_quarantined(
            &missing_pinned,
            Path::new("sweep_aggregate"),
            &post_process,
        );
        let missing_error: Value = serde_json::from_slice(
            &std::fs::read(missing_sweep.join("post_process_errors.json"))
                .expect("read missing aggregate sidecar"),
        )
        .expect("decode missing aggregate sidecar");
        assert_eq!(missing_error["type"], "FileNotFoundError");
    }

    #[test]
    fn ttft_recipe_matches_python_quadratic_and_below_floor_shapes() {
        let quadratic =
            recipe_ttft_curve(vec![(1.0, Some(1.0)), (2.0, Some(2.0)), (3.0, Some(20.0))])
                .expect("fit quadratic TTFT fixture");
        assert_eq!(quadratic["fit_form"], "quadratic");
        assert_eq!(quadratic["below_floor"], false);
        assert_eq!(
            quadratic["raw_points"],
            json!([
                {"isl": 1.0, "ttft_ms": 1.0},
                {"isl": 2.0, "ttft_ms": 2.0},
                {"isl": 3.0, "ttft_ms": 20.0},
            ])
        );
        assert!(quadratic["r_squared"].as_f64().unwrap_or_default() > 0.999_999);
        let coefficients = quadratic["coefficients"].as_array().unwrap();
        for (actual, expected) in coefficients.iter().zip([8.5, -24.5, 17.0]) {
            assert!((actual.as_f64().unwrap() - expected).abs() < 1e-10);
        }

        let below_floor = recipe_ttft_curve(vec![
            (1.0, Some(1.0)),
            (2.0, Some(2.0)),
            (3.0, Some(1.0)),
            (4.0, Some(2.0)),
        ])
        .expect("fit poor TTFT fixture");
        assert_eq!(below_floor["below_floor"], true);
        assert_eq!(below_floor["r_squared_floor"], 0.85);
    }

    #[test]
    fn itl_recipe_matches_python_sparse_axes_grid_and_nulls() {
        let aggregate = json!({"per_combination_metrics": [
            {"parameters": {"concurrency": 2, "osl": 64}, "metrics": {"inter_token_latency_avg": {"mean": 12.0}}},
            {"parameters": {"concurrency": 1, "osl": 64}, "metrics": {"inter_token_latency_avg": {"mean": 10.0}}},
            {"parameters": {"concurrency": 1, "osl": 128}, "metrics": {"inter_token_latency_avg": {"mean": 11.0}}},
        ]});
        let artifact = recipe_itl_surface(&aggregate).expect("build sparse ITL surface");
        assert_eq!(artifact["surface"]["concurrency_axis"], json!([1.0, 2.0]));
        assert_eq!(artifact["surface"]["osl_axis"], json!([64.0, 128.0]));
        assert_eq!(
            artifact["surface"]["itl_grid"],
            json!([[10.0, 11.0], [12.0, null]])
        );
        assert_eq!(artifact["surface_fit_failed"], false);
    }

    #[test]
    fn sla_recipe_matches_python_non_monotonic_complete_breach_details() {
        let aggregate = json!({"per_combination_metrics": [
            {"parameters": {"concurrency": 1}, "metrics": {"time_to_first_token": {"p95": 100.0}}},
            {"parameters": {"concurrency": 2}, "metrics": {"time_to_first_token": {"p95": 250.0}}},
            {"parameters": {"concurrency": 3}, "metrics": {"time_to_first_token": {"p95": 150.0}}},
        ]});
        let filters = vec![SlaFilter {
            metric_tag: "time_to_first_token".to_owned(),
            stat: "p95".to_owned(),
            op: "lt".to_owned(),
            threshold: 200.0,
        }];
        let artifact = recipe_sla_breach(&aggregate, &filters).expect("build SLA breach fixture");
        assert_eq!(artifact["max_passing_concurrency"], 3);
        assert_eq!(artifact["first_failing_concurrency"], 2);
        assert_eq!(artifact["monotonicity_check"], false);
        assert_eq!(
            artifact["first_failing_breach"],
            json!({
                "metric_tag": "time_to_first_token", "stat": "p95", "op": "lt",
                "threshold": 200.0, "observed": 250.0,
            })
        );
        assert_eq!(artifact["all_points"][1]["feasible"], false);
        assert_eq!(
            artifact["all_points"][1]["breaches"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn sla_breach_serialized_multirun_uses_requested_extrema_not_mean() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let sweep = artifacts.path().join("sweep_aggregate");
        std::fs::create_dir(&sweep).expect("create sweep directory");
        std::fs::write(
            sweep.join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&json!({"per_combination_metrics": [
                {
                    "parameters": {"concurrency": 1},
                    "metrics": {
                        "request_latency_min": {"mean": 10.0, "min": 4.0, "max": 20.0},
                        "request_latency_max": {"mean": 10.0, "min": 4.0, "max": 20.0},
                    },
                },
                {
                    "parameters": {"concurrency": 2},
                    "metrics": {
                        "request_latency_min": {"mean": 10.0, "min": 6.0, "max": 12.0},
                        "request_latency_max": {"mean": 10.0, "min": 6.0, "max": 12.0},
                    },
                },
            ]}))
            .expect("encode serialized multi-trial aggregate"),
        )
        .expect("write serialized multi-trial aggregate");
        let filters = vec![
            SlaFilter {
                metric_tag: "request_latency".to_owned(),
                stat: "min".to_owned(),
                op: "ge".to_owned(),
                threshold: 5.0,
            },
            SlaFilter {
                metric_tag: "request_latency".to_owned(),
                stat: "max".to_owned(),
                op: "le".to_owned(),
                threshold: 15.0,
            },
        ];
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        publish_recipe_post_process(
            &pinned,
            Path::new("sweep_aggregate"),
            &RecipePostProcess {
                kind: RecipePostProcessKind::SlaBreach { filters },
                filters: Vec::new(),
                tiers: Vec::new(),
            },
        )
        .expect("publish serialized multi-trial SLA artifact");

        let artifact: Value = serde_json::from_slice(
            &std::fs::read(sweep.join("sla_breach.json")).expect("read raw SLA artifact"),
        )
        .expect("decode raw SLA artifact");
        assert_eq!(artifact["max_passing_concurrency"], 2);
        assert_eq!(artifact["first_failing_concurrency"], 1);
        assert_eq!(artifact["all_points"][0]["feasible"], false);
        assert_eq!(artifact["all_points"][1]["feasible"], true);
        assert_eq!(
            artifact["all_points"][0]["breaches"],
            json!([
                {
                    "metric_tag": "request_latency",
                    "stat": "min",
                    "op": "ge",
                    "threshold": 5.0,
                    "observed": 4.0,
                },
                {
                    "metric_tag": "request_latency",
                    "stat": "max",
                    "op": "le",
                    "threshold": 15.0,
                    "observed": 20.0,
                },
            ])
        );
    }

    #[test]
    fn sla_breach_resolves_an_authored_alias_to_the_catalog_column() {
        // The aggregate's metric map is keyed by catalog tags. An authored
        // `--search-sla ttft:...` must still find `time_to_first_token`, or
        // every point is reported infeasible with `observed: null` while the
        // measured value satisfies the threshold.
        let aggregate = json!({"per_combination_metrics": [
            {"parameters": {"concurrency": 1}, "metrics": {"time_to_first_token": {"avg": 150.0}}},
            {"parameters": {"concurrency": 2}, "metrics": {"time_to_first_token": {"avg": 250.0}}},
        ]});
        let filters = vec![SlaFilter {
            metric_tag: "ttft".to_owned(),
            stat: "avg".to_owned(),
            op: "lt".to_owned(),
            threshold: 200.0,
        }];
        let artifact = recipe_sla_breach(&aggregate, &filters).expect("build SLA breach fixture");
        assert_eq!(artifact["max_passing_concurrency"], 1);
        assert_eq!(artifact["first_failing_concurrency"], 2);
        // The authored spelling is echoed back untouched; only the lookup is
        // canonicalized.
        assert_eq!(artifact["filters"][0]["metric_tag"], "ttft");
        assert_eq!(artifact["all_points"][0]["feasible"], true);
        assert_eq!(
            artifact["first_failing_breach"],
            json!({
                "metric_tag": "ttft", "stat": "avg", "op": "lt",
                "threshold": 200.0, "observed": 250.0,
            })
        );
    }

    #[test]
    fn sla_breach_resolves_the_throughput_spelling_to_request_throughput() {
        let aggregate = json!({"per_combination_metrics": [
            {"parameters": {"concurrency": 1}, "metrics": {"request_throughput": {"avg": 5.0}}},
            {"parameters": {"concurrency": 2}, "metrics": {"request_throughput": {"avg": 0.5}}},
        ]});
        let filters = vec![SlaFilter {
            metric_tag: "throughput".to_owned(),
            stat: "avg".to_owned(),
            op: "ge".to_owned(),
            threshold: 1.0,
        }];
        let artifact = recipe_sla_breach(&aggregate, &filters).expect("build SLA breach fixture");
        assert_eq!(artifact["max_passing_concurrency"], 1);
        assert_eq!(artifact["first_failing_concurrency"], 2);
        assert_eq!(artifact["all_points"][1]["breaches"][0]["observed"], 0.5);
    }

    #[test]
    fn sla_breach_leaves_an_unresolvable_tag_infeasible() {
        // A spelling the adaptive vocabulary does not accept must stay
        // infeasible with `observed: null` rather than silently passing.
        let aggregate = json!({"per_combination_metrics": [
            {"parameters": {"concurrency": 1}, "metrics": {"time_to_first_token": {"avg": 150.0}}},
        ]});
        let filters = vec![SlaFilter {
            metric_tag: "tokens".to_owned(),
            stat: "avg".to_owned(),
            op: "lt".to_owned(),
            threshold: 200.0,
        }];
        let artifact = recipe_sla_breach(&aggregate, &filters).expect("build SLA breach fixture");
        assert_eq!(artifact["max_passing_concurrency"], Value::Null);
        assert_eq!(artifact["all_points"][0]["feasible"], false);
        assert_eq!(
            artifact["all_points"][0]["breaches"][0]["observed"],
            Value::Null
        );
    }

    #[test]
    fn pareto_recipe_matches_python_xy_cell_schema() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let sweep = artifacts.path().join("sweep_aggregate");
        std::fs::create_dir(&sweep).unwrap();
        std::fs::write(
            sweep.join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&json!({"per_combination_metrics": [
                {"parameters": {"isl": 128, "osl": 64, "concurrency": 1}, "metrics": {
                    "time_to_first_token_p95": {"mean": 10.0},
                    "output_token_throughput_avg": {"mean": 50.0}
                }},
                {"parameters": {"isl": 128, "osl": 64, "concurrency": 2}, "metrics": {
                    "time_to_first_token_p95": {"mean": 12.0},
                    "output_token_throughput_avg": {"mean": 40.0}
                }}
            ]}))
            .unwrap(),
        )
        .unwrap();
        let pinned = PinnedArtifactRoot::open(artifacts.path()).unwrap();
        publish_recipe_post_process(
            &pinned,
            Path::new("sweep_aggregate"),
            &RecipePostProcess {
                kind: RecipePostProcessKind::Pareto,
                filters: Vec::new(),
                tiers: Vec::new(),
            },
        )
        .unwrap();
        let artifact: Value =
            serde_json::from_slice(&std::fs::read(sweep.join("pareto_sweep.json")).unwrap())
                .unwrap();
        assert_eq!(artifact["cells"][0]["x"], 10.0);
        assert_eq!(artifact["cells"][0]["y"], 50.0);
        assert_eq!(artifact["cells"][0]["pareto_optimal"], true);
        assert_eq!(artifact["cells"][1]["pareto_optimal"], false);
        assert!(
            artifact["cells"][0]
                .get("time_to_first_token_p95")
                .is_none()
        );
    }
}
