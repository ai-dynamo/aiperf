// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The search recipes' declared Pareto axes, read by the sweep reports, the
//! sweep table and the live sweep view.

use serde_json::{Value, json};

/// The recipe-declared Pareto axes (oracle `ParetoAxesSpec`).
#[derive(Clone, Copy, Debug)]
pub struct ParetoAxesSpec {
    /// X-axis metric name (flat metric key or a variation parameter name).
    pub x_metric: &'static str,
    /// X-axis stat on that metric (e.g. `p99`, `avg`; the `value` sentinel
    /// reads the variation parameter directly).
    pub x_stat: &'static str,
    /// True iff lower x dominates.
    pub x_minimize: bool,
    /// Y-axis metric name.
    pub y_metric: &'static str,
    /// Y-axis stat.
    pub y_stat: &'static str,
    /// True iff higher y dominates.
    pub y_maximize: bool,
    /// Parameter keys whose values define a plot series; empty means a single
    /// growing curve. Only the plot path consumes it, but the oracle's
    /// `model_dump()` stamp carries it into the sweep aggregate metadata.
    pub series_keys: &'static [&'static str],
}

impl ParetoAxesSpec {
    /// The oracle's `ParetoAxesSpec.model_dump()` shape, stamped onto
    /// `metadata.pareto_axes` in the sweep aggregate JSON.
    pub fn to_json(self) -> Value {
        json!({
            "x_metric": self.x_metric,
            "x_stat": self.x_stat,
            "x_minimize": self.x_minimize,
            "y_metric": self.y_metric,
            "y_stat": self.y_stat,
            "y_maximize": self.y_maximize,
            "series_keys": self.series_keys,
        })
    }
}

/// Static port of `_resolve_pareto_axes`: the oracle reads the recipe class's
/// `pareto_axes` ClassVar through the plugin registry. Every registered
/// recipe's declaration (verified against `search_recipes/` at the pinned
/// oracle `ea6756d171`) is reproduced here; unknown or axis-less recipes
/// resolve to `None`.
pub fn resolve_pareto_axes(recipe_name: Option<&str>) -> Option<ParetoAxesSpec> {
    // `crate::catalog` owns name resolution, including the oracle's `-`/`_` and
    // case-insensitive matching; this match only declares each recipe's axes.
    let canonical = crate::sweep::catalog::find(recipe_name?)?.name;
    match canonical {
        "max-throughput-ttft-sla" => Some(ParetoAxesSpec {
            x_metric: "time_to_first_token",
            x_stat: "p99",
            x_minimize: true,
            y_metric: "output_token_throughput",
            y_stat: "avg",
            y_maximize: true,
            series_keys: &[],
        }),
        "max-throughput-itl-sla" => Some(ParetoAxesSpec {
            x_metric: "inter_token_latency",
            x_stat: "p99",
            x_minimize: true,
            y_metric: "output_token_throughput",
            y_stat: "avg",
            y_maximize: true,
            series_keys: &[],
        }),
        "concurrency-ramp" => Some(ParetoAxesSpec {
            x_metric: "request_latency",
            x_stat: "p95",
            x_minimize: true,
            y_metric: "output_token_throughput",
            y_stat: "avg",
            y_maximize: true,
            series_keys: &[],
        }),
        "max-concurrency-under-sla" => Some(ParetoAxesSpec {
            x_metric: "request_latency",
            x_stat: "p95",
            x_minimize: true,
            y_metric: "concurrency",
            y_stat: "value",
            y_maximize: true,
            series_keys: &[],
        }),
        "max-goodput-under-slo" => Some(ParetoAxesSpec {
            x_metric: "request_latency",
            x_stat: "p95",
            x_minimize: true,
            y_metric: "goodput",
            y_stat: "avg",
            y_maximize: true,
            series_keys: &[],
        }),
        "pareto-sweep" => Some(ParetoAxesSpec {
            x_metric: "time_to_first_token",
            x_stat: "p95",
            x_minimize: true,
            y_metric: "output_token_throughput",
            y_stat: "avg",
            y_maximize: true,
            series_keys: &["isl", "osl"],
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_axes_resolve_through_the_normalized_recipe_name() {
        // `resolve_pareto_axes` keys through `crate::catalog::find`, so a
        // Config-authored `recipeName` in any spelling the oracle accepts
        // (`_normalize_name`: lowercase, `-` folded to `_`) selects the same
        // axes as the canonical spelling.
        let canonical =
            resolve_pareto_axes(Some("pareto-sweep")).expect("canonical spelling resolves");
        for spelling in ["PARETO_SWEEP", "Pareto_Sweep", "pareto_sweep"] {
            let resolved = resolve_pareto_axes(Some(spelling))
                .unwrap_or_else(|| panic!("{spelling} must resolve"));
            assert_eq!(resolved.x_metric, canonical.x_metric, "{spelling}");
            assert_eq!(resolved.x_stat, canonical.x_stat, "{spelling}");
            assert_eq!(resolved.y_metric, canonical.y_metric, "{spelling}");
            assert_eq!(resolved.y_stat, canonical.y_stat, "{spelling}");
        }
        assert!(resolve_pareto_axes(Some("no-such-recipe")).is_none());
        assert!(resolve_pareto_axes(None).is_none());
    }
}
