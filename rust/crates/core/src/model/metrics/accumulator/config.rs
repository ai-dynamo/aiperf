// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary configuration values for metric accumulation.

use crate::model::report::export_config::MetricVisibility;

use crate::model::metrics::capabilities::Capabilities;
use crate::model::metrics::definition::Definition;
use crate::model::metrics::steady_state::SteadyStateConfig;
use crate::model::metrics::storage::MetricsStorageMode;
use crate::model::report::metric_tag::MetricTagId;

/// One configured goodput service-level threshold in native metric units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SloThreshold {
    /// Metric evaluated per request.
    pub tag: MetricTagId,
    /// Threshold converted to the metric's native unit.
    pub native_value: f64,
    /// Whether the metric passes when the value is `>=` the threshold (larger is
    /// better) versus `<=` it. Resolved from the static catalog at construction so
    /// the per-record good-request path never re-scans it.
    pub larger_is_better: bool,
    /// The metric's static definition, captured once at construction (config-time)
    /// so the per-record path can route through the shared
    /// [`Definition::passes_threshold`] direction logic without a registry lookup.
    pub definition: &'static Definition,
}

/// Runtime-independent configuration for the metrics engine.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricsConfig {
    /// Run-resolved visibility for per-record artifact projections only.
    pub visibility: MetricVisibility,
    /// Optional timeslice duration in nanoseconds.
    pub slice_duration_ns: Option<i64>,
    /// Per-request SLOs used by good-request count and goodput.
    pub slos: Vec<SloThreshold>,
    /// Usage client/server discrepancy threshold in percent.
    pub usage_diff_threshold_pct: f64,
    /// Requested-vs-actual OSL percentage threshold.
    pub osl_mismatch_threshold_pct: f64,
    /// Absolute OSL mismatch cap in tokens.
    pub osl_mismatch_max_tokens: f64,
    /// Accuracy-benchmark mode is active (`cfg.accuracy` present, the oracle's
    /// `accuracy_cfg.enabled`).
    ///
    /// The oracle's `BaseMetricsProcessor._setup_metrics` adds
    /// `MetricFlags.DISABLE_ON_ACCURACY` to the run's disallowed flags while
    /// accuracy mode is on, so the OSL-mismatch family is never computed. Here
    /// the same flag removes those metrics at the record write gate and from
    /// the summary applicability check, which is what keeps them out of every
    /// surface (per-record JSONL, summary JSON/CSV, console, timeslices)
    /// rather than only hiding them in one exporter.
    pub disable_on_accuracy: bool,
    /// Source visible token accounting from the endpoint's `usage` fields
    /// instead of client-side tokenization. When enabled, `TokenCounts.input`
    /// is `usage.prompt_tokens` and `output`/`reasoning` come from
    /// `usage.completion_tokens`/`usage.reasoning_tokens`; otherwise all three
    /// are the client-tokenized counts. `metrics.rs` applies that per-mode
    /// choice, so the accumulator only ever sees the resolved `TokenCounts`.
    pub use_server_token_count: bool,
    /// Prefer an endpoint-reported completion count for OSL while retaining
    /// client-side input accounting.
    /// `use_server_token_count` takes precedence and ignores this preference.
    pub prefer_server_output_token_count: bool,
    /// Per-record retention mode. [`MetricsStorageMode::Sketch`] streams each value
    /// into a bounded-memory t-digest instead of retaining it, trading exact
    /// percentiles for O(1) memory. Off by default.
    pub storage_mode: MetricsStorageMode,
    /// Closed-loop steady-state windowing for concurrency-target runs. Disabled
    /// by default; when enabled with a positive concurrency target the metrics
    /// plane also emits a steady-state summary over the auto-detected window.
    pub steady_state: SteadyStateConfig,
    /// Capabilities every record of this run inherits: streaming mode, whether
    /// the selected endpoint produces tokens at all, and the input/output
    /// modalities. Each metric's `applies:` is checked against these plus the
    /// record's own content at the single store write gate, so a metric the run
    /// cannot support is absent rather than computed from whatever the
    /// surrounding guard admitted.
    pub run_capabilities: Capabilities,
    /// Whether the live result-map projection (`export_metric_results`)
    /// computes sweep-line curves.
    ///
    /// Only the dashboard UI renders sweep metrics. The `--api-port` browser
    /// view dynamically renders the live rows it receives, so simple and
    /// headless API subscribers omit them. The progress log also drops them
    /// (its band keeps the eight lowest-display-order rows, and the sweep
    /// family sorts last). Every non-dashboard run therefore skips the sweep
    /// reduction — including the full inter-chunk-latency replay sort — on
    /// every live tick. Final report exports always compute sweeps regardless
    /// of this flag. The runtime derives it with
    /// `aiperf_engine::phase::execute::dataset_build::live_sweeps_for_runtime`.
    pub live_sweeps: bool,
}
