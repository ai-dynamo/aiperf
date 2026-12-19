// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metric-accumulation vocabulary: the accumulator seam, result and summary
//! shapes, diagnostics, merge errors, and the accumulation configuration.

mod config;

pub use config::{MetricsConfig, SloThreshold};

use crate::model::metrics::capabilities::Capabilities;
use crate::model::metrics::catalog::{MetricConsoleGroup, MetricFlags, MetricSpec, spec_for};
use crate::model::metrics::definition::metric_definition;
use crate::model::metrics::ingest::ModelEndpoint;
use crate::model::metrics::kernel::{DistributionStats, RatioStats, SweepStats};
use crate::model::metrics::sidecar::SidecarMetric;
use crate::model::metrics::steady_state::SteadyStateConfig;
use crate::model::metrics::storage::{MetricsStorageMode, OrdinalMergeError};
use crate::model::metrics::value::MetricValue;
use crate::model::metrics::window::ExportContext;
use crate::model::report::metric_tag::MetricTagId;
use crate::model::report::report_view::ReferenceMetricFilters;
use crate::model::report::units::Unit;
use crate::model::report::units::UnitConversionError;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Extension seam for request-index-addressed record accumulation and windowed export.
pub trait Accumulator<Record> {
    /// Typed summary returned by this accumulator.
    type Summary;
    /// Error returned when independently accumulated worker state cannot merge.
    type MergeError;

    /// Ingests one record.
    fn process_record(&mut self, record: &Record);

    /// Selects records whose start timestamps fall in `[start_ns, end_ns)`.
    fn query_time_range(&self, start_ns: i64, end_ns: i64) -> Vec<bool>;

    /// Exports a context-scoped summary.
    fn export_results(&self, context: &ExportContext) -> Self::Summary;

    /// Merges another worker's append-only state at a synchronization boundary.
    fn merge(&mut self, other: &Self) -> Result<(), Self::MergeError>;
}

/// Incompatibility detected while merging per-worker metric accumulators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MetricsMergeError {
    /// Workers were constructed with different metric configuration.
    #[error("metrics configurations do not match")]
    ConfigMismatch,
    /// One worker group carried two different network RTTs. Different groups
    /// with different RTTs is the normal multi-host case; one group (one host
    /// path) with two RTTs means a duplicated or corrupted partition.
    #[error("worker group {worker_group_id} carried two different network RTTs")]
    DuplicateWorkerGroupNetworkRtt {
        /// The worker group whose RTT disagreed with itself.
        worker_group_id: u32,
    },
    /// Workers injected conflicting values for the same run-level metric.
    #[error("conflicting injected scalar for {0}")]
    InjectedScalarConflict(MetricTagId),
    /// An ordering-only error summary replacement changed its key/count population.
    #[error("error summary replacement changed the error population")]
    ErrorSummaryPopulationMismatch,
    /// Exact processor stores conflict at their absolute ordinal boundary.
    #[error(transparent)]
    Ordinal(#[from] OrdinalMergeError),
}

impl SloThreshold {
    /// Builds a threshold already expressed in native units.
    pub fn native(tag: MetricTagId, native_value: f64) -> Self {
        Self {
            tag,
            native_value,
            larger_is_better: tag_is_larger_is_better(tag),
            definition: metric_definition(tag),
        }
    }

    /// Converts a display-unit threshold into native units using the catalog.
    pub fn from_display(tag: MetricTagId, display_value: f64) -> Result<Self, UnitConversionError> {
        let spec = spec_for(tag);
        let display_unit = spec.display_unit().unwrap_or(spec.unit());
        Ok(Self {
            tag,
            native_value: display_unit.convert_value(display_value, spec.unit())?,
            larger_is_better: spec.flags.contains(MetricFlags::LARGER_IS_BETTER),
            definition: metric_definition(tag),
        })
    }

    /// Whether a per-record native `value` satisfies this threshold.
    #[inline]
    pub fn passes(&self, value: f64) -> bool {
        self.definition.passes_threshold(value, self.native_value)
    }
}

/// Whether a metric's catalog spec marks it larger-is-better.
fn tag_is_larger_is_better(tag: MetricTagId) -> bool {
    spec_for(tag).flags.contains(MetricFlags::LARGER_IS_BETTER)
}

/// Refuses a second, different RTT for a worker group that already has one.
///
/// # Errors
///
/// [`MetricsMergeError::DuplicateWorkerGroupNetworkRtt`] when `existing`
/// already maps `worker_group_id` to a different RTT.
pub fn check_worker_group_rtt(
    existing: &BTreeMap<u32, f64>,
    worker_group_id: u32,
    rtt_ns: f64,
) -> Result<(), MetricsMergeError> {
    match existing.get(&worker_group_id) {
        Some(current) if *current != rtt_ns => {
            Err(MetricsMergeError::DuplicateWorkerGroupNetworkRtt { worker_group_id })
        }
        _ => Ok(()),
    }
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            visibility: Default::default(),
            slice_duration_ns: None,
            slos: Vec::new(),
            usage_diff_threshold_pct: 10.0,
            osl_mismatch_threshold_pct: 5.0,
            osl_mismatch_max_tokens: 50.0,
            disable_on_accuracy: false,
            use_server_token_count: false,
            prefer_server_output_token_count: false,
            storage_mode: MetricsStorageMode::Exact,
            steady_state: SteadyStateConfig::default(),
            // Unconfigured means unconstrained: every run-level capability is
            // granted, so a caller that does not describe its run gets the
            // pre-gate behavior rather than silently losing metrics. Record-level
            // bits are stripped by `Capabilities::of_record`, so they still come
            // from the record itself. The runtime sets this from the resolved
            // config; `aiperf profile` never takes the default.
            run_capabilities: Capabilities::all(),
            // Unconfigured means the full result map, matching the pre-gate
            // behavior: a caller that does not describe its run keeps live
            // sweep metrics rather than silently losing them.
            live_sweeps: true,
        }
    }
}

/// Type-appropriate statistics carried by a metric result.
///
/// Every variant maps to a distinct JSON `"type"` tag so consumers never
/// re-detect shape from field presence.  A sweep curve carries its own
/// percentiles and aggregate facts without claiming to be a per-record
/// distribution.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", content = "stats", rename_all = "snake_case")]
pub enum MetricResultData {
    /// One run-level scalar.
    Scalar {
        /// Boundary-safe scalar value.
        value: MetricValue,
    },
    /// A per-record or time-weighted distribution.
    Distribution(DistributionStats),
    /// A concurrency/time sweep curve with aggregate percentiles.
    SweepCurve(SweepStats),
    /// A block-accumulator ratio with integer counts and the percentage.
    Ratio(RatioStats),
}

/// One fully summarized metric with catalog metadata.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetricResult {
    /// Stable report tag, including dynamic `adj_*` tags.
    pub tag: String,
    /// Parent catalog tag when one exists.
    #[serde(skip)]
    pub source_tag: Option<MetricTagId>,
    /// Human-readable metric header.
    pub header: String,
    /// Unit after display conversion.
    pub unit: String,
    /// Console section; presentation consumers may use it without re-reading the catalog.
    #[serde(skip)]
    pub console_group: MetricConsoleGroup,
    /// Scalar or distribution statistics.
    #[serde(flatten)]
    pub data: MetricResultData,
    /// This result is an error-adjusted clone of its `source_tag` parent,
    /// exposed under the `adj_*` tag prefix.
    ///
    /// In-process only: not serialized, so a JSON consumer still has to read the
    /// tag prefix. In-process consumers read this instead.
    #[serde(skip)]
    pub is_adjusted: bool,
}

/// Authoritative per-record values in catalog order and display units.
///
/// Static tags avoid allocating result metadata on the issuing thread. Explicit
/// absent values remain present here; artifact consumers retain finite values
/// only. An empty snapshot is distinct from requesting isolated ingestion.
pub type RecordMetricValues = Vec<(MetricTagId, MetricValue)>;

impl MetricResult {
    /// Builds a scalar result using catalog metadata.
    pub fn scalar(tag: MetricTagId, value: MetricValue) -> Self {
        let spec = spec_for(tag);
        Self::scalar_from_spec(spec, value)
    }

    /// Builds a finite scalar result using catalog metadata.
    pub fn finite(tag: MetricTagId, value: f64) -> Self {
        Self::scalar(tag, MetricValue::from_f64(value, false))
    }

    /// Returns the scalar value or the average of a distribution.
    pub fn representative_value(&self) -> MetricValue {
        match &self.data {
            MetricResultData::Scalar { value } => *value,
            MetricResultData::Distribution(stats) => stats.avg,
            MetricResultData::SweepCurve(stats) => stats.avg,
            MetricResultData::Ratio(stats) => stats.avg,
        }
    }

    /// Returns the finite representative value.
    pub fn finite_value(&self) -> Option<f64> {
        self.representative_value().as_f64()
    }

    /// Returns distribution statistics when this is a distribution metric.
    pub fn distribution(&self) -> Option<&DistributionStats> {
        match &self.data {
            MetricResultData::Distribution(stats) => Some(stats),
            MetricResultData::Scalar { .. }
            | MetricResultData::SweepCurve { .. }
            | MetricResultData::Ratio(_) => None,
        }
    }

    /// Builds the canonical block-accumulator ratio result: `count`
    /// is the total blocks, `sum` the hit blocks, and `avg`/`current` the hit
    /// percentage. Returns `None` when the total is not positive — the
    /// oracle's skip path emits no `MetricResult` there. The per-record clamp
    /// upstream keeps `0 <= hit_blocks <= total_blocks`.
    pub fn ratio(tag: MetricTagId, hit_blocks: i64, total_blocks: i64) -> Option<Self> {
        if total_blocks <= 0 {
            return None;
        }
        debug_assert!(
            (0..=total_blocks).contains(&hit_blocks),
            "hit blocks {hit_blocks} must stay within [0, {total_blocks}]"
        );
        let rate = 100.0 * hit_blocks as f64 / total_blocks as f64;
        let spec = spec_for(tag);
        let display_unit = spec.display_unit().unwrap_or(spec.unit());
        Some(Self {
            tag: spec.tag.as_str().to_string(),
            source_tag: Some(spec.tag),
            header: spec.header().to_string(),
            unit: display_unit.as_str().to_string(),
            console_group: spec.console_group,
            is_adjusted: false,
            data: MetricResultData::Ratio(RatioStats {
                count: total_blocks as u64,
                sum: hit_blocks as u64,
                avg: MetricValue::from_f64(rate, false),
                current: MetricValue::from_f64(rate, false),
            }),
        })
    }

    /// Builds a scalar result from `spec`, converting `value` to its display unit.
    pub fn scalar_from_spec(spec: &MetricSpec, value: MetricValue) -> Self {
        let display_unit = spec.display_unit().unwrap_or(spec.unit());
        Self {
            tag: spec.tag.as_str().to_string(),
            source_tag: Some(spec.tag),
            header: spec.header().to_string(),
            unit: display_unit.as_str().to_string(),
            console_group: spec.console_group,
            is_adjusted: false,
            data: MetricResultData::Scalar {
                value: convert_metric_value(value, spec.unit(), display_unit),
            },
        }
    }

    /// Builds a distribution result from `spec`, converting `stats` to its display unit.
    pub fn distribution_from_spec(spec: &MetricSpec, stats: DistributionStats) -> Self {
        let display_unit = spec.display_unit().unwrap_or(spec.unit());
        Self {
            tag: spec.tag.as_str().to_string(),
            source_tag: Some(spec.tag),
            header: spec.header().to_string(),
            unit: display_unit.as_str().to_string(),
            console_group: spec.console_group,
            is_adjusted: false,
            data: MetricResultData::Distribution(convert_distribution(
                stats,
                spec.unit(),
                display_unit,
            )),
        }
    }

    /// Builds the error-adjusted `adj_*` clone of `spec`'s distribution result.
    pub fn adjusted_from_parent(spec: &MetricSpec, stats: DistributionStats) -> Self {
        let display_unit = spec.display_unit().unwrap_or(spec.unit());
        Self {
            tag: format!("adj_{}", spec.tag.as_str()),
            source_tag: Some(spec.tag),
            header: format!("{} (error-adjusted)", spec.header()),
            unit: display_unit.as_str().to_string(),
            console_group: spec.console_group,
            is_adjusted: true,
            data: MetricResultData::Distribution(convert_distribution(
                stats,
                spec.unit(),
                display_unit,
            )),
        }
    }
}

/// One chronological timeslice and its metric results.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetricTimeslice {
    /// Inclusive timeslice start in nanoseconds.
    pub start_ns: i64,
    /// Exclusive timeslice end in nanoseconds.
    pub end_ns: i64,
    /// Absent for complete slices and false for a run-end-clipped slice.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complete: Option<bool>,
    /// Results keyed by stable metric name.
    pub metrics: BTreeMap<String, MetricResult>,
}

/// One model/endpoint-specific inference metric series.
///
/// Series retain the same result and timeslice types as the aggregate summary;
/// only the row mask differs. Dimensions are value-sorted before construction,
/// so worker merge order cannot perturb report ordering.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InferenceMetricSeriesSummary {
    /// The exact model/endpoint pair this series selects.
    pub dimensions: ModelEndpoint,
    /// Results keyed by stable metric name.
    pub results: BTreeMap<String, MetricResult>,
    /// Chronological non-empty timeslices for this dimension pair.
    pub timeslices: Vec<MetricTimeslice>,
    /// Absences this series observed beyond the aggregate's.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub diagnostics: Vec<DiagnosticEntry>,
}

impl InferenceMetricSeriesSummary {
    /// Returns the exact model/endpoint pair for this series.
    pub fn dimensions(&self) -> &ModelEndpoint {
        &self.dimensions
    }

    /// Returns one result by stable metric name.
    pub fn result_by_name(&self, tag: &str) -> Option<&MetricResult> {
        self.results.get(tag)
    }

    /// Returns all results as a stable ordered map.
    pub fn result_map(&self) -> &BTreeMap<String, MetricResult> {
        &self.results
    }

    /// Returns chronological non-empty timeslices for this dimension pair.
    pub fn timeslices(&self) -> &[MetricTimeslice] {
        &self.timeslices
    }

    /// Returns why derived metrics are absent from this series.
    ///
    /// Carries [`DiagnosticScope::InferenceSeries`] entries for the series'
    /// own result map and deduplicated [`DiagnosticScope::Timeslices`] entries
    /// for its slices.
    pub fn diagnostics(&self) -> &[DiagnosticEntry] {
        &self.diagnostics
    }
}

/// Which population a [`DiagnosticEntry`] was derived over.
///
/// A summary computes results three times over three different row masks, and
/// a metric can be derivable over one and not another. Without the scope a
/// reader cannot tell "this run has no such metric" from "the aggregate has it
/// but one model/endpoint series does not".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticScope {
    /// The whole selected window: every row the export context admits.
    #[default]
    Run,
    /// One model/endpoint series, over that dimension pair's rows only.
    InferenceSeries,
    /// One or more timeslices of the owning series. Deduplicated across the
    /// series rather than carried per slice.
    Timeslices,
}

impl DiagnosticScope {
    /// Whether this is the default whole-window scope.
    ///
    /// Serialization elides the field for [`Self::Run`], so a run-scoped entry
    /// keeps its existing two-field shape. Takes a reference because serde's
    /// `skip_serializing_if` calls it with one.
    #[inline]
    pub const fn is_run(&self) -> bool {
        matches!(self, Self::Run)
    }

    /// Stable serialized name, or `None` for the elided run scope.
    #[inline]
    pub const fn as_str(self) -> Option<&'static str> {
        match self {
            Self::Run => None,
            Self::InferenceSeries => Some("inference_series"),
            Self::Timeslices => Some("timeslices"),
        }
    }
}

/// A derived metric that could not be computed and the reason.
///
/// All three fields are catalog- or enum-derived static text or a `Copy` enum,
/// so an entry per absent metric per summarize costs no allocation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DiagnosticEntry {
    /// The stable catalog name of the metric.
    pub metric: &'static str,
    /// Why the value is absent.
    pub reason: &'static str,
    /// The population the derivation was attempted over.
    #[serde(skip_serializing_if = "DiagnosticScope::is_run", default)]
    pub scope: DiagnosticScope,
}

impl DiagnosticEntry {
    /// Returns this entry re-labelled with `scope`.
    #[inline]
    pub fn scoped(self, scope: DiagnosticScope) -> Self {
        Self { scope, ..self }
    }
}

/// Deduplicates entries by `(metric, reason, scope)`, preserving first-seen order.
///
/// Every field is `Copy` static text, so the set stays small and comparison is
/// pointer-cheap. First-seen order over a deterministic reduction keeps the
/// output stable across runs.
pub fn dedup_diagnostics(
    entries: impl IntoIterator<Item = DiagnosticEntry>,
) -> Vec<DiagnosticEntry> {
    let mut seen = BTreeSet::new();
    entries
        .into_iter()
        .filter(|entry| seen.insert((entry.metric, entry.reason, entry.scope.as_str())))
        .collect()
}

/// The `(metric, reason)` pairs an already-reported diagnostic list covers.
pub fn diagnostic_keys(entries: &[DiagnosticEntry]) -> BTreeSet<(&'static str, &'static str)> {
    entries
        .iter()
        .map(|entry| (entry.metric, entry.reason))
        .collect()
}

/// Keeps only the absences a broader scope has not already explained.
///
/// A narrower population re-derives the same closures, so nearly every absence
/// it observes is one the broader population also observed for the same reason.
/// Repeating those under a narrower scope would triple the diagnostics of a
/// single-model run without adding a fact. What survives the filter is the
/// signal: a metric the aggregate could derive and this series or slice could
/// not.
pub fn diagnostics_beyond(
    entries: impl IntoIterator<Item = DiagnosticEntry>,
    explained: &BTreeSet<(&'static str, &'static str)>,
    scope: DiagnosticScope,
) -> Vec<DiagnosticEntry> {
    dedup_diagnostics(
        entries
            .into_iter()
            .filter(|entry| !explained.contains(&(entry.metric, entry.reason)))
            .map(|entry| entry.scoped(scope)),
    )
}

/// Full summary produced by the metrics accumulator (`aiperf_results::metrics::MetricsAccumulator`).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct AccumulatorSummary {
    /// Aggregate results keyed by stable metric name.
    pub results: BTreeMap<String, MetricResult>,
    /// Chronological non-empty aggregate timeslices.
    pub timeslices: Vec<MetricTimeslice>,
    /// Inference series sorted by endpoint URL and then model.
    pub inference_series: Vec<InferenceMetricSeriesSummary>,
    /// Domain-neutral telemetry/server metrics in stable name order.
    pub sidecar_metrics: BTreeMap<String, SidecarMetric>,
    /// The exact selected speculative-decoding acceptance histogram.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pooled_spec_decode_acceptance_histogram: Option<BTreeMap<u64, u128>>,
    /// Aggregate-scope diagnostics (run and timeslice scopes).
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub diagnostics: Vec<DiagnosticEntry>,
    /// Skip-path context-overflow records in the summarized context.
    #[serde(skip_serializing_if = "is_zero", default)]
    pub skipped_context_overflow_count: u64,
    /// `(min start_ns, max end_ns)` over every ingested record in the context,
    /// errored included. Runtime-only: it dates a run with no successful record.
    #[serde(skip)]
    pub record_span_ns: Option<(i64, i64)>,
    /// The pinned reference's metric filters for the summarized run, which
    /// select the reference's metric emission order. Runtime-only.
    #[serde(skip)]
    pub reference_metric_filters: Option<ReferenceMetricFilters>,
    /// AgentX's all-admitted effective-latency population, separate from Native.
    #[serde(skip)]
    pub agentx_effective_latency: Option<MetricResult>,
}

/// Serde `skip_serializing_if` predicate for a zero count.
pub(crate) fn is_zero(value: &u64) -> bool {
    *value == 0
}

impl AccumulatorSummary {
    /// AgentX's effective-latency view computed before the Native success mask.
    pub fn agentx_effective_latency(&self) -> Option<&MetricResult> {
        self.agentx_effective_latency.as_ref()
    }

    /// Builds an empty summary.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces a scalar metric, retained for analyzer joins.
    pub fn insert(&mut self, tag: MetricTagId, value: MetricValue) {
        self.insert_result(MetricResult::scalar(tag, value));
    }

    /// Inserts a finite scalar metric.
    pub fn insert_finite(&mut self, tag: MetricTagId, value: f64) {
        self.insert(tag, MetricValue::from_f64(value, false));
    }

    /// Inserts or replaces a full metric result.
    pub fn insert_result(&mut self, result: MetricResult) {
        self.results.insert(result.tag.clone(), result);
    }

    /// Returns a result by catalog tag.
    pub fn result(&self, tag: MetricTagId) -> Option<&MetricResult> {
        self.results.get(tag.as_str())
    }

    /// Returns a result by stable string key, including dynamic adjusted metrics.
    pub fn result_by_name(&self, tag: &str) -> Option<&MetricResult> {
        self.results.get(tag)
    }

    /// Returns a representative boundary value by catalog tag.
    pub fn value(&self, tag: MetricTagId) -> Option<MetricValue> {
        self.result(tag).map(MetricResult::representative_value)
    }

    /// Returns a finite representative value by catalog tag.
    pub fn finite_value(&self, tag: MetricTagId) -> Option<f64> {
        self.result(tag).and_then(MetricResult::finite_value)
    }

    /// Iterates over results in stable tag order.
    pub fn results(&self) -> impl Iterator<Item = (&str, &MetricResult)> {
        self.results
            .iter()
            .map(|(tag, result)| (tag.as_str(), result))
    }

    /// Returns all results as a stable ordered map.
    pub fn result_map(&self) -> &BTreeMap<String, MetricResult> {
        &self.results
    }

    /// Returns chronological non-empty timeslices.
    pub fn timeslices(&self) -> &[MetricTimeslice] {
        &self.timeslices
    }

    /// Returns inference series sorted by endpoint URL and then model.
    pub fn inference_series(&self) -> &[InferenceMetricSeriesSummary] {
        &self.inference_series
    }

    /// Inserts or replaces one domain-neutral telemetry/server metric.
    pub fn insert_sidecar_metric(&mut self, name: impl Into<String>, metric: SidecarMetric) {
        self.sidecar_metrics.insert(name.into(), metric);
    }

    /// Extends the summary with externally accumulated metric series.
    pub fn extend_sidecar_metrics(
        &mut self,
        metrics: impl IntoIterator<Item = (String, SidecarMetric)>,
    ) {
        self.sidecar_metrics.extend(metrics);
    }

    /// Returns side-channel metrics in stable name order.
    pub fn sidecar_metrics(&self) -> &BTreeMap<String, SidecarMetric> {
        &self.sidecar_metrics
    }

    /// Returns the exact selected speculative-decoding acceptance histogram.
    pub fn pooled_spec_decode_acceptance_histogram(&self) -> Option<&BTreeMap<u64, u128>> {
        self.pooled_spec_decode_acceptance_histogram.as_ref()
    }

    /// Returns diagnostics for the aggregate: derived metrics that could not be
    /// computed over the selected window, and why.
    ///
    /// Carries [`DiagnosticScope::Run`] entries for the aggregate result map and
    /// deduplicated [`DiagnosticScope::Timeslices`] entries for the aggregate
    /// slices. Per-series absences live on the series that observed them; use
    /// [`all_diagnostics`](Self::all_diagnostics) for one flat view.
    pub fn diagnostics(&self) -> &[DiagnosticEntry] {
        &self.diagnostics
    }

    /// Returns every absence this summary observed, on all three result paths.
    ///
    /// Aggregate entries first, then each inference series in report order,
    /// deduplicated by `(metric, reason, scope)`. This is what a report renders:
    /// a consumer asking "why is this metric missing" gets one answer set
    /// covering the aggregate, the per-model/endpoint series, and the slices,
    /// with the scope naming which population could not support the derivation.
    pub fn all_diagnostics(&self) -> Vec<DiagnosticEntry> {
        dedup_diagnostics(
            self.diagnostics
                .iter()
                .chain(
                    self.inference_series
                        .iter()
                        .flat_map(|series| series.diagnostics.iter()),
                )
                .copied(),
        )
    }

    /// Skip-path context-overflow records in the summarized context (see
    /// [`crate::model::metrics::ingest::RecordIngest::context_overflow_skip`]).
    pub fn skipped_context_overflow_count(&self) -> u64 {
        self.skipped_context_overflow_count
    }

    /// `(min start_ns, max end_ns)` over every ingested record in the summarized
    /// phase context, errored and cancelled included; `None` for a wall-clock
    /// window or when nothing was ingested.
    pub fn record_span_ns(&self) -> Option<(i64, i64)> {
        self.record_span_ns
    }

    /// The pinned reference's metric filters for the summarized run, when the
    /// summary came from a configured accumulator.
    pub fn reference_metric_filters(&self) -> Option<ReferenceMetricFilters> {
        self.reference_metric_filters
    }
}

/// Grouping key for the profiling-phase error summary: `(code, type name, message)`,
/// matching the single-process `group_record_errors` grouping in the `records` crate.
pub type ErrorSummaryKey = (Option<u16>, String, String);

/// One grouped terminal error: its count plus the first-seen record's
/// retained causal metadata (already redacted at classification). The oracle
/// keys its tracker on the first `ErrorDetails` instance, so that record's
/// `cause`/`cause_chain` ride along with the group.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ErrorSummaryEntry {
    /// Number of records in this group.
    pub count: usize,
    /// First-seen record's wrapped root-cause display text, when retained.
    pub cause: Option<String>,
    /// First-seen record's exception-type names, error type to root cause.
    pub cause_chain: Option<Vec<String>>,
}

/// Converts one boundary value from `source` to `target` units; an unconvertible
/// finite value becomes [`MetricValue::Absent`].
pub fn convert_metric_value(value: MetricValue, source: Unit, target: Unit) -> MetricValue {
    match value {
        MetricValue::Finite(value) => source
            .convert_value(value, target)
            .map_or(MetricValue::Absent, |value| {
                MetricValue::from_f64(value, false)
            }),
        MetricValue::PosInf => MetricValue::PosInf,
        MetricValue::Absent => MetricValue::Absent,
    }
}

/// Converts distribution statistics from `source` to `target` units, applying
/// the affine offset per element to the sum and only the slope magnitude to the
/// standard deviation.
pub fn convert_distribution(
    mut stats: DistributionStats,
    source: Unit,
    target: Unit,
) -> DistributionStats {
    stats.avg = convert_metric_value(stats.avg, source, target);
    stats.min = convert_metric_value(stats.min, source, target);
    stats.max = convert_metric_value(stats.max, source, target);
    for value in stats.percentiles.values_mut() {
        *value = convert_metric_value(*value, source, target);
    }
    // Affine conversion: offset (intercept) plus slope. For pure-scale
    // conversions the offset is 0 and the sum correction below is a no-op.
    let offset = source.convert_value(0.0, target).unwrap_or(0.0);
    let slope = source.convert_value(1.0, target).unwrap_or(1.0) - offset;
    // sum: n * offset + slope * sum — the offset applies per element, not once
    // for the whole array as `convert_value` would apply it. The slope keeps
    // its sign here: a negative slope negates the sum, and no catalog unit has
    // one today, which is exactly why it must not silently share a variable
    // with the magnitude below.
    if let MetricValue::Finite(sum_f64) = stats.sum {
        let corrected = offset * stats.count as f64 + slope * sum_f64;
        stats.sum = MetricValue::from_f64(corrected, false);
    }
    // std: a spread scales by the slope's magnitude, and the offset cancels.
    if let Some(std) = stats.std {
        stats.std = MetricValue::from_f64(std * slope.abs(), false).as_f64();
    }
    stats
}
