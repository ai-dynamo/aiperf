// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Navigation of the capture projections an exporter is handed.
//!
//! The finalized report crosses the boundary as
//! [`crate::model::report::capture::FinalReportV1`], carrying the exact JSON the host
//! commits. Several exporters need the same decision over it: how a metric's
//! type-specific statistics flatten into one shape. That decision lives here
//! once, so a newly added stat field reaches every consumer instead of being
//! silently dropped by an out-of-date per-exporter match arm. The sibling
//! decision — which of a metric's series stands for the metric as a whole —
//! lives on [`crate::model::report::report_output::summary_series`], since it operates
//! on `MetricSeries` itself rather than a capture projection.
//!
//! The remaining helpers read the two non-report projections —
//! [`crate::model::report::capture::ExactRecordsV1`] and
//! [`crate::model::report::capture::GenAiClientHistogramsV1`] — which are already typed,
//! ordered, and merged by the host before an exporter sees them.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use crate::model::report::capture::ExactRecordV1;
use crate::model::report::capture::ExactRecordsV1;
use crate::model::report::capture::GenAiClientHistogramsV1;
use crate::model::report::capture::HistogramSeriesV1;
use crate::model::report::capture::MetricValueV1;
use crate::model::report::report_output::ReportStats;
use crate::model::report::report_output::ReportValue;
use serde_json::{Map, Value};

/// Empty percentile table for the typed [`CanonicalReportStats`] variants.
static EMPTY_REPORT_PERCENTILES: LazyLock<BTreeMap<String, ReportValue>> =
    LazyLock::new(BTreeMap::new);

/// A metric's type-specific statistics projected into one flat,
/// exporter-neutral shape (typed report version).
///
/// Values are the typed [`ReportValue`]s — finiteness is each sink's own policy.
/// The borrowed `percentiles` table is the variant's own `pN` map (empty for the
/// single-valued scalar/counter variants).
#[derive(Debug, Clone, Copy)]
pub struct CanonicalReportStats<'a> {
    /// Representative value: distribution/histogram average, or scalar value /
    /// counter total. The bare-tag value, and the lone value `single_value`
    /// emitters broadcast across their columns.
    pub avg: Option<ReportValue>,
    /// Minimum observation (distribution only).
    pub min: Option<ReportValue>,
    /// Maximum observation (distribution only).
    pub max: Option<ReportValue>,
    /// Population standard deviation (distribution only).
    pub std: Option<ReportValue>,
    /// Observation count: the distribution/histogram count, the scalar's
    /// report-carried count (absent for injected GPU-telemetry results), the
    /// counter's 1, or a ratio's real block total.
    pub count: Option<u64>,
    /// Sum of observations: the histogram/ratio sum, or the distribution's
    /// running sum. Absent for the single-valued scalar/counter variants.
    pub sum: Option<ReportValue>,
    /// Percentile table keyed by `pN`.
    pub percentiles: &'a BTreeMap<String, ReportValue>,
    /// True for the single-valued variants (scalar/counter): the representative
    /// stands in for the min/max/percentile columns.
    pub single_value: bool,
}

/// Project a typed [`ReportStats`] into the flat [`CanonicalReportStats`] shape
/// shared by the exporters. Every exporter lowers its stats through this one
/// function, so a newly added stat field is projected once.
pub fn flatten_report_stats(stats: &ReportStats) -> CanonicalReportStats<'_> {
    match stats {
        ReportStats::Distribution(dist) => CanonicalReportStats {
            avg: dist.avg,
            min: dist.min,
            max: dist.max,
            std: dist.std,
            count: dist.count.map(|count| count as u64),
            // Oracle parity: a distribution's `MetricResult` carries the
            // running sum and the MLflow `_STAT_FIELDS` loop publishes
            // `{tag}.sum`.
            sum: dist.sum,
            percentiles: &dist.percentiles,
            single_value: false,
        },
        ReportStats::Scalar(scalar) => CanonicalReportStats {
            avg: Some(scalar.value),
            min: None,
            max: None,
            std: None,
            // Oracle parity: the scalar's count provenance is carried from
            // the report (`Some(1)` for the accumulator's standard
            // scalar/counter constructor, `None` for the energy analyzer's
            // injected GPU-telemetry results), so the MLflow `_STAT_FIELDS`
            // loop publishes `{tag}.count` exactly when the oracle does
            count: scalar.count,
            sum: None,
            percentiles: &EMPTY_REPORT_PERCENTILES,
            single_value: true,
        },
        ReportStats::Counter(counter) => CanonicalReportStats {
            avg: Some(counter.total),
            min: None,
            max: None,
            std: None,
            // Oracle parity: an aggregate counter lowers through the scalar
            // branch as `MetricResult(avg=total, count=1)`, so the MLflow
            // projection publishes `{tag}.count = 1`.
            count: Some(1),
            sum: None,
            percentiles: &EMPTY_REPORT_PERCENTILES,
            single_value: true,
        },
        ReportStats::Histogram(hist) => CanonicalReportStats {
            avg: hist.avg,
            min: None,
            max: None,
            std: None,
            count: Some(hist.count),
            sum: Some(hist.sum),
            percentiles: &hist.percentiles,
            single_value: false,
        },
        // A block-accumulator ratio presents its percentage as the single
        // representative value and keeps its integer block counts (the oracle
        // logs `.count`/`.sum`).
        ReportStats::Ratio(ratio) => CanonicalReportStats {
            avg: Some(ratio.avg),
            min: None,
            max: None,
            std: None,
            count: Some(ratio.count),
            sum: Some(ReportValue::Finite(ratio.sum as f64)),
            percentiles: &EMPTY_REPORT_PERCENTILES,
            single_value: true,
        },
    }
}

/// The finalized report's `metrics` table, when the projection carries one.
///
/// Returns `None` rather than an error for a report shape without metrics: a
/// report is committed even when a run produced no measurable record, and an
/// exporter reacting to that is its own policy.
pub fn report_metrics(report: &Value) -> Option<&Map<String, Value>> {
    report.get("metrics")?.as_object()
}

/// One named metric entry from the finalized report's `metrics` table.
pub fn report_metric<'a>(report: &'a Value, name: &str) -> Option<&'a Value> {
    report_metrics(report)?.get(name)
}

/// Every record that reached terminal without a classified failure, in the
/// projection's canonical order.
pub fn successful_records(records: &ExactRecordsV1) -> impl Iterator<Item = &ExactRecordV1> {
    records.records.iter().filter(|record| record.is_success())
}

/// One record's projected value for `metric`, in the report's display unit.
pub fn record_metric<'a>(record: &'a ExactRecordV1, metric: &str) -> Option<&'a MetricValueV1> {
    record.metrics.get(metric)
}

/// Every folded series emitted for one semantic-convention metric name, in the
/// projection's canonical order.
pub fn histogram_series<'a>(
    histograms: &'a GenAiClientHistogramsV1,
    metric: &'a str,
) -> impl Iterator<Item = &'a HistogramSeriesV1> {
    histograms
        .series
        .iter()
        .filter(move |series| series.metric == metric)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_navigation_returns_none_for_a_report_without_metrics() {
        let report = serde_json::json!({ "metrics": { "ttft": { "unit": "ms" } } });
        assert!(report_metric(&report, "ttft").is_some());
        assert!(report_metric(&report, "absent").is_none());
        assert!(report_metrics(&serde_json::json!({})).is_none());
    }
}
