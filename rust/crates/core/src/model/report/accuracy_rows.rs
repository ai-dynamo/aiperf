// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The oracle's `accuracy.*` metric rows, for consumers that read the finalized
//! report rather than the summary artifact.
//!
//! The oracle keeps its accuracy summary on a dedicated channel and then
//! materializes it into `ProfileResults.records` at the end of the run
//! (`system_controller._inject_accuracy_results_into_records`), so every
//! exporter that walks `records` renders these rows as ordinary metrics:
//! the perf CSV/JSON, the MLflow payload, and the sweep-aggregate reader
//! (`local_executor` adopts every exported metric dict carrying a `unit` key,
//! and `aggregation/confidence.py` aggregates every `STAT_KEYS` stat).
//!
//! `AccuracySummary.to_metric_results` fixes the row order: overall, tasks
//! sorted, unparsed overall, unparsed tasks sorted. Each row carries
//! `unit="ratio"`, the evaluated population as `count`, and the numerator as
//! `sum`; `avg` is never set. Overall and unparsed-overall rows are emitted
//! whenever the overall population is non-empty or any per-task row exists;
//! per-task rows are emitted for every task in the summary, including an
//! all-zero one.
//!
//! These rows are produced here rather than read from the report's metric map,
//! so catalog flags cannot drop them: `accuracy.unparsed` does carry a retired,
//! producer-less `INTERNAL` catalog row, and the oracle emits it anyway.

use crate::model::report::report_output::ReportRatioStats;
use crate::model::report::report_output::ReportStats;
use crate::model::report::report_output::ReportValue;
use crate::model::report::report_view::ReportView;

/// The accuracy rows in the oracle's `to_metric_results` order.
///
/// Each row is a block-accumulator ratio: the evaluated population is `count`,
/// the numerator is `sum`, and the ratio itself stays absent so a consumer
/// publishes `{tag}.count` and `{tag}.sum` exactly as the oracle's
/// `_STAT_FIELDS` loop does. Nothing is returned for a report without an
/// accuracy analysis.
pub fn accuracy_metric_rows(report: &dyn ReportView) -> Vec<(String, ReportStats)> {
    let Some(analysis) = report.accuracy() else {
        return Vec::new();
    };
    let summary = &analysis.summary;
    let mut rows = Vec::with_capacity(2 + 2 * summary.per_task.len());
    if summary.overall.n > 0 || !summary.per_task.is_empty() {
        rows.push(row(
            "accuracy.overall".to_owned(),
            summary.overall.n,
            summary.overall.correct_count,
        ));
    }
    for (task, rollup) in &summary.per_task {
        rows.push(row(
            format!("accuracy.task.{}", task.as_str()),
            rollup.n,
            rollup.correct_count,
        ));
    }
    if summary.overall.n > 0 || !summary.per_task.is_empty() {
        rows.push(row(
            "accuracy.unparsed".to_owned(),
            summary.overall.n,
            summary.overall.unparsed_count,
        ));
    }
    for (task, rollup) in &summary.per_task {
        rows.push(row(
            format!("accuracy.unparsed.task.{}", task.as_str()),
            rollup.n,
            rollup.unparsed_count,
        ));
    }
    rows
}

/// One accuracy row: population as `count`, numerator as `sum`, no ratio value.
fn row(tag: String, count: usize, numerator: usize) -> (String, ReportStats) {
    (
        tag,
        ReportStats::Ratio(ReportRatioStats {
            count: count as u64,
            sum: numerator as u64,
            // The oracle's accuracy `MetricResult` has no `avg`; this slot is
            // required by the shape but carries no measurement, so it is
            // `Absent` rather than a fabricated non-finite value. Every
            // finite-only projection drops it, and a nonfinite-preserving one
            // renders a blank cell instead of a `nan` the oracle never wrote.
            avg: ReportValue::Absent,
            current: ReportValue::Absent,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::metrics::{AccumulatorSummary, NativeReport};
    use crate::model::report::accuracy_output::{
        AccuracyAnalysis, AccuracyRollup, AccuracySummary, TaskId,
    };
    use std::collections::BTreeMap;

    #[test]
    fn all_zero_task_universe_retains_overall_rows_without_a_rate() {
        let summary = AccuracySummary {
            overall: AccuracyRollup::default(),
            per_task: BTreeMap::from([
                (TaskId::new("math"), AccuracyRollup::default()),
                (TaskId::new("physics"), AccuracyRollup::default()),
            ]),
        };
        let report = NativeReport::new(
            &AccumulatorSummary::new(),
            Some(AccuracyAnalysis {
                summary,
                accuracy_at_load: None,
                correct_answers_per_kwh: None,
            }),
        );

        let rows = accuracy_metric_rows(&report);
        let tags: Vec<&str> = rows.iter().map(|(tag, _)| tag.as_str()).collect();
        assert_eq!(
            tags,
            [
                "accuracy.overall",
                "accuracy.task.math",
                "accuracy.task.physics",
                "accuracy.unparsed",
                "accuracy.unparsed.task.math",
                "accuracy.unparsed.task.physics",
            ]
        );
        for (tag, stats) in rows {
            let ReportStats::Ratio(ratio) = stats else {
                panic!("{tag} must remain a ratio row");
            };
            assert_eq!(ratio.count, 0, "{tag}.count");
            assert_eq!(ratio.sum, 0, "{tag}.sum");
            assert!(matches!(ratio.avg, ReportValue::Absent), "{tag}.avg");
            assert!(
                matches!(ratio.current, ReportValue::Absent),
                "{tag}.current"
            );
        }
    }
}
