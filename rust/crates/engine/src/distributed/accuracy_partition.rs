// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic folding of finalized worker-group accuracy custody.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_core::model::metrics::accuracy::AccuracyPartition;
use aiperf_core::model::metrics::{
    AccumulatorSummary, AccumulatorType, AccuracyAccumulator, AccuracyResultsAnalyzer,
    AnalyzerRunner, AnalyzerType, EnergyEfficiencySummary, ExportContext, NativeReport, Phase,
    SummaryContext,
};
use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
use aiperf_core::model::report::metric_tag::MetricTagId;
use anyhow::{Context, Result, ensure};

/// Attach already-graded worker results; the controller never invokes a grader.
pub(crate) fn fold_accuracy(
    report: &mut NativeReport,
    summary: &AccumulatorSummary,
    mut partitions: Vec<(u32, Option<AccuracyPartition>)>,
    is_accuracy: bool,
) -> Result<()> {
    if !is_accuracy {
        ensure!(
            partitions.iter().all(|(_, value)| value.is_none()),
            "unexpected distributed accuracy custody"
        );
        return Ok(());
    }
    partitions.sort_by_key(|(group, _)| *group);
    let mut evaluator: Option<aiperf_core::model::report::report_output::EvaluatorReportInfo> =
        None;
    let mut tasks: Option<BTreeSet<aiperf_core::model::report::accuracy_output::TaskId>> = None;
    let mut records = Vec::new();
    let mut export_records = None;
    let mut native_export = None;
    let mut ids = BTreeSet::new();
    for (group, partition) in partitions {
        let mut partition =
            partition.with_context(|| format!("worker group {group} omitted accuracy custody"))?;
        if let Some(expected) = evaluator.as_mut() {
            let mut identity = partition.evaluator.clone();
            // Executable locations differ across hosts; frozen source/version/dataset identity must not.
            identity.python_executable = expected.python_executable.clone();
            let expected_pool = expected
                .grader_engine
                .as_mut()
                .and_then(|engine| engine.python_pool.as_mut());
            let incoming_pool = identity
                .grader_engine
                .as_mut()
                .and_then(|engine| engine.python_pool.as_mut());
            let totals = if let (Some(expected), Some(incoming)) = (expected_pool, incoming_pool) {
                // These are per-run facts, not engine identity. Pool size sums
                // spawned slots across worker groups, not peak active graders.
                let totals = (
                    expected
                        .pool_size
                        .checked_add(incoming.pool_size)
                        .context("distributed accuracy pool size overflow")?,
                    expected
                        .raised
                        .checked_add(incoming.raised)
                        .context("distributed accuracy raised count overflow")?,
                    expected
                        .timeout_exposed
                        .checked_add(incoming.timeout_exposed)
                        .context("distributed accuracy timeout-exposed count overflow")?,
                );
                incoming.pool_size = expected.pool_size;
                incoming.raised = expected.raised;
                incoming.timeout_exposed = expected.timeout_exposed;
                Some(totals)
            } else {
                None
            };
            ensure!(
                &identity == expected,
                "worker group {group} accuracy evaluator identity disagrees"
            );
            if let Some((pool_size, raised, timeout_exposed)) = totals {
                // Both pools were present above and their identities matched.
                if let Some(pool) = expected
                    .grader_engine
                    .as_mut()
                    .and_then(|engine| engine.python_pool.as_mut())
                {
                    pool.pool_size = pool_size;
                    pool.raised = raised;
                    pool.timeout_exposed = timeout_exposed;
                }
            }
        } else {
            evaluator = Some(partition.evaluator.clone());
        }
        if let Some(expected) = tasks.as_ref() {
            ensure!(
                &partition.tasks == expected,
                "worker group {group} accuracy task universe disagrees"
            );
        } else {
            tasks = Some(partition.tasks.clone());
        }
        let has_export = partition.export_records.is_some();
        ensure!(
            native_export.is_none_or(|expected| expected == has_export),
            "distributed accuracy export custody disagrees"
        );
        native_export = Some(has_export);
        let shift = match (
            partition.run_origin_utc_ns,
            report.summary.run_origin_utc_ns,
        ) {
            (Some(source), Some(target)) => source
                .checked_sub(target)
                .context("accuracy timeline shift overflow")?,
            (None, None) => 0,
            _ => anyhow::bail!("distributed accuracy timeline authority missing"),
        };
        for record in &mut partition.records {
            ensure!(
                record.phase == Phase::Profiling,
                "distributed accuracy record is not profiling"
            );
            ensure!(
                ids.insert(record.correlation_id.as_str().to_owned()),
                "duplicate distributed accuracy request id"
            );
            record.start_ns = record
                .start_ns
                .checked_add(shift)
                .context("accuracy start timestamp overflow")?;
            record.end_ns = record
                .end_ns
                .checked_add(shift)
                .context("accuracy end timestamp overflow")?;
        }
        if let Some(rows) = partition.export_records {
            ensure!(
                rows.len() == partition.records.len(),
                "accuracy artifact custody count disagrees"
            );
            let expected: BTreeSet<_> = partition
                .records
                .iter()
                .map(|record| record.correlation_id.as_str())
                .collect();
            let actual: BTreeSet<_> = rows
                .iter()
                .filter_map(|row| row.x_request_id.as_deref())
                .collect();
            ensure!(
                expected == actual && actual.len() == rows.len(),
                "accuracy artifact request identities disagree"
            );
            export_records.get_or_insert_with(Vec::new).extend(rows);
        }
        records.extend(partition.records);
    }
    ensure!(
        evaluator.is_some(),
        "distributed accuracy has no finalized worker groups"
    );
    let mut ordinals = BTreeMap::new();
    if let Some(rows) = export_records.as_mut() {
        rows.sort_by_key(|row| row.session_num);
        let mut seen = BTreeSet::new();
        for row in rows {
            ensure!(
                seen.insert(row.session_num),
                "duplicate accuracy export dispatch ordinal"
            );
            if let Some(id) = &row.x_request_id {
                ordinals.insert(id.clone(), row.session_num);
            }
        }
    }
    records.sort_by(|a, b| {
        ordinals
            .get(a.correlation_id.as_str())
            .cmp(&ordinals.get(b.correlation_id.as_str()))
            .then_with(|| a.correlation_id.as_str().cmp(b.correlation_id.as_str()))
    });
    let mut accumulator = AccuracyAccumulator::new();
    accumulator.note_task_universe(tasks.unwrap_or_default());
    for record in &records {
        accumulator.process_record(record.clone())?;
    }
    let mut context = SummaryContext::new();
    context.insert_accumulator(
        AccumulatorType::Accuracy,
        accumulator.export_results(ExportContext::phase(Phase::Profiling)),
    );
    context.insert_accumulator(AccumulatorType::MetricResults, summary.clone());
    if let Some(total_energy_j) = summary.finite_value(MetricTagId::TotalGpuEnergy) {
        context.insert_accumulator(
            AccumulatorType::GpuTelemetry,
            EnergyEfficiencySummary { total_energy_j },
        );
    }
    let mut analyzers = AnalyzerRunner::new();
    analyzers.push(AccuracyResultsAnalyzer);
    analyzers.run(&mut context)?;
    report.accuracy = Some(
        context
            .get_analyzer::<AccuracyAnalysis>(AnalyzerType::AccuracyResults)
            .cloned()
            .context("distributed accuracy analyzer omitted results")?,
    );
    report.accuracy_records = records;
    report.accuracy_export_records = export_records;
    report.evaluator = evaluator;
    report.run.info.mode = Some("accuracy".to_owned());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::accuracy::{AccuracyRecord, GradingResult};
    use aiperf_core::model::report::accuracy_output::CorrelationId;
    use aiperf_core::model::report::accuracy_output::TaskId;

    fn partition(id: &str, correct: bool) -> AccuracyPartition {
        AccuracyPartition {
            records: vec![AccuracyRecord {
                correlation_id: CorrelationId::new(id),
                task: TaskId::new("math"),
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 10,
                result: GradingResult {
                    correct, unparsed: false, confidence: Some(1.0),
                    extracted: None, ground_truth: None, reasoning: None,
                },
            }],
            export_records: None,
            tasks: [TaskId::new("math"), TaskId::new("unreached")].into(),
            evaluator: serde_json::from_value(serde_json::json!({
                "protocol": 1, "worker_version": "fixture", "python_version": "none",
                "python_executable": "none", "packages": {}, "worker_source_sha256": "fixture",
                "benchmark": "fixture", "grader": "fixture",
                "dataset": {"provider": "fixture", "revision": "pinned", "evaluation_splits": ["test"]}
            })).unwrap(),
            run_origin_utc_ns: None,
        }
    }

    #[test]
    fn accuracy_partition_wire_roundtrip_and_order_independent_fold() {
        let first = partition("one", true);
        let bytes = serde_json::to_vec(&first).unwrap();
        let first: AccuracyPartition = serde_json::from_slice(&bytes).unwrap();
        let second = partition("two", false);
        let summary = AccumulatorSummary::new();
        let mut a = NativeReport::new(&summary, None);
        let mut b = NativeReport::new(&summary, None);
        fold_accuracy(
            &mut a,
            &summary,
            vec![(1, Some(second.clone())), (0, Some(first.clone()))],
            true,
        )
        .unwrap();
        fold_accuracy(
            &mut b,
            &summary,
            vec![(0, Some(first)), (1, Some(second))],
            true,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(&b).unwrap()
        );
        let analysis = a.accuracy.unwrap();
        assert_eq!(analysis.summary.overall.n, 2);
        assert_eq!(analysis.summary.overall.correct_count, 1);
        assert_eq!(analysis.summary.per_task[&TaskId::new("unreached")].n, 0);
    }

    fn python_partition(
        id: &str,
        pool_size: usize,
        raised: u64,
        timeout_exposed: u64,
    ) -> AccuracyPartition {
        let mut partition = partition(id, true);
        partition.evaluator.grader_engine = Some(
            serde_json::from_value(serde_json::json!({
                "engine": "python",
                "python_pool": {
                    "build_identity": "aiperf-grader-shim/1", "oracle_revision": "pinned",
                    "grader_source_sha256": "source", "python_implementation": "cpython",
                    "python_version": "3.12", "python_unicode_version": "15.0",
                    "packages": {"fixture": "1.0"}, "optional_dependency_mode": "full",
                    "graders": ["fixture"], "hash_seed": "0", "lock_sha256": "lock",
                    "reference_environment": true, "pool_size": pool_size,
                    "raised": raised, "timeout_exposed": timeout_exposed
                }
            }))
            .unwrap(),
        );
        // Exercise the actual partition wire boundary as well as the fold.
        serde_json::from_slice(&serde_json::to_vec(&partition).unwrap()).unwrap()
    }

    #[test]
    fn accuracy_partition_sums_python_pool_facts_including_equal_counters() {
        let summary = AccumulatorSummary::new();
        let mut report = NativeReport::new(&summary, None);
        fold_accuracy(
            &mut report,
            &summary,
            vec![
                (2, Some(python_partition("three", 2, 3, 1))),
                (0, Some(python_partition("one", 2, 3, 1))),
                (1, Some(python_partition("two", 4, 7, 5))),
            ],
            true,
        )
        .unwrap();
        let pool = report
            .evaluator
            .unwrap()
            .grader_engine
            .unwrap()
            .python_pool
            .unwrap();
        assert_eq!(
            (pool.pool_size, pool.raised, pool.timeout_exposed),
            (8, 13, 7)
        );
        assert_eq!(pool.oracle_revision, "pinned");
        assert_eq!(report.accuracy.unwrap().summary.overall.n, 3);
    }

    #[test]
    fn accuracy_partition_refuses_python_pool_identity_drift() {
        let summary = AccumulatorSummary::new();
        let first = python_partition("one", 2, 3, 1);
        for (field, value) in [
            ("build_identity", serde_json::json!("different")),
            ("oracle_revision", serde_json::json!("different")),
            ("grader_source_sha256", serde_json::json!("different")),
            ("python_implementation", serde_json::json!("different")),
            ("python_version", serde_json::json!("different")),
            ("python_unicode_version", serde_json::json!("different")),
            ("packages", serde_json::json!({"fixture": "2.0"})),
            ("optional_dependency_mode", serde_json::json!("different")),
            ("graders", serde_json::json!(["different"])),
            ("hash_seed", serde_json::json!("different")),
            ("lock_sha256", serde_json::json!("different")),
            ("reference_environment", serde_json::json!(false)),
        ] {
            let mut changed = serde_json::to_value(python_partition("two", 4, 7, 5)).unwrap();
            changed["evaluator"]["grader_engine"]["python_pool"][field] = value;
            let mut report = NativeReport::new(&summary, None);
            let error = fold_accuracy(
                &mut report,
                &summary,
                vec![
                    (0, Some(first.clone())),
                    (1, Some(serde_json::from_value(changed).unwrap())),
                ],
                true,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("evaluator identity disagrees"),
                "{field}: {error}"
            );
        }
    }

    #[test]
    fn accuracy_partition_refuses_python_pool_fact_overflow() {
        let summary = AccumulatorSummary::new();
        for (pool_size, raised, timeout_exposed, message) in [
            (usize::MAX, 0, 0, "pool size overflow"),
            (0, u64::MAX, 0, "raised count overflow"),
            (0, 0, u64::MAX, "timeout-exposed count overflow"),
        ] {
            let mut report = NativeReport::new(&summary, None);
            let error = fold_accuracy(
                &mut report,
                &summary,
                vec![
                    (
                        0,
                        Some(python_partition("one", pool_size, raised, timeout_exposed)),
                    ),
                    (1, Some(python_partition("two", 1, 1, 1))),
                ],
                true,
            )
            .unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn accuracy_partition_folds_all_raised_export_custody_with_surviving_grades() {
        let summary = AccumulatorSummary::new();
        let mut report = NativeReport::new(&summary, None);
        let mut raised = python_partition("raised", 2, 1, 0);
        raised.records.clear();
        raised.export_records = Some(Vec::new());
        let mut surviving = python_partition("surviving", 2, 0, 0);
        surviving.export_records = Some(vec![
            serde_json::from_value(serde_json::json!({
                "session_num": 1, "x_request_id": "surviving", "worker_id": "fixture",
                "benchmark_phase": "profiling", "timestamp_ns": 10, "task": "math",
                "grader_name": "fixture", "grader_engine": "python", "grader_elapsed_ms": 1.0,
                "passed": true, "unparsed": false, "confidence": 1.0,
                "expected": "B", "actual": "B", "explanation": "fixture", "model_output": "B"
            }))
            .unwrap(),
        ]);
        fold_accuracy(
            &mut report,
            &summary,
            vec![(0, Some(raised)), (1, Some(surviving))],
            true,
        )
        .unwrap();
        assert_eq!(report.accuracy.unwrap().summary.overall.n, 1);
        assert_eq!(report.accuracy_export_records.unwrap().len(), 1);
        let pool = report
            .evaluator
            .unwrap()
            .grader_engine
            .unwrap()
            .python_pool
            .unwrap();
        assert_eq!((pool.pool_size, pool.raised), (4, 1));
    }

    #[test]
    fn accuracy_partition_rebases_nonzero_worker_origins_to_root_timeline() {
        let summary = AccumulatorSummary::new();
        let mut report = NativeReport::new(&summary, None);
        report.summary.run_origin_utc_ns = Some(1000);
        let mut first = partition("one", true);
        first.run_origin_utc_ns = Some(1010);
        let mut second = partition("two", false);
        second.run_origin_utc_ns = Some(1020);
        fold_accuracy(
            &mut report,
            &summary,
            vec![(0, Some(first)), (1, Some(second))],
            true,
        )
        .unwrap();
        assert_eq!(
            (
                report.accuracy_records[0].start_ns,
                report.accuracy_records[0].end_ns
            ),
            (10, 20)
        );
        assert_eq!(
            (
                report.accuracy_records[1].start_ns,
                report.accuracy_records[1].end_ns
            ),
            (20, 30)
        );
    }

    #[test]
    fn accuracy_partition_refuses_missing_duplicate_and_mismatched_custody() {
        let summary = AccumulatorSummary::new();
        let mut report = NativeReport::new(&summary, None);
        assert!(fold_accuracy(&mut report, &summary, vec![(0, None)], true).is_err());
        assert!(
            fold_accuracy(
                &mut report,
                &summary,
                vec![
                    (0, Some(partition("same", true))),
                    (1, Some(partition("same", true)))
                ],
                true
            )
            .is_err()
        );
        let mut changed = partition("two", true);
        changed.evaluator.dataset.revision = Some("different".to_owned());
        assert!(
            fold_accuracy(
                &mut report,
                &summary,
                vec![(0, Some(partition("one", true))), (1, Some(changed))],
                true
            )
            .is_err()
        );
        assert!(
            fold_accuracy(
                &mut report,
                &summary,
                vec![(0, Some(partition("one", true)))],
                false
            )
            .is_err()
        );
    }
}
