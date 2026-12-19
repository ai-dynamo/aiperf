// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy report types: failures, evaluation results, and final run reports.
//!
//! These types compose evaluator-authored grades with native metric summaries.
//! The runtime owns evaluator lifecycle, problem loading, and response capture;
//! these report types live here so they can be shared without dragging in the
//! scheduler, transport, and dataset planes.

use aiperf_core::dispatch::collector::TraceSimulationReport;
use aiperf_core::model::metrics::{AccuracyRecord, GradingResult, NativeReport};
use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
use aiperf_core::model::report::report_output::EvaluatorDatasetReportInfo;
use aiperf_core::model::report::report_output::EvaluatorReportInfo;
use aiperf_core::model::report::report_output::ReportError;
use serde::Serialize;

use crate::accuracy::protocol::{EvaluatorGrade, EvaluatorIdentity, EvaluatorLoadResult};

/// A transport/provider failure retained beside scored records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AccuracyFailure {
    /// Opaque benchmark problem id.
    pub problem_id: String,
    /// Stable request correlation id.
    pub correlation_id: String,
    /// Diagnostic suitable for logs and JSON reports.
    pub message: String,
}

/// Canonical grades and report metadata joined to an existing native metric summary.
#[derive(Debug)]
pub struct AccuracyEvaluation {
    /// Exact evaluator runtime identity from the initialization handshake.
    pub evaluator: EvaluatorIdentity,
    /// Canonical benchmark, dataset, and grader identity from load.
    pub evaluator_load: EvaluatorLoadResult,
    /// Typed overall and per-task analysis.
    pub accuracy: AccuracyAnalysis,
    /// Full per-request grades in native issue order.
    pub records: Vec<AccuracyRecord>,
    /// Native-only artifact rows; external evaluators have no full-result custody.
    pub export_records:
        Option<Vec<aiperf_core::model::report::accuracy_output::AccuracyExportRecord>>,
    /// Transport/provider failures retained in the grading denominator.
    pub failures: Vec<AccuracyFailure>,
    /// Native-v2 evaluator metadata block.
    pub evaluator_report: EvaluatorReportInfo,
}

/// Combined native report for one externally evaluated accuracy run.
#[derive(Debug, Serialize)]
pub struct AccuracyRunReport {
    /// Canonical benchmark name.
    pub benchmark: String,
    /// Target model name.
    pub model: String,
    /// Exact evaluator runtime identity from the initialization handshake.
    pub evaluator: EvaluatorIdentity,
    /// Canonical benchmark, dataset, and grader identity from load.
    pub evaluator_load: EvaluatorLoadResult,
    /// Standard performance report over the same requests.
    pub performance: TraceSimulationReport,
    /// Typed accuracy summary and optional performance join.
    pub accuracy: AccuracyAnalysis,
    /// Unified native-v2 performance, accuracy, and evaluator report.
    pub native_report: NativeReport,
    /// Full per-response grading records in the deterministic capture order.
    pub records: Vec<AccuracyRecord>,
    /// Transport/provider failures. Failed requests remain in the denominator.
    pub failures: Vec<AccuracyFailure>,
}

/// Convert per-request inference failures into native-v2 report errors.
pub fn accuracy_report_errors(failures: &[AccuracyFailure]) -> Vec<ReportError> {
    failures
        .iter()
        .map(|failure| ReportError {
            projection_parts: Vec::new(),
            code: None,
            error_type: "InferenceTransport".to_string(),
            // The log sink trusts `ReportError.message` to be sanitised, so
            // this producer sanitises it here rather than relying on a later
            // pass that the log path does not run.
            message: aiperf_core::model::exchange::redact::redact_diagnostic(&failure.message),
            cause: None,
            cause_chain: None,
            count: 1,
        })
        .collect()
}

/// Convert an evaluator-authored grade into the native grading result.
pub fn grading_result(grade: EvaluatorGrade) -> GradingResult {
    GradingResult {
        correct: grade.correct,
        unparsed: grade.unparsed,
        confidence: Some(grade.confidence),
        extracted: grade.extracted_answer,
        ground_truth: None,
        reasoning: (!grade.reasoning.is_empty()).then_some(grade.reasoning),
    }
}

/// Build the evaluator metadata block from the evaluator and load identity.
pub fn evaluator_report_info(
    evaluator: &dyn crate::accuracy::worker::AccuracyEvaluator,
    loaded: &EvaluatorLoadResult,
) -> EvaluatorReportInfo {
    let identity = evaluator.identity();
    EvaluatorReportInfo {
        protocol: identity.protocol,
        worker_version: identity.worker_version.clone(),
        python_version: identity.python_version.clone(),
        python_executable: identity.python_executable.clone(),
        packages: identity.packages.clone(),
        worker_source_sha256: identity.worker_source_sha256.clone(),
        dependency_lock_sha256: identity.dependency_lock_sha256.clone(),
        container_digest: identity.container_digest.clone(),
        capabilities: identity.capabilities.clone(),
        benchmark: loaded.benchmark.clone(),
        grader: loaded.grader.clone(),
        dataset: EvaluatorDatasetReportInfo {
            provider: loaded.dataset.provider.clone(),
            benchmark: loaded.dataset.benchmark.clone(),
            repository: loaded.dataset.repository.clone(),
            subset: loaded.dataset.subset.clone(),
            revision: loaded.dataset.revision.clone(),
            evaluation_splits: loaded.dataset.evaluation_splits.clone(),
            task_version: loaded.dataset.task_version,
        },
        grader_engine: evaluator.grader_engine_report(),
    }
}
