// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static-accuracy grading and scoring.
//!
//! The [`AccuracyEvaluator`] protocol isolates benchmark semantics in a Python
//! worker while Rust owns request dispatch, measurement, and reporting. The
//! [`grader_process`] pool runs the `python` grading engine — the per-grader
//! default wherever the Rust grader is not proven equivalent to the oracle: the
//! vendored oracle grader classes in private supervised `grade/v1` helper
//! processes.
//!
//! This module also owns the native [`Grader`] extension seam with its
//! [`declaration`] registration slice; the concrete grader implementations live
//! in `crate::accuracy::graders`. Benchmark datasets, problem selection and
//! prompt construction are the workloads half, `aiperf_workloads::accuracy`.

pub mod declaration;
pub mod error;
pub mod grade_protocol;
pub mod grader;
pub mod grader_process;
pub mod graders;
pub mod protocol;
pub mod report;
pub mod worker;

pub use declaration::{GRADER_REGISTRATIONS, GraderRegistration, grader_declarations};
pub use error::GraderError;
pub use grader::Grader;

pub use grader_process::{GraderPool, GraderProcessError, default_pool_size};
pub use protocol::{
    EVALUATOR_PROTOCOL_VERSION, EvaluatorDatasetIdentity, EvaluatorGenerationConfig,
    EvaluatorGrade, EvaluatorGradeBatch, EvaluatorGradeItem, EvaluatorGradeRaised,
    EvaluatorIdentity, EvaluatorLoadConfig, EvaluatorLoadResult, EvaluatorMessage,
    EvaluatorProblem, EvaluatorProblemPage, ProblemId,
};
pub use report::{
    AccuracyEvaluation, AccuracyFailure, AccuracyRunReport, accuracy_report_errors,
    evaluator_report_info, grading_result,
};
pub use worker::{
    AccuracyEvaluator, AccuracyPythonError, EvaluatorLogSink, EvaluatorWorkerError,
    PythonEvaluator, StderrEvaluatorLogSink, WorkerProcessConfig, resolve_accuracy_python,
};

/// Serializes every test in this crate that mutates `AIPERF_ACCURACY_PYTHON`.
///
/// The variable is process-global and two modules read it: [`worker`]'s
/// resolver tests and [`grader_process`]'s pool-discovery tests. They must
/// share one lock: module-local locks would let the two modules' tests run
/// concurrently and observe each other's value, so both modules' tests mutate
/// the same process-global variable under this single lock.
#[cfg(test)]
pub(crate) static ACCURACY_PYTHON_TEST_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
