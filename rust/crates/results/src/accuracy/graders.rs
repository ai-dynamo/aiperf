// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native accuracy graders: text extraction, math normalization, and code execution.
//!
//! This crate provides nine native grader implementations of the
//! [`Grader`](crate::accuracy::Grader) trait. Pinned Python regression
//! vectors cover the grading result fields. General math/expression/LaTeX parity
//! is not established.
//!
//! Graders are IO-free (excluding the optional [`BubblewrapPythonExecutor`] for
//! LiveCodeBench) and depend only on the `accuracy` module for the grader seam
//! and error types and `aiperf_core::model::metrics` for the grading result type.

mod declaration;
mod grader;

#[cfg(all(test, target_os = "linux"))]
use aiperf_test_support::isolation;

pub use grader::code_execution::{
    ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV, BubblewrapPythonExecutor, CodeExecutionGrader,
    CodeExecutionOutcome, CodeExecutionRefusal, CodeExecutionRequest, CodeExecutor, CodeTestCase,
};
pub use grader::exact::ExactMatchGrader;
pub use grader::extractive::{
    ExpressionGrader, GPQA_ANSWER_WINDOW_ENV, GPQA_FINAL_ANSWER_WINDOW_ENV, GpqaGrader, LatexGrader,
};
pub use grader::gsm8k::Gsm8kGrader;
pub use grader::math::MathGrader;
#[cfg(feature = "prototype-mathlex-symcas")]
pub use grader::mathlex_symcas::{
    MATHLEX_VERSION, PrototypeVerdict, SYMCAS_VERSION, symbolic_equivalent,
};
pub use grader::mmlu_pro::MmluProGrader;
pub use grader::multiple_choice::MultipleChoiceGrader;

// Re-export shared types so `crate::accuracy::graders::GraderError` paths work in
// submodules.
pub(crate) use crate::accuracy::GraderError;
