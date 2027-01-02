// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy grading errors.

use std::fmt::{self, Display};

/// Errors produced while resolving or running a native accuracy grader.
#[derive(Debug)]
pub enum GraderError {
    /// A requested grader is not registered.
    UnknownGrader {
        /// User-provided name.
        name: String,
        /// Canonical registered names.
        available: Vec<String>,
    },
    /// A grader's isolated execution backend failed.
    GraderExecution(String),
}

impl Display for GraderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownGrader { name, available } => write!(
                f,
                "unknown accuracy grader {name:?}; available graders: {}",
                available.join(", ")
            ),
            Self::GraderExecution(message) => {
                write!(f, "accuracy grader execution failed: {message}")
            }
        }
    }
}

impl std::error::Error for GraderError {}
