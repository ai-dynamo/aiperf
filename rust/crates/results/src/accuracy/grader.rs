// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native accuracy grader extension seam.
//!
//! The [`Grader`] trait is the seam a native grader implementation fills. The
//! concrete implementations live in `crate::accuracy::graders`, which declares
//! its own registration records against [`crate::accuracy::declaration`]; the runtime
//! registry reads the collected set.

use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;

use crate::accuracy::GraderError;

/// Grades generated text against a benchmark ground truth.
#[async_trait(?Send)]
pub trait Grader {
    /// Stable grader name.
    fn name(&self) -> &'static str;
    /// Oracle plugin registry identifier used in per-record accuracy exports.
    fn export_name(&self) -> &'static str;
    /// Validate optional runtime/backend prerequisites before dispatch begins.
    fn check_available(&self) -> Result<(), GraderError> {
        Ok(())
    }
    /// Grade one response while retaining extraction diagnostics.
    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError>;
}
