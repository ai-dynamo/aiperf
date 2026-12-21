// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Path-free, strict public outcome contracts for agentic-evaluation reports.
//!
//! Protected terminals and sealed score lineage remain in the run-composition
//! crates (`aiperf_eval::runs`'s `trial`, `scheduler` and `reporting` modules).
//! This module only describes their validated, allowlisted public projection.
//!
//! The report model remains available through its consolidated public path.
//! ```
//! use aiperf_eval::model::report as _;
//! ```

pub mod classification;
pub mod compare;
pub mod dataset_metrics;
pub mod generation;
pub mod plan;
pub mod render;
pub mod row;
pub mod run_report;
mod serde_util;
pub mod statistics;
// Public V1 report document and deterministic aggregation.
pub mod v1;
pub mod vocabulary;
