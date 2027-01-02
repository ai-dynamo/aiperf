// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared exporter vocabulary and pure helpers.
//!
//! This module owns the shared, pure helpers every exporter implementation would
//! otherwise re-derive. It defines no boundary type: the `Exporter` trait
//! (owned by `aiperf_results::report::model::exporter`), the export config
//! vocabulary (owned by `crate::model::report::export_config`), and the
//! capture projections (owned by `crate::model::report`) all live outside
//! this module. Everything here consumes and produces those types.
//!
//! - [`helpers`] — endpoint display, run naming, and finite CSV numeric rendering.
//!   The shared CRLF CSV writer belongs to `aiperf_results::export`.
//! - [`capture_helpers`] — navigation of the finalized report projection and the
//!   exact capture projections.
//! - [`unit_inference`] — [`infer_unit`](unit_inference::infer_unit),
//!   [`UnitInferer`](unit_inference::UnitInferer), and
//!   [`PrometheusUnitInferer`](unit_inference::PrometheusUnitInferer) for
//!   server-metrics unit classification.
//!
//! # What this module must not do
//!
//! No helper accepts a raw artifact directory, a runtime-private report or
//! config type, or an `aiperf-engine` value. `aiperf-core` must never depend on
//! `aiperf-engine`.

#![deny(missing_docs)]

pub mod capture_helpers;
pub mod helpers;
pub mod unit_inference;

pub use capture_helpers::{
    CanonicalReportStats, flatten_report_stats, histogram_series, record_metric, report_metric,
    report_metrics, successful_records,
};
pub use helpers::{default_run_name, normalize_endpoint_display};
