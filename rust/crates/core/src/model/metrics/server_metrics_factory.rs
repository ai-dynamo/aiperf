// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit composition contracts for native server-metrics accumulation.
//!
//! Workload execution supplies already parsed records and owns when phase
//! windows close. The results implementation owns retention, aggregation and
//! report metadata. Neither side discovers the other through registration.

use std::collections::BTreeMap;

use crate::model::metrics::server_metrics::ServerMetricsRecord;
use crate::model::metrics::{Phase, SidecarMetric};
use crate::model::report::report_output::ReportServerMetricsMetadata;

/// An owned server-metrics accumulation failure.
pub type NativeServerMetricsError = Box<dyn std::error::Error + Send + Sync>;

/// One closed phase window of server metrics.
pub struct NativeServerMetricsWindow<'a> {
    /// Credential-free endpoint whose records establish the phase boundary.
    pub endpoint_url: &'a str,
    /// Absolute position of the concrete phase in the run.
    pub phase_index: usize,
    /// User-facing phase name.
    pub name: &'a str,
    /// Warmup or profiling phase identity.
    pub kind: Phase,
    /// Dense position among profiling phases, absent for warmup.
    pub profiling_index: Option<usize>,
    /// Inclusive phase-start timestamp.
    pub start_ns: i64,
    /// Inclusive phase-end timestamp.
    pub end_ns: i64,
}

/// One phase window's native server-metric summary.
pub struct NativeServerMetricsPhase {
    /// Derived sidecar metrics keyed by normalized family name.
    pub metrics: BTreeMap<String, SidecarMetric>,
    /// Phase-scoped collection and endpoint metadata.
    pub metadata: ReportServerMetricsMetadata,
    /// Boundary snapshots the window lacks; none is ever invented.
    pub limitations: Vec<&'static str>,
}

/// Native accumulation over explicitly supplied server-metrics records.
pub trait NativeServerMetricsAccumulator {
    /// Retain one complete parsed scrape.
    fn ingest_record(
        &mut self,
        record: ServerMetricsRecord,
    ) -> Result<(), NativeServerMetricsError>;

    /// Read every retained record in deterministic timestamp/endpoint order.
    fn records(&self) -> Result<Vec<ServerMetricsRecord>, NativeServerMetricsError>;

    /// Summarize records inside one closed, inclusive phase window.
    fn phase_window(
        &self,
        window: &NativeServerMetricsWindow<'_>,
    ) -> Result<NativeServerMetricsPhase, NativeServerMetricsError>;
}

/// Construction capability supplied by the crate that owns native accumulation.
pub trait NativeServerMetricsAccumulatorFactory: Sync {
    /// Construct one independent accumulator on the caller's local loop.
    fn create(&self) -> Box<dyn NativeServerMetricsAccumulator>;
}
