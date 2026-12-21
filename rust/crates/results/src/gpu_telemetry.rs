// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DCGM-first GPU telemetry for native AIPerf.
//!
//! The runtime owns the async collection task and phase barriers. This crate owns DCGM decoding,
//! exact counter snapshots, gauge accumulation, and GPU efficiency rollups.
//!
//! HTTP collection goes through the [`MetricsFetcher`](crate::server_metrics::MetricsFetcher)
//! seam supplied by the runtime, so this crate depends on the boundary-owned
//! measurement vocabulary rather than a concrete transport.

pub mod accumulator;
#[cfg(feature = "amdsmi")]
pub mod amdsmi;
#[cfg(feature = "live-telemetry")]
pub mod collector;
pub mod custom_metrics;
pub mod fields;
pub mod model;
#[cfg(feature = "nvml")]
pub mod nvml;
pub mod parser;
pub mod source;
#[cfg(any(feature = "nvml", feature = "amdsmi"))]
mod vendor_worker;

#[cfg(test)]
use aiperf_core::clock::test_util::frozen_clock;

pub use accumulator::{
    EnergyEfficiencyInputs, GpuLiveCache, GpuLiveMetric, GpuLiveSeries, GpuMergeError,
    GpuMetricRegistrationError, GpuPhaseBoundary, GpuTelemetryAccumulator, GpuTelemetrySummary,
    GpuTelemetryWireState,
};
#[cfg(feature = "live-telemetry")]
pub use collector::GpuTelemetryCollector;
pub use custom_metrics::{
    CustomDcgmField, CustomMetricsError, LoadedCustomMetrics, custom_metric_header,
    load_custom_dcgm_metrics,
};
pub use fields::{
    AMD_METRICS, DCGM_METRICS, GpuMetricKind, GpuMetricSpec, LEGACY_NVIDIA_METRIC_ALIASES,
    RuntimeGpuMetricSpec, amd_metric_spec, dcgm_metric_spec, metric_spec,
    normalize_legacy_nvidia_metric_names,
};
pub use model::{
    AMD_GPU_TELEMETRY_PLATFORM, GpuBoundarySnapshot, GpuMetadata, GpuScrape, GpuSeriesKey,
    GpuTelemetryRecord, NVIDIA_GPU_TELEMETRY_PLATFORM, UNKNOWN_GPU_TELEMETRY_PLATFORM,
};
pub use parser::{DcgmPrometheusDecoder, GpuTelemetryDecoder};
pub use source::{
    DcgmTelemetrySource, GpuScrapeMode, GpuTelemetryError, GpuTelemetrySource, dcgm_display_order,
    is_default_dcgm_endpoint, is_implicit_default_unreachable,
};
