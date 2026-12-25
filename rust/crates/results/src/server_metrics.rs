// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inference-server `/metrics` telemetry for native AIPerf.
//!
//! This module keeps Prometheus parsing, endpoint compatibility policy,
//! histogram estimation, and server-specific aggregation separate from
//! `metrics`. Phase orchestration owns barriers and the per-source single-flight
//! scrape tasks. Parser, unit-inference, source, and realtime-atlas policies are
//! traits so additional exposition dialects and engines remain injectable.
//!
//! HTTP collection is expressed through the [`MetricsFetcher`] seam rather than
//! a concrete transport; `HttpMetricsFetcher` (behind `live-telemetry`) binds
//! that seam to the shared Clock-injected wire transport from
//! `aiperf_core::transport_http_wire`.

pub mod accumulator;
pub mod atlas;
pub mod factory;
pub mod histogram;
mod history;
#[cfg(feature = "live-telemetry")]
pub mod http_fetcher;
pub mod parser;
pub mod prom_text;
pub mod reconciliation;
pub mod source;

#[cfg(test)]
use aiperf_core::clock::test_util::frozen_clock;

use aiperf_core::model::exchange::measure::RequestRecord;
use async_trait::async_trait;

/// Object-safe seam over a clock-injected HTTP client that performs one
/// non-streaming GET against a server-metrics endpoint.
///
/// The returned [`RequestRecord`] is the boundary-owned measurement value, so
/// scrape policy retains the status, response headers, timing, and body it
/// needs without this module depending on the runtime transport layer.
/// `HttpMetricsFetcher` (behind `live-telemetry`) is the shared implementation
/// over `aiperf_core::transport_http_wire`'s Clock-injected `HttpTransport`.
#[async_trait(?Send)]
pub trait MetricsFetcher {
    /// Issue one GET and return its completed record, errors included.
    async fn fetch(&self, url: &str) -> RequestRecord;
}

pub use atlas::{DerivedServerMetric, ServerMetricAtlas, ServerMetricView, VllmSglangMetricAtlas};
pub use factory::native_server_metrics_accumulator_factory;
pub use histogram::{
    BucketStatistics, HistogramSnapshot, accumulate_bucket_statistics,
    compute_estimated_percentiles,
};
#[cfg(feature = "live-telemetry")]
pub use http_fetcher::HttpMetricsFetcher;
pub use parser::{MetricsParseError, MetricsTextParser, PrometheusTextParser};
pub use source::{
    PrometheusHttpSource, ServerMetricsError, ServerMetricsScrapeMode, ServerMetricsScrapeOutcome,
    ServerMetricsSource,
};

pub use accumulator::{
    ADDITIONAL_ERRORS_MESSAGE, ADDITIONAL_ERRORS_TYPE, DEFAULT_MAX_SERIES,
    MAX_DISTINCT_COLLECTION_ERRORS, ServerMetricsAccumulator, ServerMetricsEndpointInfo,
    ServerMetricsHistoryError, ServerMetricsMergeError, ServerMetricsPhaseBoundary,
    ServerMetricsSummary, ServerMetricsWireState, record_collection_error,
};
