// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parsed inference-server metrics records.
//!
//! The family/sample representation uses Rust enums to make scalar and
//! histogram payloads mutually exclusive by type. Parsing and accumulation live
//! in `aiperf-results`; this module owns the vocabulary shared with collectors
//! and workload adapters.

use std::collections::BTreeMap;

use crate::model::metrics::Phase;
use serde::{Deserialize, Serialize};

/// Prometheus family semantics preserved through accumulation and export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrometheusMetricType {
    /// Monotonic scalar counter.
    Counter,
    /// Point-in-time scalar gauge.
    Gauge,
    /// Classic cumulative-bucket histogram.
    Histogram,
    /// Server-lifetime summary; parsed but excluded from benchmark exports.
    Summary,
    /// Untyped family, accumulated with gauge-shaped statistics.
    Unknown,
}

impl PrometheusMetricType {
    /// The lowercase family name, identical to the serde spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Counter => "counter",
            Self::Gauge => "gauge",
            Self::Histogram => "histogram",
            Self::Summary => "summary",
            Self::Unknown => "unknown",
        }
    }
}

/// Structured value for one histogram label set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramValue {
    /// Cumulative counts keyed by `le` upper bound.
    pub buckets: BTreeMap<String, f64>,
    /// Cumulative observation sum, when emitted.
    pub sum: Option<f64>,
    /// Cumulative observation count, when emitted.
    pub count: Option<f64>,
}

/// One scalar or histogram sample with its dimensional labels.
///
/// The derived serde form is the distributed worker-group wire form only; it
/// stays externally tagged because positional msgpack (the partition encoding)
/// cannot decode an untagged struct-variant enum. JSONL exports build their
/// own sample shape and do not use this representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetricSample {
    /// Counter, gauge, or unknown scalar.
    Scalar {
        /// Stable labels; empty means unlabeled.
        labels: BTreeMap<String, String>,
        /// Finite sample value.
        value: f64,
    },
    /// Histogram sum/count/buckets grouped by labels excluding `le`.
    Histogram {
        /// Stable base labels; empty means unlabeled.
        labels: BTreeMap<String, String>,
        /// Structured cumulative histogram value.
        value: HistogramValue,
    },
}

impl MetricSample {
    /// Returns this sample's labels independent of value shape.
    pub fn labels(&self) -> &BTreeMap<String, String> {
        match self {
            Self::Scalar { labels, .. } | Self::Histogram { labels, .. } => labels,
        }
    }
}

/// One parsed metric family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricFamily {
    /// Semantic family type.
    pub metric_type: PrometheusMetricType,
    /// HELP text, or an empty string when absent.
    pub description: String,
    /// Last-value-deduplicated label series.
    pub samples: Vec<MetricSample>,
}

/// Complete metrics snapshot from one endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerMetricsRecord {
    /// Credential-free endpoint used for the successful scrape.
    pub endpoint_url: String,
    /// Clock timestamp representing the scrape snapshot.
    pub timestamp_ns: i64,
    /// Optional HTTP round-trip duration.
    pub endpoint_latency_ns: Option<i64>,
    /// Clock timestamp when the control-plane GET began.
    pub request_sent_ns: Option<i64>,
    /// Clock timestamp of the first response byte.
    pub first_byte_ns: Option<i64>,
    /// Whether this body equals the preceding body from this source.
    pub is_duplicate: bool,
    /// Benchmark phase active for this scrape; absent for a boundary baseline.
    pub benchmark_phase: Option<Phase>,
    /// Absolute position of the concrete phase in the run's authored phase
    /// list; absent for a lowering-synthesized phase and for scrapes outside
    /// any phase.
    #[serde(default)]
    pub phase_index: Option<usize>,
    /// Dense zero-based position among profiling-kind phases; absent for a
    /// warmup phase and for scrapes outside any phase.
    #[serde(default)]
    pub profiling_index: Option<usize>,
    /// User-facing name of the concrete phase.
    #[serde(default)]
    pub phase_name: Option<String>,
    /// Semantic kind of the concrete phase.
    #[serde(default)]
    pub phase_kind: Option<Phase>,
    /// Parsed families keyed by normalized name (counter `_total` removed).
    pub metrics: BTreeMap<String, MetricFamily>,
}
