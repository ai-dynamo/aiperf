// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed metrics policy.
//!
//! `slos` is caller-defined; optional fields are omitted when unset.

use serde::{Deserialize, Serialize};

/// The typed native metrics policy.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    /// Goodput SLO thresholds keyed by metric tag (open bag; empty by default).
    pub slos: serde_json::Map<String, serde_json::Value>,
    /// Timeslice window, in seconds (present only when a slice is requested).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_duration_seconds: Option<f64>,
    /// Bounded-memory sketch retention (present only when enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sketch: Option<bool>,
    /// Closed-loop steady-state windowing (present only when enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steady_state: Option<SteadyState>,
    /// Percentage difference between client-tokenized and endpoint-reported
    /// token counts above which a request is counted as discrepant. Absent
    /// selects the native default (10).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_diff_threshold_pct: Option<f64>,
    /// Percentage by which actual output length may fall short of the requested
    /// length before the request counts as mismatched. Absent selects the
    /// native default (5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub osl_mismatch_threshold_pct: Option<f64>,
    /// Absolute cap, in tokens, on the OSL-mismatch allowance. Absent selects
    /// the native default (50).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub osl_mismatch_max_tokens: Option<f64>,
    /// T-digest compression for sketch retention, an integer in the inclusive
    /// range 20..=10000. Absent selects the documented default (500). Resolved
    /// from `AIPERF_METRICS_TDIGEST_COMPRESSION` through the Config-v2 env
    /// overlay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tdigest_compression: Option<u32>,
}

/// Closed-loop steady-state windowing policy for concurrency-target runs.
///
/// When enabled and a concurrency target is configured, the metrics plane emits
/// a steady-state summary computed over the auto-detected saturated window,
/// excluding ramp-up and drain.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SteadyState {
    /// Enables steady-state detection and summarization.
    pub enabled: bool,
    /// Occupancy fraction of the concurrency target that defines "steady".
    /// Must be in `(0, 1]`; absent selects the native default (0.8). An
    /// authored value outside the interval is refused at config validation
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fraction: Option<f64>,
    /// Hybrid latency mode: latency/percentile metrics come from the whole
    /// profiling phase; only throughput comes from the steady window.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hybrid_latency: bool,
}
