// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Semantic view state: what the reducer produces and every renderer consumes.
//!
//! These types are renderer-neutral. They carry observed facts and the
//! producer's own derived values; they never carry widget state, terminal
//! layout, or browser selection. A renderer may group, order, and style them,
//! but it must not re-derive a measured value from receipt time.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use aiperf_core::protocol::runner_v2::MetricSum;

use crate::live_view::cursor::UpstreamCoverage;
use crate::live_view::identity::LiveIdentity;
use crate::live_view::value::{DecimalI64, DecimalU64, serialize_finite, serialize_finite_sum};

/// The phase lifecycle as the view reports it.
///
/// Mirrors the protocol vocabulary; `complete` keeps its completion reason so
/// a grace-timeout or failed phase is never presented as a clean finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseState {
    /// Declared, not started.
    Created,
    /// Executing.
    Started,
    /// Every request is sent; completions remain outstanding.
    SendingComplete,
    /// Terminal.
    Complete,
}

/// The phase kind, preserved per phase rather than collapsed into buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseKind {
    /// Warmup traffic.
    Warmup,
    /// Profiling traffic.
    Profiling,
}

/// Why a phase reached `complete`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseCompletionReason {
    /// Every expected request completed.
    Completed,
    /// The grace period expired with requests outstanding.
    GraceTimeout,
    /// The run was cancelled.
    Cancelled,
    /// The phase was force-completed.
    ForceCompleted,
    /// The phase failed.
    Failed,
}

/// The counters, expectations, and producer-derived rates of one phase.
///
/// Every field is either an observed value or absent. Rates and ETAs are the
/// producer's own observations and are never recomputed from receipt time.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseStats {
    /// Phase start, wall-clock Unix nanoseconds (or virtual-clock reading).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_ns: Option<DecimalI64>,
    /// When every request had been sent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sent_end_ns: Option<DecimalI64>,
    /// When every outstanding request had completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requests_end_ns: Option<DecimalI64>,
    /// When record processing finished.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub records_end_ns: Option<DecimalI64>,
    /// Requests sent.
    pub requests_sent: u64,
    /// Requests completed.
    pub requests_completed: u64,
    /// Requests cancelled.
    pub requests_cancelled: u64,
    /// Request errors.
    pub request_errors: u64,
    /// Sessions sent.
    pub sent_sessions: u64,
    /// Sessions completed.
    pub completed_sessions: u64,
    /// Sessions cancelled.
    pub cancelled_sessions: u64,
    /// Expected request budget, when the plan declares one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_expected_requests: Option<u64>,
    /// Expected session budget, when the plan declares one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_num_sessions: Option<u64>,
    /// Expected duration in seconds, when the plan declares one.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub expected_duration_sec: Option<f64>,
    /// Expected grace period in seconds, when the plan declares one.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub expected_grace_period_sec: Option<f64>,
    /// Whether the grace period was triggered.
    pub timeout_triggered: bool,
    /// External cancellation was requested. The end-condition flags are
    /// independent of each other and of the phase completion reason.
    #[serde(default)]
    pub was_cancelled: bool,
    /// In-flight returns exceeded their grace deadline.
    #[serde(default)]
    pub grace_period_timeout_triggered: bool,
    /// Cancelled returns exceeded the drain deadline.
    #[serde(default)]
    pub cancel_drain_timeout_triggered: bool,
    /// Stuck-request cleanup forced phase completion.
    #[serde(default)]
    pub forced_completion: bool,
    /// Successfully processed records.
    pub success_records: u64,
    /// Records that failed processing.
    pub error_records: u64,
    /// Final completed-request count reported at completion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_requests_completed: Option<u64>,
    /// Producer-reported request rate.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub requests_per_second: Option<f64>,
    /// Producer-reported record rate.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub records_per_second: Option<f64>,
    /// Producer-reported request ETA in seconds.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub requests_eta_sec: Option<f64>,
    /// Producer-reported record ETA in seconds.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub records_eta_sec: Option<f64>,
}

/// One phase row, keyed by phase index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseRow {
    /// Phase index within the run.
    pub index: u32,
    /// Phase name as the plan declares it.
    pub name: String,
    /// Phase kind.
    pub kind: PhaseKind,
    /// Lifecycle state.
    pub state: PhaseState,
    /// Completion reason; present exactly when `state` is `complete`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_reason: Option<PhaseCompletionReason>,
    /// Counters, expectations, and producer-derived rates.
    pub stats: PhaseStats,
}

/// Record-processing state for the run as a whole.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordsRow {
    /// Successfully processed records.
    pub success_records: u64,
    /// Records that failed processing.
    pub error_records: u64,
    /// Final completed-request count, when reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_requests_completed: Option<u64>,
    /// Processing start, when observed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_ns: Option<DecimalI64>,
    /// Processing end, when observed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub records_end_ns: Option<DecimalI64>,
    /// Whether records are still arriving.
    pub active: bool,
    /// Whether the producer reported all records received.
    pub complete: bool,
}

/// Which scope a metric row describes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MetricScope {
    /// Whole-run scope.
    Run,
    /// One phase's scope.
    Phase {
        /// Phase index.
        phase_index: u32,
        /// Phase name.
        phase_name: String,
    },
}

/// One metric's display-unit statistics, keyed by catalog tag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricRow {
    /// Catalog tag.
    pub tag: String,
    /// Human-readable header.
    pub header: String,
    /// Display unit.
    pub unit: String,
    /// Scope this row was observed in.
    pub scope: MetricScope,
    /// Observation time of this row.
    pub observed_at_ns: DecimalI64,
    /// Mean, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub avg: Option<f64>,
    /// Minimum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub min: Option<f64>,
    /// Maximum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub max: Option<f64>,
    /// p1, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p1: Option<f64>,
    /// p5, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p5: Option<f64>,
    /// p10, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p10: Option<f64>,
    /// p25, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p25: Option<f64>,
    /// Median, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p50: Option<f64>,
    /// p75, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p75: Option<f64>,
    /// p90, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p90: Option<f64>,
    /// p95, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p95: Option<f64>,
    /// p99, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p99: Option<f64>,
    /// Standard deviation, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub std: Option<f64>,
    /// Sample count, when observed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count: Option<u64>,
    /// Observation sum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite_sum"
    )]
    pub sum: Option<MetricSum>,
    /// Latest value for a cumulative ratio row, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub current: Option<f64>,
}

/// One deterministic bucket of a metric's event-time series.
///
/// A bucket retains the latest observation in its interval; percentiles are
/// never averaged or interpolated across observations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeriesPoint {
    /// Bucket start, wall-clock Unix nanoseconds.
    pub t_ns: DecimalI64,
    /// The latest observation's statistics in that bucket.
    pub values: SeriesValues,
}

/// The statistics a series point carries.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeriesValues {
    /// Mean, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub avg: Option<f64>,
    /// Minimum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub min: Option<f64>,
    /// Maximum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub max: Option<f64>,
    /// Median, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p50: Option<f64>,
    /// p90, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p90: Option<f64>,
    /// p99, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p99: Option<f64>,
}

/// A bounded event-time series for one metric tag.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Series {
    /// Buckets, oldest first, at most [`crate::live_view::bounds::MAX_SERIES_POINTS`].
    pub points: Vec<SeriesPoint>,
    /// Whether older buckets were discarded to stay in bounds.
    pub truncated: bool,
}

/// Classified worker health, as the producer reports it.
///
/// A closed vocabulary: the producer classifies a worker into exactly one of
/// these, so the projection carries the classification rather than a string
/// that has to be allocated on every status observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerHealth {
    /// The worker is reporting normally.
    Healthy,
    /// The worker is under high load.
    HighLoad,
    /// The worker reported an error.
    Error,
    /// The worker has no work in flight.
    Idle,
    /// The worker's reports have gone stale.
    Stale,
}

/// One execution unit's row, keyed by worker id.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRow {
    /// Worker identity as the producer names it.
    pub id: String,
    /// Classified health.
    pub status: WorkerHealth,
    /// Tasks admitted.
    pub tasks_total: u64,
    /// Tasks completed.
    pub tasks_completed: u64,
    /// Tasks failed.
    pub tasks_failed: u64,
    /// Tasks neither completed nor failed, computed with saturating
    /// arithmetic so a producer inconsistency cannot underflow.
    pub in_flight: u64,
    /// CPU percentage, absent when not sampled.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub cpu_percent: Option<f64>,
    /// Resident set size in bytes, absent when not sampled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rss_bytes: Option<u64>,
    /// Characters read, absent when not sampled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_chars: Option<u64>,
    /// Characters written, absent when not sampled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub write_chars: Option<u64>,
}

/// One GPU's identity and live metrics, keyed by `endpoint` + `gpu_index`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuRow {
    /// Telemetry endpoint that reported this GPU.
    pub endpoint: String,
    /// GPU index on that endpoint.
    pub gpu_index: u32,
    /// GPU UUID.
    pub gpu_uuid: String,
    /// GPU model.
    pub model: String,
    /// Per-metric rows.
    pub metrics: Vec<GpuMetricRow>,
}

/// One GPU metric's latest value and statistics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuMetricRow {
    /// Catalog tag.
    pub tag: String,
    /// Display name.
    pub name: String,
    /// Display unit.
    pub unit: String,
    /// Latest observed value, when the producer reports one.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub current: Option<f64>,
    /// Mean, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub avg: Option<f64>,
    /// Minimum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub min: Option<f64>,
    /// Maximum, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub max: Option<f64>,
    /// p99, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p99: Option<f64>,
    /// p90, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p90: Option<f64>,
    /// p50, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub p50: Option<f64>,
    /// Standard deviation, when observed.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_finite"
    )]
    pub std: Option<f64>,
}

/// How far the run has progressed toward a host-validated outcome.
///
/// A received terminal is not a verified exit: the host validates the
/// terminal against the process outcome after reaping, and the view keeps the
/// distinction instead of claiming completion early.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum TerminalState {
    /// No terminal observation yet.
    #[default]
    NotReceived,
    /// The producer reported a terminal; the host has not verified it.
    Received {
        /// The host clock sample taken when the terminal was observed, when
        /// the host supplied one. The terminal frame itself carries no
        /// timestamp, so this stays absent rather than being invented.
        observed_at_ns: Option<DecimalI64>,
    },
    /// The host verified the process outcome.
    Finalized {
        /// Whether the run succeeded.
        success: bool,
    },
}

/// Run-level facts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunMeta {
    /// Benchmark identity as the producer names it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark_id: Option<String>,
    /// Run start, wall-clock Unix nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at_ns: Option<DecimalI64>,
    /// Terminal progression.
    pub terminal: TerminalState,
    /// The most recent host clock sample the reducer was given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_clock_ns: Option<DecimalI64>,
}

/// Distributed coverage of the latest metrics observation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsCoverage {
    /// Worker groups that reported.
    pub worker_groups_observed: u32,
    /// Worker groups the run expects.
    pub worker_groups_expected: u32,
    /// Worker groups whose latest snapshot was stale.
    pub stale_worker_groups: Vec<u32>,
}

impl MetricsCoverage {
    /// Whether every expected worker group reported fresh data.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.worker_groups_expected > 0
            && self.worker_groups_observed >= self.worker_groups_expected
            && self.stale_worker_groups.is_empty()
    }
}

/// The complete semantic state of one observed run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunView {
    /// The projection this view belongs to.
    pub identity: LiveIdentity,
    /// Run-level facts.
    pub run: RunMeta,
    /// Phase rows keyed by decimal phase index.
    pub phases: BTreeMap<String, PhaseRow>,
    /// Record-processing state.
    pub records: RecordsRow,
    /// Metric rows keyed by catalog tag.
    pub metrics: BTreeMap<String, MetricRow>,
    /// Bounded event-time series keyed by catalog tag.
    pub series: BTreeMap<String, Series>,
    /// Worker rows keyed by worker id.
    pub workers: BTreeMap<String, WorkerRow>,
    /// GPU rows keyed by `endpoint#index`.
    pub gpus: BTreeMap<String, GpuRow>,
    /// GPUs the producer reported but could not fit in its frame.
    pub omitted_gpus: u32,
    /// Coverage of the latest metrics observation.
    pub metrics_coverage: MetricsCoverage,
    /// What the projection has observed upstream.
    pub coverage: UpstreamCoverage,
    /// The projection revision this view is at.
    pub revision: DecimalU64,
}

impl RunView {
    /// A fresh, empty view for `identity` at revision zero.
    #[must_use]
    pub fn new(identity: LiveIdentity) -> Self {
        Self {
            identity,
            run: RunMeta::default(),
            phases: BTreeMap::new(),
            records: RecordsRow::default(),
            metrics: BTreeMap::new(),
            series: BTreeMap::new(),
            workers: BTreeMap::new(),
            gpus: BTreeMap::new(),
            omitted_gpus: 0,
            metrics_coverage: MetricsCoverage::default(),
            coverage: UpstreamCoverage::default(),
            revision: DecimalU64(0),
        }
    }
}
