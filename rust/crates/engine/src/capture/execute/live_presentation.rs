// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure derivations shared by every producer of the protocol-v2 live
//! presentation events (`phase_state`, `phase_progress`, `live_metrics`,
//! `worker_status`): the single-thread publisher, the sharded coordinator, and
//! the distributed controller.
//!
//! Everything here is deterministic given its inputs. The only I/O is the
//! Linux `/proc` sampler, which performs bounded no-follow reads and reports
//! absent values (never fabricated ones) anywhere it cannot sample.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::host_probe::memory_footprint::MemorySnapshotDiagnostic;
use aiperf_core::host_probe::memory_footprint::MemorySnapshotScope;
use aiperf_core::host_probe::memory_footprint::ProcessMemoryAvailability;
use aiperf_core::host_probe::process_memory::ProcessMemoryScope;
use aiperf_core::host_probe::process_memory::ProcessMemorySnapshot;
use aiperf_core::host_probe::process_memory::ScopedMemorySample;
use aiperf_core::model::metrics::catalog::spec_for;
use aiperf_core::model::metrics::value::MetricValue;
use aiperf_core::model::report::metric_tag::MetricTagId;
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::MetricResult,
    aiperf_core::model::metrics::MetricResultData, aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::protocol::runner_v2::PhaseCompletionReasonV2,
    aiperf_core::protocol::runner_v2::PhaseKindV2,
    aiperf_core::protocol::runner_v2::PhaseLifecycleStateV2,
    aiperf_core::protocol::runner_v2::RunEventKindV2,
};
use {
    aiperf_core::protocol::runner_v2::event::LiveMetricV2,
    aiperf_core::protocol::runner_v2::event::MemoryInventoryPointV2,
    aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    aiperf_core::protocol::runner_v2::event::MetricSum,
    aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2,
    aiperf_core::protocol::runner_v2::event::PhaseStateV2,
    aiperf_core::protocol::runner_v2::event::RunEventV2,
    aiperf_core::protocol::runner_v2::event::WorkerHealthV2,
    aiperf_core::protocol::runner_v2::event::WorkerStatusEntryV2,
};
use {
    aiperf_workloads::timing::GracePeriod, aiperf_workloads::timing::PhaseCompletionReason,
    aiperf_workloads::timing::PhaseKind, aiperf_workloads::timing::PhaseState,
    aiperf_workloads::timing::PhaseStats,
};

use crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink;
use {crate::kernel::event_writer::EventWriterHandle, crate::kernel::event_writer::Sequencer};
use {
    aiperf_workloads::scheduling::memory_inventory::MemoryInventoryCensus,
    aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink,
};

const NANOS_PER_SECOND: f64 = 1_000_000_000.0;

// ---------------------------------------------------------------------------
// Wall-clock projection
// ---------------------------------------------------------------------------

/// Projects run-clock readings onto wall-clock Unix nanoseconds so every live
/// presentation timestamp is comparable with the frontend's own clock.
///
/// A virtual clock has no wall clock (no anchor); its readings pass through
/// unchanged, which the protocol documents as the virtual timeline.
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveTimeline {
    anchor: Option<UtcMonotonicAnchor>,
}

impl LiveTimeline {
    /// A timeline anchored to the run's UTC anchor, when one was captured.
    #[must_use]
    pub fn new(anchor: Option<UtcMonotonicAnchor>) -> Self {
        Self { anchor }
    }

    /// Wall-clock Unix nanoseconds of a run-clock reading.
    #[must_use]
    pub fn wall_ns(&self, clock_ns: i64) -> i64 {
        self.anchor
            .and_then(|anchor| anchor.utc_ns_at(clock_ns).ok())
            .unwrap_or(clock_ns)
    }
}

// ---------------------------------------------------------------------------
// Phase lifecycle and progress
// ---------------------------------------------------------------------------

/// Protocol phase kind of a timing phase kind.
#[must_use]
pub fn phase_kind_v2(kind: PhaseKind) -> PhaseKindV2 {
    match kind {
        PhaseKind::Warmup => PhaseKindV2::Warmup,
        PhaseKind::Profiling => PhaseKindV2::Profiling,
    }
}

/// Protocol lifecycle state of a timing phase state.
#[must_use]
pub fn phase_state_v2(state: PhaseState) -> PhaseLifecycleStateV2 {
    match state {
        PhaseState::Created => PhaseLifecycleStateV2::Created,
        PhaseState::Started => PhaseLifecycleStateV2::Started,
        PhaseState::SendingComplete => PhaseLifecycleStateV2::SendingComplete,
        PhaseState::Complete => PhaseLifecycleStateV2::Complete,
    }
}

/// Protocol completion reason of a timing completion reason.
#[must_use]
pub fn completion_reason_v2(reason: PhaseCompletionReason) -> PhaseCompletionReasonV2 {
    match reason {
        PhaseCompletionReason::Completed => PhaseCompletionReasonV2::Completed,
        PhaseCompletionReason::GraceTimeout => PhaseCompletionReasonV2::GraceTimeout,
        PhaseCompletionReason::Cancelled => PhaseCompletionReasonV2::Cancelled,
        PhaseCompletionReason::ForceCompleted => PhaseCompletionReasonV2::ForceCompleted,
        PhaseCompletionReason::Failed => PhaseCompletionReasonV2::Failed,
    }
}

/// Per-phase `phase_state` revision bookkeeping: emits each distinct
/// lifecycle state of a phase identity exactly once, in order, with revisions
/// starting at zero and increasing by one per emitted observation.
#[derive(Debug, Default)]
pub struct PhaseStateTracker {
    emitted: BTreeMap<(u32, String), (PhaseLifecycleStateV2, u64)>,
}

impl PhaseStateTracker {
    /// The `phase_state` events needed to advance `phase` to `state`.
    ///
    /// Intermediate states a producer never observed (for example `created`
    /// when the first observation is already `started`) are synthesized in
    /// order so every consumer sees the full lifecycle exactly once; a
    /// regressing or repeated state produces nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        benchmark_id: &str,
        phase_index: u32,
        phase_name: &str,
        phase_kind: PhaseKindV2,
        state: PhaseLifecycleStateV2,
        completion_reason: Option<PhaseCompletionReasonV2>,
        observed_at_ns: i64,
        mut next_sequence: impl FnMut() -> u64,
    ) -> Vec<PhaseStateV2> {
        let key = (phase_index, phase_name.to_owned());
        let target = state_rank(state);
        let (mut rank, mut revision) = match self.emitted.get(&key) {
            Some((emitted, revision)) => (Some(state_rank(*emitted)), revision + 1),
            None => (None, 0),
        };
        let mut events = Vec::new();
        while rank.is_none_or(|rank| rank < target) {
            let next = rank.map_or(0, |rank| rank + 1);
            let next_state = STATES[usize::from(next)];
            events.push(PhaseStateV2 {
                protocol_version: 2,
                event: RunEventKindV2::PhaseState,
                sequence: next_sequence(),
                benchmark_id: benchmark_id.to_owned(),
                phase_index,
                phase_name: phase_name.to_owned(),
                phase_kind,
                revision,
                state: next_state,
                observed_at_ns,
                completion_reason: (next_state == PhaseLifecycleStateV2::Complete)
                    .then(|| completion_reason.unwrap_or(PhaseCompletionReasonV2::Completed)),
            });
            self.emitted.insert(key.clone(), (next_state, revision));
            revision += 1;
            rank = Some(next);
        }
        events
    }
}

const STATES: [PhaseLifecycleStateV2; 4] = [
    PhaseLifecycleStateV2::Created,
    PhaseLifecycleStateV2::Started,
    PhaseLifecycleStateV2::SendingComplete,
    PhaseLifecycleStateV2::Complete,
];

fn state_rank(state: PhaseLifecycleStateV2) -> u8 {
    match state {
        PhaseLifecycleStateV2::Created => 0,
        PhaseLifecycleStateV2::Started => 1,
        PhaseLifecycleStateV2::SendingComplete => 2,
        PhaseLifecycleStateV2::Complete => 3,
    }
}

/// Success/error record counters of one phase, from the native records fold.
///
/// Native records are folded inline as each request completes (no separate
/// records-manager queue as in the oracle), so these track request completion
/// closely; they differ only by records the fold excludes (prewarm and
/// context-overflow skips) and by completion-to-fold ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RecordCounters {
    /// Records folded without an error outcome.
    pub success: u64,
    /// Records folded with an error (or cancelled) outcome.
    pub error: u64,
}

impl RecordCounters {
    /// Fold one completed record's outcome. Prewarm and context-overflow
    /// skips are not report records and are not counted.
    pub fn observe(&mut self, ingest: &RecordIngest) {
        if ingest.is_prewarm || ingest.context_overflow_skip {
            return;
        }
        if aiperf_core::model::metrics::outcome::Outcome::of_record(ingest).is_unsuccessful() {
            self.error = self.error.saturating_add(1);
        } else {
            self.success = self.success.saturating_add(1);
        }
    }

    /// Sum two counters.
    #[must_use]
    pub fn merged(self, other: Self) -> Self {
        Self {
            success: self.success.saturating_add(other.success),
            error: self.error.saturating_add(other.error),
        }
    }
}

/// `CreditPhaseStats.requests_progress_percent`: the highest
/// applicable percentage — completed/expected requests, elapsed/expected
/// duration at `now_ns`, or completed/expected sessions — capped at 100;
/// `None` until the phase has started. The CLI's non-TTY progress throttle
/// consumes this at the event's `observed_at_ns`, recomputing the exact
/// percent the publisher derived rates from.
#[must_use]
pub fn requests_progress_percent(stats: &PhaseProgressStatsV2, now_ns: i64) -> Option<f64> {
    let start_ns = stats.start_ns?;
    if stats.requests_end_ns.is_some() {
        return Some(100.0);
    }
    let mut percentages = Vec::with_capacity(3);
    if let Some(total) = stats.total_expected_requests.filter(|total| *total != 0) {
        percentages.push(stats.requests_completed as f64 / total as f64 * 100.0);
    }
    if let Some(duration_sec) = stats.expected_duration_sec.filter(|sec| *sec != 0.0) {
        let elapsed_ns = (now_ns - start_ns) as f64;
        percentages.push(elapsed_ns / (duration_sec * NANOS_PER_SECOND) * 100.0);
    }
    if let Some(sessions) = stats
        .expected_num_sessions
        .filter(|sessions| *sessions != 0)
    {
        percentages.push(stats.completed_sessions as f64 / sessions as f64 * 100.0);
    }
    percentages
        .into_iter()
        .reduce(f64::max)
        .map(|highest| highest.min(100.0))
}

/// `PhaseRecordsStats.records_progress_percent`.
fn records_progress_percent(stats: &PhaseProgressStatsV2) -> Option<f64> {
    let total_records = stats.success_records.saturating_add(stats.error_records) as f64;
    if let Some(final_completed) = stats.final_requests_completed.filter(|value| *value != 0) {
        return Some(total_records / final_completed as f64 * 100.0);
    }
    if let Some(total) = stats.total_expected_requests.filter(|value| *value != 0) {
        return Some(total_records / total as f64 * 100.0);
    }
    None
}

/// `ProgressTracker._update_phase_progress`'s rate and ETA:
/// `None` when the percent is unknown/zero or nothing finished; otherwise
/// `finished / elapsed` and `(100 - pct) / (pct / elapsed)`. The oracle
/// substitutes "now" for a missing start (a zero elapsed, which divides by
/// zero there); a non-positive elapsed time yields `None` here.
fn rate_and_eta(
    percent: Option<f64>,
    finished: u64,
    start_ns: Option<i64>,
    now_ns: i64,
) -> (Option<f64>, Option<f64>) {
    let Some(percent) = percent.filter(|percent| *percent != 0.0) else {
        return (None, None);
    };
    if finished == 0 {
        return (None, None);
    }
    let duration_sec = (now_ns - start_ns.unwrap_or(now_ns)) as f64 / NANOS_PER_SECOND;
    if duration_sec <= 0.0 {
        return (None, None);
    }
    let per_second = finished as f64 / duration_sec;
    let eta_sec = (100.0 - percent) / (percent / duration_sec);
    (
        per_second.is_finite().then_some(per_second),
        eta_sec.is_finite().then_some(eta_sec),
    )
}

/// Build one phase's `phase_progress` statistics from the scheduler's
/// [`PhaseStats`], the phase's folded record counters, and the wall-clock
/// observation instant `now_wall_ns`.
#[must_use]
pub fn phase_progress_stats(
    stats: &PhaseStats,
    records: RecordCounters,
    timeline: &LiveTimeline,
    now_wall_ns: i64,
) -> PhaseProgressStatsV2 {
    let requests_end_ns = stats.requests_end_ns.map(|ns| timeline.wall_ns(ns));
    let mut progress = PhaseProgressStatsV2 {
        start_ns: stats.start_ns.map(|ns| timeline.wall_ns(ns)),
        sent_end_ns: stats.sent_end_ns.map(|ns| timeline.wall_ns(ns)),
        requests_end_ns,
        // Records fold inline at completion, so every record of a complete
        // phase has been processed by the time the phase completes.
        records_end_ns: requests_end_ns,
        requests_sent: stats.final_requests_sent.unwrap_or(stats.requests_sent),
        requests_completed: stats
            .final_requests_completed
            .unwrap_or(stats.requests_completed),
        requests_cancelled: stats
            .final_requests_cancelled
            .unwrap_or(stats.requests_cancelled),
        request_errors: stats.final_request_errors.unwrap_or(stats.request_errors),
        sent_sessions: stats.final_sent_sessions.unwrap_or(stats.sent_sessions),
        completed_sessions: stats
            .final_completed_sessions
            .unwrap_or(stats.completed_sessions),
        cancelled_sessions: stats
            .final_cancelled_sessions
            .unwrap_or(stats.cancelled_sessions),
        total_expected_requests: stats.total_expected_requests,
        expected_num_sessions: stats.expected_num_sessions,
        expected_duration_sec: stats
            .expected_duration_ns
            .map(|ns| ns as f64 / NANOS_PER_SECOND),
        expected_grace_period_sec: match stats.grace_period {
            GracePeriod::Disabled => Some(0.0),
            GracePeriod::Finite(ns) => Some(ns as f64 / NANOS_PER_SECOND),
            GracePeriod::Infinite => None,
        },
        timeout_triggered: stats.timeout_triggered,
        was_cancelled: stats.was_cancelled,
        grace_period_timeout_triggered: stats.grace_period_timeout_triggered,
        cancel_drain_timeout_triggered: stats.cancel_drain_timeout_triggered,
        forced_completion: stats.forced_completion,
        success_records: records.success,
        error_records: records.error,
        final_requests_completed: stats.final_requests_completed,
        ..PhaseProgressStatsV2::default()
    };
    derive_progress_rates(&mut progress, now_wall_ns);
    progress
}

/// Fill the oracle-derived rate and ETA fields of `progress` at `now_wall_ns`.
pub fn derive_progress_rates(progress: &mut PhaseProgressStatsV2, now_wall_ns: i64) {
    let (requests_per_second, requests_eta_sec) = rate_and_eta(
        requests_progress_percent(progress, now_wall_ns),
        progress.requests_completed,
        progress.start_ns,
        now_wall_ns,
    );
    let (records_per_second, records_eta_sec) = rate_and_eta(
        records_progress_percent(progress),
        progress
            .success_records
            .saturating_add(progress.error_records),
        progress.start_ns,
        now_wall_ns,
    );
    progress.requests_per_second = requests_per_second;
    progress.requests_eta_sec = requests_eta_sec;
    progress.records_per_second = records_per_second;
    progress.records_eta_sec = records_eta_sec;
}

/// Combine several execution units' statistics for one phase (sharded runs):
/// counters and expectations sum, the start is the earliest, and the end
/// timestamps are present only once every unit has reached them (the latest).
#[must_use]
pub fn merge_phase_progress(parts: &[PhaseProgressStatsV2]) -> PhaseProgressStatsV2 {
    let mut merged = PhaseProgressStatsV2::default();
    let all = |field: fn(&PhaseProgressStatsV2) -> Option<i64>| -> Option<i64> {
        parts
            .iter()
            .map(field)
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()
    };
    let sum = |field: fn(&PhaseProgressStatsV2) -> Option<u64>| -> Option<u64> {
        parts
            .iter()
            .map(field)
            .collect::<Option<Vec<_>>>()
            .map(|values| values.into_iter().fold(0u64, u64::saturating_add))
    };
    merged.start_ns = parts.iter().filter_map(|part| part.start_ns).min();
    merged.sent_end_ns = all(|part| part.sent_end_ns);
    merged.requests_end_ns = all(|part| part.requests_end_ns);
    merged.records_end_ns = all(|part| part.records_end_ns);
    for part in parts {
        merged.requests_sent = merged.requests_sent.saturating_add(part.requests_sent);
        merged.requests_completed = merged
            .requests_completed
            .saturating_add(part.requests_completed);
        merged.requests_cancelled = merged
            .requests_cancelled
            .saturating_add(part.requests_cancelled);
        merged.request_errors = merged.request_errors.saturating_add(part.request_errors);
        merged.sent_sessions = merged.sent_sessions.saturating_add(part.sent_sessions);
        merged.completed_sessions = merged
            .completed_sessions
            .saturating_add(part.completed_sessions);
        merged.cancelled_sessions = merged
            .cancelled_sessions
            .saturating_add(part.cancelled_sessions);
        merged.success_records = merged.success_records.saturating_add(part.success_records);
        merged.error_records = merged.error_records.saturating_add(part.error_records);
        merged.timeout_triggered |= part.timeout_triggered;
        merged.was_cancelled |= part.was_cancelled;
        merged.grace_period_timeout_triggered |= part.grace_period_timeout_triggered;
        merged.cancel_drain_timeout_triggered |= part.cancel_drain_timeout_triggered;
        merged.forced_completion |= part.forced_completion;
    }
    merged.total_expected_requests = sum(|part| part.total_expected_requests);
    merged.expected_num_sessions = sum(|part| part.expected_num_sessions);
    merged.final_requests_completed = sum(|part| part.final_requests_completed);
    merged.expected_duration_sec = parts
        .iter()
        .filter_map(|part| part.expected_duration_sec)
        .reduce(f64::max);
    merged.expected_grace_period_sec = parts
        .iter()
        .map(|part| part.expected_grace_period_sec)
        .collect::<Option<Vec<_>>>()
        .and_then(|values| values.into_iter().reduce(f64::max));
    merged
}

// ---------------------------------------------------------------------------
// Live metrics
// ---------------------------------------------------------------------------

/// Convert one accumulator summary (already in display units) into the
/// `live_metrics` table, ordered by catalog display order and then tag.
/// Scalar metrics carry only `avg`; a ratio also carries its cumulative
/// `current` percentage and its integer block count/sum; non-finite values are
/// absent.
#[must_use]
pub fn live_metrics_from_summary(summary: &AccumulatorSummary) -> Vec<LiveMetricV2> {
    let mut metrics: Vec<(u32, LiveMetricV2)> = summary
        .results()
        .map(|(_, result)| (display_order(result), live_metric(result)))
        .collect();
    metrics.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.tag.cmp(&right.1.tag))
    });
    metrics.into_iter().map(|(_, metric)| metric).collect()
}

fn display_order(result: &MetricResult) -> u32 {
    result
        .source_tag
        .or_else(|| MetricTagId::resolve(&result.tag))
        .and_then(|tag| spec_for(tag).display_order())
        .unwrap_or(u32::MAX)
}

fn finite(value: MetricValue) -> Option<f64> {
    value.as_f64().filter(|value| value.is_finite())
}

fn live_metric(result: &MetricResult) -> LiveMetricV2 {
    let mut metric = LiveMetricV2 {
        tag: result.tag.clone(),
        header: result.header.clone(),
        unit: result.unit.clone(),
        avg: None,
        min: None,
        max: None,
        p1: None,
        p5: None,
        p10: None,
        p25: None,
        p50: None,
        p75: None,
        p90: None,
        p95: None,
        p99: None,
        std: None,
        count: None,
        sum: None,
        current: None,
    };
    let percentile = |percentiles: &BTreeMap<u32, MetricValue>, key: u32| {
        percentiles.get(&key).copied().and_then(finite)
    };
    match &result.data {
        MetricResultData::Scalar { value } => metric.avg = finite(*value),
        MetricResultData::Ratio(stats) => {
            metric.avg = finite(stats.avg);
            metric.current = finite(stats.current);
            metric.count = Some(stats.count);
            metric.sum = Some(MetricSum::Integer(stats.sum));
        }
        MetricResultData::Distribution(stats) => {
            metric.avg = finite(stats.avg);
            metric.min = finite(stats.min);
            metric.max = finite(stats.max);
            metric.p1 = percentile(&stats.percentiles, 1);
            metric.p5 = percentile(&stats.percentiles, 5);
            metric.p10 = percentile(&stats.percentiles, 10);
            metric.p25 = percentile(&stats.percentiles, 25);
            metric.p50 = percentile(&stats.percentiles, 50);
            metric.p75 = percentile(&stats.percentiles, 75);
            metric.p90 = percentile(&stats.percentiles, 90);
            metric.p95 = percentile(&stats.percentiles, 95);
            metric.p99 = percentile(&stats.percentiles, 99);
            metric.std = stats.std.filter(|value| value.is_finite());
            metric.count = Some(stats.count as u64);
            metric.sum = finite(stats.sum).map(MetricSum::Float);
        }
        MetricResultData::SweepCurve(stats) => {
            metric.avg = finite(stats.avg);
            metric.min = finite(stats.min);
            metric.max = finite(stats.max);
            metric.p1 = percentile(&stats.percentiles, 1);
            metric.p5 = percentile(&stats.percentiles, 5);
            metric.p10 = percentile(&stats.percentiles, 10);
            metric.p25 = percentile(&stats.percentiles, 25);
            metric.p50 = percentile(&stats.percentiles, 50);
            metric.p75 = percentile(&stats.percentiles, 75);
            metric.p90 = percentile(&stats.percentiles, 90);
            metric.p95 = percentile(&stats.percentiles, 95);
            metric.p99 = percentile(&stats.percentiles, 99);
            metric.std = stats.std.filter(|value| value.is_finite());
        }
    }
    metric
}

/// The `metrics_snapshot` map (catalog tag → display-unit average) of a
/// `live_metrics` table, so both events always agree.
#[must_use]
pub fn snapshot_metrics(metrics: &[LiveMetricV2]) -> BTreeMap<String, Option<f64>> {
    metrics
        .iter()
        .map(|metric| (metric.tag.clone(), metric.avg))
        .collect()
}

// ---------------------------------------------------------------------------
// Worker status
// ---------------------------------------------------------------------------

/// Worker health cadence: the oracle's `Environment.WORKER.HEALTH_CHECK_INTERVAL`
/// default.
pub const WORKER_HEALTH_INTERVAL_NS: i64 = 2_000_000_000;
/// `Environment.WORKER.ERROR_RECOVERY_TIME` default.
const ERROR_RECOVERY_TIME_NS: i64 = 3_000_000_000;

/// `AIPERF_WORKER_HIGH_LOAD_CPU_USAGE`.
///
/// @env type: f64 (50..=100)
/// @env default: const
/// @env description: CPU usage percentage above which an execution unit is classified HIGH_LOAD and a warning says AIPerf results may be inaccurate (Python AIPerf's `Environment.WORKER.HIGH_LOAD_CPU_USAGE`). Read once per process; a malformed or out-of-range value fails controller and worker-group startup.
pub const WORKER_HIGH_LOAD_CPU_USAGE_ENV: &str = "AIPERF_WORKER_HIGH_LOAD_CPU_USAGE";
const DEFAULT_WORKER_HIGH_LOAD_CPU_USAGE: f64 = 85.0;

/// `AIPERF_WORKER_HIGH_LOAD_RECOVERY_TIME`.
///
/// @env type: f64 (0.1..=1000)
/// @env default: const
/// @env description: Seconds an execution unit stays HIGH_LOAD after its CPU usage drops (Python AIPerf's `Environment.WORKER.HIGH_LOAD_RECOVERY_TIME`). Read once per process; a malformed or out-of-range value fails controller and worker-group startup.
pub const WORKER_HIGH_LOAD_RECOVERY_TIME_ENV: &str = "AIPERF_WORKER_HIGH_LOAD_RECOVERY_TIME";
const DEFAULT_WORKER_HIGH_LOAD_RECOVERY_TIME_SECONDS: f64 = 5.0;

/// The HIGH_LOAD classification settings: the oracle's
/// `Environment.WORKER.HIGH_LOAD_CPU_USAGE` / `HIGH_LOAD_RECOVERY_TIME`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct WorkerLoadSettings {
    high_load_cpu_usage: f64,
    high_load_recovery_time_ns: i64,
}

impl Default for WorkerLoadSettings {
    fn default() -> Self {
        Self {
            high_load_cpu_usage: DEFAULT_WORKER_HIGH_LOAD_CPU_USAGE,
            high_load_recovery_time_ns: (DEFAULT_WORKER_HIGH_LOAD_RECOVERY_TIME_SECONDS
                * NANOS_PER_SECOND)
                .round() as i64,
        }
    }
}

fn read_worker_load_float(
    var: &'static str,
    default: f64,
    minimum: f64,
    maximum: f64,
    expected: &'static str,
) -> Result<f64, aiperf_core::env::EnvError> {
    let Some(raw) = aiperf_core::env::read_raw(var)? else {
        return Ok(default);
    };
    aiperf_core::env::parse_oracle_float(&raw)
        .filter(|value| value.is_finite() && (minimum..=maximum).contains(value))
        .ok_or_else(|| aiperf_core::env::EnvError::new(var, format!("must be {expected}")))
}

impl WorkerLoadSettings {
    fn from_env() -> Result<Self, aiperf_core::env::EnvError> {
        Ok(Self {
            high_load_cpu_usage: read_worker_load_float(
                WORKER_HIGH_LOAD_CPU_USAGE_ENV,
                DEFAULT_WORKER_HIGH_LOAD_CPU_USAGE,
                50.0,
                100.0,
                "a CPU percentage in 50..=100",
            )?,
            high_load_recovery_time_ns: (read_worker_load_float(
                WORKER_HIGH_LOAD_RECOVERY_TIME_ENV,
                DEFAULT_WORKER_HIGH_LOAD_RECOVERY_TIME_SECONDS,
                0.1,
                1000.0,
                "a number of seconds in 0.1..=1000",
            )? * NANOS_PER_SECOND)
                .round() as i64,
        })
    }
}

/// Validate the HIGH_LOAD environment at role startup so a bad override fails
/// the run by name instead of being ignored.
///
/// # Errors
///
/// An [`aiperf_core::env::EnvError`] naming the offending variable.
pub fn validate_worker_load_env() -> Result<(), aiperf_core::env::EnvError> {
    WorkerLoadSettings::from_env().map(|_| ())
}

/// The process's HIGH_LOAD settings, read once. A value that fails validation
/// falls back to the default here (startup validation is where it fails
/// closed), so a late reader never panics.
fn worker_load_settings() -> WorkerLoadSettings {
    static SETTINGS: std::sync::OnceLock<WorkerLoadSettings> = std::sync::OnceLock::new();
    *SETTINGS.get_or_init(|| WorkerLoadSettings::from_env().unwrap_or_default())
}
/// `Environment.WORKER.STALE_TIME` default.
const STALE_TIME_NS: i64 = 10_000_000_000;

/// Task counters of one execution unit, following the oracle
/// `WorkerTaskStats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerTaskCounters {
    /// Requests issued to the unit.
    pub total: u64,
    /// Requests that returned without error.
    pub completed: u64,
    /// Requests that returned an error or were cancelled.
    pub failed: u64,
}

impl WorkerTaskCounters {
    /// Counters of one phase's scheduler statistics. Native `requests_completed`
    /// includes errored returns, which the oracle counts as failed tasks;
    /// cancelled requests are failed tasks too.
    #[must_use]
    pub fn of_phase(stats: &PhaseStats) -> Self {
        let sent = stats.final_requests_sent.unwrap_or(stats.requests_sent);
        let completed = stats
            .final_requests_completed
            .unwrap_or(stats.requests_completed);
        let errors = stats.final_request_errors.unwrap_or(stats.request_errors);
        let cancelled = stats
            .final_requests_cancelled
            .unwrap_or(stats.requests_cancelled);
        Self {
            total: sent,
            completed: completed.saturating_sub(errors),
            failed: errors.saturating_add(cancelled),
        }
    }

    /// Sum two counters.
    #[must_use]
    pub fn merged(self, other: Self) -> Self {
        Self {
            total: self.total.saturating_add(other.total),
            completed: self.completed.saturating_add(other.completed),
            failed: self.failed.saturating_add(other.failed),
        }
    }

    fn in_progress(self) -> u64 {
        self.total
            .saturating_sub(self.completed)
            .saturating_sub(self.failed)
    }
}

/// One execution unit's oracle status state machine.
#[derive(Clone, Debug)]
pub struct WorkerStatusTracker {
    worker_id: String,
    tasks: WorkerTaskCounters,
    status: WorkerHealthV2,
    last_update_ns: Option<i64>,
    last_error_ns: Option<i64>,
    last_high_load_ns: Option<i64>,
    health: ProcessHealth,
}

impl WorkerStatusTracker {
    /// A tracker in the oracle's initial `IDLE` state.
    #[must_use]
    pub fn new(worker_id: impl Into<String>) -> Self {
        Self {
            worker_id: worker_id.into(),
            tasks: WorkerTaskCounters::default(),
            status: WorkerHealthV2::Idle,
            last_update_ns: None,
            last_error_ns: None,
            last_high_load_ns: None,
            health: ProcessHealth::default(),
        }
    }

    /// `update_worker_status`: classify one health observation at `now_ns`.
    /// A missing CPU sample never classifies as high load.
    pub fn update(&mut self, tasks: WorkerTaskCounters, health: ProcessHealth, now_ns: i64) {
        self.last_update_ns = Some(now_ns);
        let load = worker_load_settings();
        let since = |instant: Option<i64>| now_ns - instant.unwrap_or(0);
        self.status = if tasks.failed > self.tasks.failed {
            self.last_error_ns = Some(now_ns);
            WorkerHealthV2::Error
        } else if since(self.last_error_ns) < ERROR_RECOVERY_TIME_NS {
            WorkerHealthV2::Error
        } else if health
            .cpu_percent
            .is_some_and(|cpu| cpu > load.high_load_cpu_usage)
        {
            self.last_high_load_ns = Some(now_ns);
            if let Some(cpu) = health.cpu_percent {
                tracing::warn!(
                    worker_id = %self.worker_id,
                    cpu_percent = cpu.round(),
                    "CPU usage is high; AIPerf results may be inaccurate"
                );
            }
            WorkerHealthV2::HighLoad
        } else if since(self.last_high_load_ns) < load.high_load_recovery_time_ns {
            WorkerHealthV2::HighLoad
        } else if tasks.total == 0 || tasks.in_progress() == 0 {
            WorkerHealthV2::Idle
        } else {
            WorkerHealthV2::Healthy
        };
        self.tasks = tasks;
        self.health = health;
    }

    /// `mark_stale_workers`: a unit whose last update is older than the
    /// stale time becomes `STALE`.
    pub fn mark_stale(&mut self, now_ns: i64) {
        if let Some(last) = self.last_update_ns
            && last != 0
            && now_ns - last > STALE_TIME_NS
        {
            self.status = WorkerHealthV2::Stale;
        }
    }

    /// Mark the unit stale regardless of the oracle stale time, for a
    /// producer with its own (shorter) liveness horizon.
    pub fn force_stale(&mut self) {
        self.status = WorkerHealthV2::Stale;
    }

    /// The wire entry for this unit.
    #[must_use]
    pub fn entry(&self) -> WorkerStatusEntryV2 {
        WorkerStatusEntryV2 {
            worker_id: self.worker_id.clone(),
            status: self.status,
            tasks_total: self.tasks.total,
            tasks_completed: self.tasks.completed,
            tasks_failed: self.tasks.failed,
            cpu_percent: self.health.cpu_percent,
            rss_bytes: self.health.rss_bytes,
            read_chars: self.health.read_chars,
            write_chars: self.health.write_chars,
        }
    }
}

/// One process or thread health sample. Every field is absent where it was
/// not (or could not be) sampled.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProcessHealth {
    /// CPU utilization since the previous sample, in percent of one core.
    pub cpu_percent: Option<f64>,
    /// Resident set size in bytes (process-wide; absent for a thread).
    pub rss_bytes: Option<u64>,
    /// Cumulative bytes read through `read`-family syscalls.
    pub read_chars: Option<u64>,
    /// Cumulative bytes written through `write`-family syscalls.
    pub write_chars: Option<u64>,
}

/// What one [`ProcSampler`] observes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProcTarget {
    /// The current process (`/proc/self`).
    CurrentProcess,
    /// One thread of the current process (`/proc/self/task/<tid>`).
    CurrentProcessThread(i64),
}

/// Bounded, no-follow Linux `/proc` sampler for one process or thread.
///
/// The first sample establishes the CPU baseline and reports no CPU value,
/// mirroring `psutil.Process.cpu_percent()`'s discarded first call in the
/// oracle's process-health mixin. On non-Linux platforms, or when a read
/// fails, every field is absent.
#[derive(Debug)]
pub struct ProcSampler {
    target: ProcTarget,
    previous: Option<(u64, i64)>,
}

impl ProcSampler {
    /// A sampler with no CPU baseline yet.
    #[must_use]
    pub fn new(target: ProcTarget) -> Self {
        Self {
            target,
            previous: None,
        }
    }

    /// Sample at the monotonic instant `now_ns`.
    pub fn sample(&mut self, now_ns: i64) -> ProcessHealth {
        sample_proc(&self.target, now_ns, &mut self.previous)
    }
}

#[cfg(target_os = "linux")]
fn sample_proc(
    target: &ProcTarget,
    now_ns: i64,
    previous: &mut Option<(u64, i64)>,
) -> ProcessHealth {
    let base = match target {
        ProcTarget::CurrentProcess => "/proc/self".to_owned(),
        ProcTarget::CurrentProcessThread(tid) => format!("/proc/self/task/{tid}"),
    };
    let cpu_ticks =
        read_proc_file(&format!("{base}/stat")).and_then(|stat| parse_stat_cpu_ticks(&stat));
    let clock_ticks_per_second = clock_ticks_per_second();
    let cpu_percent = match (cpu_ticks, clock_ticks_per_second) {
        (Some(ticks), Some(hz)) => {
            let percent = previous.and_then(|(previous_ticks, previous_ns)| {
                let elapsed_sec = (now_ns - previous_ns) as f64 / NANOS_PER_SECOND;
                (elapsed_sec > 0.0)
                    .then(|| ticks.saturating_sub(previous_ticks) as f64 / hz / elapsed_sec * 100.0)
            });
            *previous = Some((ticks, now_ns));
            percent.filter(|percent| percent.is_finite())
        }
        _ => None,
    };
    let rss_bytes = match target {
        ProcTarget::CurrentProcess => read_proc_file(&format!("{base}/statm"))
            .and_then(|statm| parse_statm_rss_pages(&statm))
            .zip(page_size())
            .map(|(pages, page)| pages.saturating_mul(page)),
        // Memory is process-wide; one thread's share is not attributable.
        ProcTarget::CurrentProcessThread(_) => None,
    };
    let io = read_proc_file(&format!("{base}/io"));
    ProcessHealth {
        cpu_percent,
        rss_bytes,
        read_chars: io.as_deref().and_then(|io| parse_io_field(io, "rchar")),
        write_chars: io.as_deref().and_then(|io| parse_io_field(io, "wchar")),
    }
}

#[cfg(not(target_os = "linux"))]
fn sample_proc(_: &ProcTarget, _: i64, _: &mut Option<(u64, i64)>) -> ProcessHealth {
    ProcessHealth::default()
}

/// Upper bound on one `/proc` file read; `stat`, `statm`, and `io` are all
/// well under 1 KiB.
#[cfg(target_os = "linux")]
const PROC_READ_LIMIT: u64 = 4096;

#[cfg(target_os = "linux")]
fn read_proc_file(path: &str) -> Option<String> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .ok()?;
    let mut contents = String::new();
    file.take(PROC_READ_LIMIT)
        .read_to_string(&mut contents)
        .ok()?;
    Some(contents)
}

#[cfg(target_os = "linux")]
fn clock_ticks_per_second() -> Option<f64> {
    // SAFETY: `sysconf` has no memory-safety preconditions.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    (ticks > 0).then_some(ticks as f64)
}

#[cfg(target_os = "linux")]
fn page_size() -> Option<u64> {
    // SAFETY: `sysconf` has no memory-safety preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(size).ok().filter(|size| *size > 0)
}

/// `utime + stime` (fields 14 and 15) of `/proc/<pid>/stat`. The command name
/// (field 2) may contain spaces and parentheses, so fields are counted after
/// its last `)`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_stat_cpu_ticks(stat: &str) -> Option<u64> {
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_ascii_whitespace();
    // `after_comm` starts at field 3 (state); utime is field 14.
    let utime: u64 = fields.nth(11)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    Some(utime.saturating_add(stime))
}

/// Resident pages (field 2) of `/proc/<pid>/statm`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_statm_rss_pages(statm: &str) -> Option<u64> {
    statm.split_ascii_whitespace().nth(1)?.parse().ok()
}

/// One `name: value` counter of `/proc/<pid>/io`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_io_field(io: &str, name: &str) -> Option<u64> {
    io.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        (key.trim() == name).then(|| value.trim().parse().ok())?
    })
}

/// The kernel thread id of the calling thread, for a later
/// [`ProcTarget::CurrentProcessThread`] sampler. `None` off Linux.
#[must_use]
// `c_long` is `i64` on 64-bit Linux but narrower on some targets, so the
// widening conversion is only "useless" on some platforms.
#[allow(clippy::useless_conversion)]
pub fn current_thread_id() -> Option<i64> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `SYS_gettid` takes no arguments and cannot fail.
        //
        // Deliberately the raw syscall rather than `libc::gettid`: that wrapper
        // was only added in glibc 2.30, so calling it makes the binary require
        // a newer glibc than the `manylinux_2_28` wheel tag advertises and the
        // link fails outright there with `undefined symbol: gettid`. The
        // syscall itself has existed since Linux 2.6.24 and reaches glibc
        // through `syscall`, exported since 2.2.5.
        Some(i64::from(unsafe { libc::syscall(libc::SYS_gettid) }))
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

// ---------------------------------------------------------------------------
// Retained-memory inventory bridge
// ---------------------------------------------------------------------------

/// Engine-side publisher for the graph runtime's retained-memory census: one
/// `memory_inventory` event per publication point over the shared protocol-v2
/// event stream (the child→parent transport under `--execute-v2`), plus the
/// untruncated census as an atomic artifact. Exactly two publications per run
/// (admission, final) — never per dispatch and never on a hot-path cadence.
///
/// Publication is best-effort diagnostics: failures are logged, never
/// propagated into the benchmark.
pub struct LiveMemoryInventoryBridge {
    events: EventWriterHandle,
    sequencer: Arc<Sequencer>,
    benchmark_id: String,
    clock: Rc<dyn Clock>,
    timeline: LiveTimeline,
    artifact_dir: PathBuf,
    revision: Cell<u64>,
    /// This session's validated native-parent anchor, or `None` when it carried
    /// none or the one it carried was refused. `None` is not an error: the
    /// census then falls back to the current process and publishes no
    /// owned-tree row.
    owned_tree: Option<ProcessMemoryScope>,
    /// This worker-group session's distributed carrier, when one is installed.
    /// Fitted censuses are offered to it independently of the local event
    /// stream; `None` keeps publication local-only.
    live_sink: Option<Arc<dyn DistributedWorkerGroupLiveSink>>,
}

/// Constructor inputs for [`LiveMemoryInventoryBridge`]: the shared event
/// writer identity, the run's clock and UTC anchor, the artifact root, and
/// the optional residency anchor and distributed carrier.
pub struct LiveMemoryInventoryBridgeConfig {
    /// The direct engine's single stdout writer thread handle.
    pub events: EventWriterHandle,
    /// The one per-process sequence counter shared by every stdout event.
    pub sequencer: Arc<Sequencer>,
    /// Stable benchmark identity used by accounting and artifact naming.
    pub benchmark_id: String,
    /// The run's clock; the bridge is only constructed on a wall-clock run.
    pub clock: Rc<dyn Clock>,
    /// The run's UTC anchor, converting monotonic readings to Unix epoch
    /// nanoseconds so no stamp carries monotonic or virtual ticks.
    pub run_utc_anchor: UtcMonotonicAnchor,
    /// Artifact root for the untruncated census documents.
    pub artifact_dir: PathBuf,
    /// The session's validated owned-tree anchor, already admitted by
    /// [`ProcessMemoryScope::owned_tree_rooted_at`], or `None` — the census
    /// then falls back to the current process and publishes no owned-tree row.
    pub owned_tree: Option<ProcessMemoryScope>,
    /// This worker-group session's distributed carrier, when one is
    /// installed; `None` keeps publication local-only.
    pub live_sink: Option<Arc<dyn DistributedWorkerGroupLiveSink>>,
}

impl LiveMemoryInventoryBridge {
    /// Bind the bridge to the run's shared event writer and process-wide
    /// sequencer.
    ///
    /// The caller constructs the bridge only on a wall-clock run: the
    /// timeline anchor converts the run's monotonic clock readings to Unix
    /// epoch nanoseconds, so `observed_at_ns`/`sampled_at_unix_ns` never
    /// carry monotonic or virtual ticks labelled as Unix time.
    #[must_use]
    pub fn new(config: LiveMemoryInventoryBridgeConfig) -> Self {
        Self {
            events: config.events,
            sequencer: config.sequencer,
            benchmark_id: config.benchmark_id,
            clock: config.clock,
            timeline: LiveTimeline::new(Some(config.run_utc_anchor)),
            artifact_dir: config.artifact_dir,
            revision: Cell::new(0),
            owned_tree: config.owned_tree,
            live_sink: config.live_sink,
        }
    }
}

impl MemoryInventorySink for LiveMemoryInventoryBridge {
    fn publish(&self, point: MemoryInventoryPointV2, census: MemoryInventoryCensus) {
        let point_label = match point {
            MemoryInventoryPointV2::Admission => "admission",
            MemoryInventoryPointV2::Final => "final",
            MemoryInventoryPointV2::OnDemand => "on_demand",
        };
        // Sample every residency scope first and take the publication instant
        // last, so no stamp is later than the frame's `observed_at_ns`. The
        // stamps bracket honestly rather than claiming one instant: the
        // retained census completed before this call, while each residency
        // row carries its own read's instant.
        //
        // The census owner's own process, honestly scoped: this is the engine
        // process only, never the run's tree.
        let (engine_process, engine_read_failed) = match ProcessMemorySnapshot::read_current() {
            Ok(snapshot) => (Some(ProcessMemoryAvailability::Sampled { snapshot }), false),
            Err(error) => (
                Some(ProcessMemoryAvailability::ReadFailed {
                    reason: bounded_io_reason(&error),
                }),
                true,
            ),
        };
        // The owned tree, only when this session was handed a validated anchor.
        // A missing or refused anchor is an explicit absence: the census falls
        // back to the current process and publishes no tree row, because an
        // engine-process number must never stand in for the tree.
        let (owned_tree_row, owned_tree_note) = match self.owned_tree {
            Some(ProcessMemoryScope::OwnedTree {
                root_pid,
                root_start_ticks,
            }) => {
                let sampled_at_ns = self.timeline.wall_ns(self.clock.now_ns());
                let (process, note) = match ScopedMemorySample::read(ProcessMemoryScope::OwnedTree {
                    root_pid,
                    root_start_ticks,
                }) {
                    Ok(sample) => (
                        Some(ProcessMemoryAvailability::SampledOwnedTree { sample }),
                        format!(
                            "owned tree rooted at the anchored root (pid {root_pid}); covers this session's local process tree only"
                        ),
                    ),
                    Err(error) => (
                        Some(ProcessMemoryAvailability::ReadFailed {
                            reason: bounded_io_reason(&error),
                        }),
                        "owned-tree residency unavailable: the anchored read failed; residency covers the current engine process only"
                            .to_owned(),
                    ),
                };
                (
                    Some(MemorySnapshotDiagnostic {
                        scope: MemorySnapshotScope::OwnedTree {
                            pid: root_pid,
                            start_ticks: root_start_ticks,
                        },
                        sampled_at_unix_ns: sampled_at_ns,
                        // Residency-only: a tree-wide retained total would be an
                        // aggregate of independent per-scope censuses, never one
                        // footprint, so this row carries none.
                        footprint: None,
                        process,
                        omitted_components: 0,
                    }),
                    note,
                )
            }
            // No anchor, or a scope that cannot anchor a tree.
            _ => (
                None,
                "owned-tree residency unavailable: no validated native-parent anchor for this session; residency covers the current engine process only"
                    .to_owned(),
            ),
        };
        let observed_at_ns = self.timeline.wall_ns(self.clock.now_ns());
        let mut scopes = Vec::with_capacity(2 + census.workers.len());
        // The root retained census keeps the engine process's own residency: the
        // census is measured in that process, so this is the tightest available
        // pairing. Its retained total is the frame's only one.
        scopes.push(MemorySnapshotDiagnostic {
            scope: MemorySnapshotScope::Root,
            sampled_at_unix_ns: observed_at_ns,
            footprint: Some(census.root),
            process: engine_process,
            omitted_components: 0,
        });
        // The tree row sits directly after the root row: `fit_to_frame` drops
        // trailing scopes, so this position is dropped last among the non-root
        // rows. Only the root row is frame-guaranteed.
        if let Some(row) = owned_tree_row {
            scopes.push(row);
        }
        for entry in census.workers {
            // A worker that missed its census budget is named in the
            // coverage's unavailable list; it contributes no empty scope.
            let Ok(footprint) = entry.result else {
                continue;
            };
            scopes.push(MemorySnapshotDiagnostic {
                scope: MemorySnapshotScope::Worker {
                    worker_id: entry.worker_id,
                },
                sampled_at_unix_ns: observed_at_ns,
                footprint: Some(footprint),
                process: None,
                omitted_components: 0,
            });
        }
        let mut coverage = census.coverage;
        let mut residency_note = owned_tree_note;
        if engine_read_failed {
            // The fallback the note names is itself unavailable; say so rather
            // than promising a current-process figure that is absent.
            residency_note.push_str("; the current-process read also failed");
        }
        // A producer's coverage note rides along; the residency scoping is
        // appended, never overwritten.
        coverage.residency_note = Some(match coverage.residency_note.take() {
            Some(producer) => format!("{producer}; {residency_note}"),
            None => residency_note,
        });
        let revision = self.revision.get();
        self.revision.set(revision.saturating_add(1));
        let mut event = MemoryInventoryV2 {
            protocol_version: 2,
            event: RunEventKindV2::MemoryInventory,
            sequence: 0, // stamped by the shared sequencer at enqueue
            benchmark_id: self.benchmark_id.clone(),
            worker_group_id: None,
            revision,
            observed_at_ns,
            point,
            coverage,
            scopes,
            omitted_scopes: 0,
        };
        // The artifact always carries the untruncated census; only the
        // transport frame is clipped to its byte budget.
        match encode_memory_inventory_artifact(&event) {
            Ok(bytes) => {
                // On-demand publications repeat within a run, so each keeps
                // its own revision-stamped artifact; admission/final are
                // exactly-once points.
                let path = self.artifact_dir.join(match point {
                    MemoryInventoryPointV2::OnDemand => {
                        format!("memory_inventory_on_demand_{revision}.json")
                    }
                    MemoryInventoryPointV2::Admission | MemoryInventoryPointV2::Final => {
                        format!("memory_inventory_{point_label}.json")
                    }
                });
                if let Err(error) = write_memory_artifact(&path, &bytes) {
                    tracing::warn!(
                        error = %bounded_io_reason(&error),
                        point = point_label,
                        "memory inventory artifact write failed"
                    );
                }
            }
            Err(error) => {
                tracing::warn!(
                    point = point_label,
                    "memory inventory census serialization failed: {error}"
                );
            }
        }
        if event.fit_to_frame() {
            // The distributed carrier is offered the fitted census
            // independently of the local enqueue outcome: the controller
            // plane and the local event stream are separate paths, and an
            // irreducible frame is never offered.
            if let Some(sink) = &self.live_sink {
                sink.offer_memory_inventory(event.clone());
            }
            let outcome = self
                .events
                .enqueue_reliable_with(&self.sequencer, move |sequence| {
                    let mut event = event;
                    event.sequence = sequence;
                    RunEventV2::MemoryInventory(event)
                });
            if let Err(outcome) = outcome {
                tracing::warn!(
                    point = point_label,
                    "memory inventory event publication failed: {outcome:?}"
                );
            }
        } else {
            // The frame cannot fit even fully clipped: skip transport rather
            // than poison the writer; the untruncated census is in the
            // artifact written above.
            tracing::warn!(
                point = point_label,
                "memory inventory frame irreducibly oversized; transport publication skipped"
            );
        }
    }
}

/// Encode a full census artifact, not a transport frame. Its stable identity is
/// the benchmark, worker group, revision and point; it has no transport sequence
/// because that value is assigned only when the clipped frame is enqueued.
fn encode_memory_inventory_artifact(event: &MemoryInventoryV2) -> serde_json::Result<Vec<u8>> {
    #[derive(serde::Serialize)]
    struct Artifact<'a> {
        artifact_version: u32,
        protocol_version: u32,
        event: RunEventKindV2,
        benchmark_id: &'a str,
        worker_group_id: Option<u32>,
        revision: u64,
        observed_at_ns: i64,
        point: MemoryInventoryPointV2,
        coverage: &'a aiperf_core::protocol::runner_v2::event::MemoryInventoryCoverageV2,
        scopes: &'a [MemorySnapshotDiagnostic],
    }

    serde_json::to_vec_pretty(&Artifact {
        artifact_version: 1,
        protocol_version: event.protocol_version,
        event: event.event,
        benchmark_id: &event.benchmark_id,
        worker_group_id: event.worker_group_id,
        revision: event.revision,
        observed_at_ns: event.observed_at_ns,
        point: event.point,
        coverage: &event.coverage,
        scopes: &event.scopes,
    })
}

/// One bounded, redaction-safe I/O failure string for diagnostics.
fn bounded_io_reason(error: &std::io::Error) -> String {
    error.to_string().chars().take(200).collect()
}

/// Write one census artifact atomically: a unique same-directory temporary
/// file created exclusively (`create_new` + no-follow + owner-only mode), so
/// a pre-existing or planted path is refused rather than truncated or
/// followed; fully written and synced; then renamed over the target and the
/// directory entry synced. The temporary file is removed if any step fails.
fn write_memory_artifact(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static TEMP_COUNTER: AtomicU32 = AtomicU32::new(0);

    let invalid =
        |message: &'static str| std::io::Error::new(std::io::ErrorKind::InvalidInput, message);
    let Some(parent) = path.parent() else {
        return Err(invalid("artifact path has no parent"));
    };
    let Some(name) = path.file_name() else {
        return Err(invalid("artifact path has no file name"));
    };
    let name = name.to_string_lossy();
    let mut attempt = 0_u32;
    let (temporary, mut file) = loop {
        if attempt >= 16 {
            return Err(invalid("no unique artifact temporary name available"));
        }
        let temporary = parent.join(format!(
            ".{name}.{}.{}.tmp",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        match create_artifact_tmp(&temporary) {
            Ok(file) => break (temporary, file),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
            Err(error) => return Err(error),
        }
    };
    let write_result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = write_result.and_then(|()| {
        std::fs::rename(&temporary, path)?;
        // Persist the rename itself, matching the eval artifact writer.
        std::fs::File::open(parent)?.sync_all()
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Create one artifact temporary file: exclusive, no-follow, owner-only.
#[cfg(unix)]
fn create_artifact_tmp(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(path)
}

/// Create one artifact temporary file (non-Unix fallback).
#[cfg(not(unix))]
fn create_artifact_tmp(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
}

// Gated on the fixture feature rather than `test` alone: a dependency's
// `#[cfg(test)]` items are not visible outside its own test build, and
// downstream crates' tests need `successful_test_ingest`.
#[cfg(any(test, feature = "test-util"))]
use crate::capture::live_summary_inputs as success_fixture;
#[cfg(any(test, feature = "test-util"))]
pub use success_fixture::successful_test_ingest;

#[cfg(test)]
mod tests;
