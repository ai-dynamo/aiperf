// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pure protocol-v2 reducer.
//!
//! Folds validated [`RunEventV2`] observations into one [`RunView`]. The
//! reducer owns no clock, no channel, and no I/O: the caller supplies each
//! validated event and, when it has one, an explicit host clock sample. Every
//! derived value it publishes is either the producer's own observation or a
//! bounded, deterministic presentation fact.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use aiperf_core::protocol::runner_v2::MetricSum;
use aiperf_core::protocol::runner_v2::event::{
    GpuTelemetryV2, LiveMetricV2, LiveMetricsV2, MetricsSnapshotV2, PhaseCompletionReasonV2,
    PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressV2, PhaseStateV2, RunEventV2, SnapshotScopeV2,
    WorkerStatusV2,
};

use crate::live_view::bounds::{MAX_SERIES_POINTS, SERIES_WINDOW_SECONDS};
use crate::live_view::error::LiveViewError;
use crate::live_view::identity::LiveIdentity;
use crate::live_view::value::{DecimalI64, DecimalU64, finite_observation};
use crate::live_view::view::{
    GpuMetricRow, GpuRow, MetricRow, MetricScope, MetricsCoverage, PhaseCompletionReason,
    PhaseKind, PhaseRow, PhaseState, PhaseStats, RecordsRow, RunView, Series, SeriesPoint,
    SeriesValues, TerminalState, WorkerHealth, WorkerRow,
};

/// Default bucket width: the retention window divided by the point budget.
const DEFAULT_BUCKET_NS: i64 = (SERIES_WINDOW_SECONDS * 1_000_000_000) / MAX_SERIES_POINTS as i64;

/// Folds protocol-v2 observations into one run view.
pub struct Reducer {
    view: RunView,
    bucket_ns: i64,
    max_points: usize,
    window_ns: i64,
}

impl Reducer {
    /// A reducer for `identity` with the contract's default series bounds.
    #[must_use]
    pub fn new(identity: LiveIdentity) -> Self {
        Self {
            view: RunView::new(identity),
            bucket_ns: DEFAULT_BUCKET_NS,
            max_points: MAX_SERIES_POINTS,
            window_ns: SERIES_WINDOW_SECONDS * 1_000_000_000,
        }
    }

    /// The current view.
    #[must_use]
    pub fn view(&self) -> &RunView {
        &self.view
    }

    /// The current view, mutably. A projection that must stamp a fact the
    /// observation vocabulary cannot express edits the folded view in place.
    #[must_use]
    pub fn view_mut(&mut self) -> &mut RunView {
        &mut self.view
    }

    /// The projection revision (the browser's cursor).
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.view.revision.get()
    }

    /// Records an explicit host clock sample for display derivations.
    ///
    /// The reducer never reads ambient wall time; a caller that wants elapsed
    /// display facts supplies its own clock reading here.
    pub fn note_host_clock(&mut self, host_clock_ns: i64) {
        self.view.run.host_clock_ns = Some(DecimalI64(host_clock_ns));
    }

    /// Marks the run's host-validated outcome.
    ///
    /// Called by the owning host after it has verified the terminal against
    /// the process outcome; the view never claims a verified finish from a
    /// received terminal alone.
    pub fn finalize(&mut self, success: bool) {
        self.view.run.terminal = TerminalState::Finalized { success };
        // The host verified that execution ended, not that every record arrived.
        // Do not invent a processing end timestamp or a completeness receipt.
        self.view.records.active = false;
        self.bump();
    }

    /// Applies one validated observation.
    ///
    /// # Errors
    ///
    /// - [`LiveViewError::Unrepresentable`] when a phase's name or kind
    ///   contradicts an already-observed phase identity.
    ///
    /// Keyed sections have no row-count refusal. Snapshot/diff wire budgets
    /// are enforced by the projection and framing layer, not this reducer.
    pub fn apply(&mut self, event: &RunEventV2) -> Result<(), LiveViewError> {
        match event {
            RunEventV2::RunStarted(started) => {
                self.view.run.benchmark_id = Some(started.benchmark_id.clone());
                self.view.run.started_at_ns = Some(DecimalI64(started.started_at_ns));
            }
            RunEventV2::PhaseState(state) => self.apply_phase_state(state)?,
            RunEventV2::PhaseProgress(progress) => self.apply_phase_progress(progress)?,
            RunEventV2::LiveMetrics(metrics) => self.apply_live_metrics(metrics),
            RunEventV2::MetricsSnapshot(snapshot) => self.apply_metrics_snapshot(snapshot),
            RunEventV2::WorkerStatus(workers) => self.apply_worker_status(workers),
            RunEventV2::GpuTelemetry(gpus) => self.apply_gpu_telemetry(gpus),
            RunEventV2::RunTerminal(terminal) => {
                // A finalized run is not downgraded by a late terminal render
                // (the reader's bounded flush can report the outcome to the
                // parent before a starved drainer reaches this task).
                if !matches!(self.view.run.terminal, TerminalState::Finalized { .. }) {
                    self.view.run.terminal = TerminalState::Received {
                        observed_at_ns: self.view.run.host_clock_ns,
                    };
                }
                self.view.run.benchmark_id = terminal
                    .benchmark_id
                    .clone()
                    .or_else(|| self.view.run.benchmark_id.clone());
            }
            // Adaptive windows, console summaries, control results, and memory
            // inventories are not part of this projection; ignoring them is a
            // scope decision, not a loss of observed run facts.
            RunEventV2::AdaptiveWindow(_)
            | RunEventV2::ConsoleSummary(_)
            | RunEventV2::ControlResult(_)
            | RunEventV2::MemoryInventory(_) => {}
        }
        // The cursor is the HIGHEST folded sequence: a task resumed after a
        // timed-out flush can fold an old event after the terminal one, and
        // that must never lower the coverage high-water mark.
        let sequence = DecimalU64(event.sequence());
        let coverage = &mut self.view.coverage;
        if coverage.last_sequence.is_none_or(|last| sequence > last) {
            coverage.last_sequence = Some(sequence);
        }
        self.bump();
        Ok(())
    }

    /// Marks the projection as having lost observations.
    pub fn mark_lossy(&mut self) {
        self.view.coverage.lossy = true;
    }

    /// Re-seeds the projection after an upstream reset, keeping the subject
    /// identity and starting a new incarnation.
    pub fn reseed(&mut self, identity: LiveIdentity) {
        let resets = self.view.coverage.upstream_resets.saturating_add(1);
        self.view = RunView::new(identity);
        self.view.coverage.upstream_resets = resets;
        self.view.coverage.lossy = true;
    }

    fn bump(&mut self) {
        self.view.revision = DecimalU64(self.view.revision.get().saturating_add(1));
    }

    fn apply_phase_state(&mut self, state: &PhaseStateV2) -> Result<(), LiveViewError> {
        let kind = phase_kind(state.phase_kind);
        let key = state.phase_index.to_string();
        let row = match self.view.phases.get_mut(&key) {
            Some(existing) => {
                if existing.name != state.phase_name || existing.kind != kind {
                    return Err(LiveViewError::Unrepresentable {
                        detail: format!(
                            "phase {} identity changed from {} ({:?}) to {} ({kind:?})",
                            state.phase_index, existing.name, existing.kind, state.phase_name
                        ),
                    });
                }
                existing
            }
            None => self.view.phases.entry(key).or_insert_with(|| PhaseRow {
                index: state.phase_index,
                name: state.phase_name.clone(),
                kind,
                state: PhaseState::Created,
                completion_reason: None,
                stats: PhaseStats::default(),
            }),
        };
        // A terminal phase is never reopened by a later lifecycle transition.
        if row.state == PhaseState::Complete {
            return Ok(());
        }
        row.state = phase_state(state.state);
        row.completion_reason = state.completion_reason.map(completion_reason);
        Ok(())
    }

    fn apply_phase_progress(&mut self, progress: &PhaseProgressV2) -> Result<(), LiveViewError> {
        let kind = phase_kind(progress.phase_kind);
        let key = progress.phase_index.to_string();
        let row = match self.view.phases.get_mut(&key) {
            Some(existing) => {
                if existing.name != progress.phase_name || existing.kind != kind {
                    return Err(LiveViewError::Unrepresentable {
                        detail: format!(
                            "phase {} identity changed from {} ({:?}) to {} ({kind:?})",
                            progress.phase_index, existing.name, existing.kind, progress.phase_name
                        ),
                    });
                }
                existing
            }
            None => self.view.phases.entry(key).or_insert_with(|| PhaseRow {
                index: progress.phase_index,
                name: progress.phase_name.clone(),
                kind,
                state: PhaseState::Created,
                completion_reason: None,
                stats: PhaseStats::default(),
            }),
        };
        // A late progress snapshot cannot reopen a terminal phase: its
        // lifecycle and scheduler counters are frozen at completion. Records
        // fold through the report join after the transition, though, so their
        // cumulative counters keep advancing (never regressing) until the
        // records end, or the phase and `records` rows would disagree with the
        // metric table the same late records already updated.
        if row.state == PhaseState::Complete {
            let late = &progress.stats;
            // The phase-complete transition is published before the snapshot
            // that carries the completion-time end-condition flags. The flags
            // only ever become true, so they accumulate rather than freeze.
            row.stats.was_cancelled |= late.was_cancelled;
            row.stats.grace_period_timeout_triggered |= late.grace_period_timeout_triggered;
            row.stats.cancel_drain_timeout_triggered |= late.cancel_drain_timeout_triggered;
            row.stats.forced_completion |= late.forced_completion;
            row.stats.success_records = row.stats.success_records.max(late.success_records);
            row.stats.error_records = row.stats.error_records.max(late.error_records);
            if let Some(end) = late.records_end_ns {
                row.stats.records_end_ns = Some(DecimalI64(
                    row.stats
                        .records_end_ns
                        .map_or(end, |known| known.0.max(end)),
                ));
            }
            let (success, errors) = (row.stats.success_records, row.stats.error_records);
            self.view.records.success_records = self.view.records.success_records.max(success);
            self.view.records.error_records = self.view.records.error_records.max(errors);
            // This end belongs only to the completed phase. Its late fold can
            // arrive while a successor is processing records, so it cannot
            // close the run-wide records observation.
            return Ok(());
        }
        let stats = &progress.stats;
        row.stats = PhaseStats {
            start_ns: stats.start_ns.map(DecimalI64),
            sent_end_ns: stats.sent_end_ns.map(DecimalI64),
            requests_end_ns: stats.requests_end_ns.map(DecimalI64),
            records_end_ns: stats.records_end_ns.map(DecimalI64),
            requests_sent: stats.requests_sent,
            requests_completed: stats.requests_completed,
            requests_cancelled: stats.requests_cancelled,
            request_errors: stats.request_errors,
            sent_sessions: stats.sent_sessions,
            completed_sessions: stats.completed_sessions,
            cancelled_sessions: stats.cancelled_sessions,
            total_expected_requests: stats.total_expected_requests,
            expected_num_sessions: stats.expected_num_sessions,
            expected_duration_sec: finite_observation(stats.expected_duration_sec),
            expected_grace_period_sec: finite_observation(stats.expected_grace_period_sec),
            timeout_triggered: stats.timeout_triggered,
            was_cancelled: stats.was_cancelled,
            grace_period_timeout_triggered: stats.grace_period_timeout_triggered,
            cancel_drain_timeout_triggered: stats.cancel_drain_timeout_triggered,
            forced_completion: stats.forced_completion,
            success_records: stats.success_records,
            error_records: stats.error_records,
            final_requests_completed: stats.final_requests_completed,
            requests_per_second: finite_observation(stats.requests_per_second),
            records_per_second: finite_observation(stats.records_per_second),
            requests_eta_sec: finite_observation(stats.requests_eta_sec),
            records_eta_sec: finite_observation(stats.records_eta_sec),
        };
        self.view.records = RecordsRow {
            success_records: stats.success_records,
            error_records: stats.error_records,
            final_requests_completed: stats.final_requests_completed,
            start_ns: self
                .view
                .records
                .start_ns
                .or(stats.start_ns.map(DecimalI64)),
            records_end_ns: stats.records_end_ns.map(DecimalI64),
            active: stats.records_end_ns.is_none()
                && !matches!(self.view.run.terminal, TerminalState::Finalized { .. }),
            complete: false,
        };
        Ok(())
    }

    fn apply_live_metrics(&mut self, metrics: &LiveMetricsV2) {
        let scope = metric_scope(&metrics.scope);
        let observed_at = DecimalI64(metrics.observed_at_ns);
        for metric in &metrics.metrics {
            // Run scope needs no key string of its own, so a refresh reuses the
            // tag instead of copying it into a key on every table.
            let key = metric_row_key(&metric.tag, &scope);
            match self.view.metrics.get_mut(key.as_ref()) {
                // A row the projection already holds is updated in place. Its
                // identity columns are the same strings on every refresh, and
                // replacing the whole row would drop and re-allocate them for
                // every metric on every table.
                Some(row) => assign_live_metric(row, metric, &scope, observed_at),
                None => {
                    let row = new_metric_row(metric, &scope, observed_at);
                    self.view.metrics.insert(key.into_owned(), row);
                }
            }
            self.push_series_sample(
                &metric.tag,
                metrics.observed_at_ns,
                SeriesValues {
                    avg: finite_observation(metric.avg),
                    min: finite_observation(metric.min),
                    max: finite_observation(metric.max),
                    p50: finite_observation(metric.p50),
                    p90: finite_observation(metric.p90),
                    p99: finite_observation(metric.p99),
                },
            );
        }
        self.view.metrics_coverage = MetricsCoverage {
            worker_groups_observed: metrics.coverage.worker_groups_observed,
            worker_groups_expected: metrics.coverage.worker_groups_expected,
            stale_worker_groups: metrics.coverage.stale_worker_groups.clone(),
        };
    }

    fn apply_metrics_snapshot(&mut self, snapshot: &MetricsSnapshotV2) {
        let scope = metric_scope(&snapshot.scope);
        let observed_at = DecimalI64(snapshot.observed_at_ns);
        for (tag, value) in &snapshot.metrics {
            let key = metric_key(tag, &scope);
            // `entry` decides whether the key is new with one map probe.
            // A cumulative snapshot carries an average only. It never becomes
            // an instantaneous `current` value, and it never degrades a row the
            // `live_metrics` table already populated: the snapshot is the
            // coalesced average view, the live table is the authoritative
            // statistics table. Replacing a rich row with an average-only one
            // would strip its unit and percentiles until the next live table.
            let row = match self.view.metrics.entry(key) {
                Entry::Occupied(occupied) => occupied.into_mut(),
                Entry::Vacant(vacant) => vacant.insert(MetricRow {
                    tag: tag.clone(),
                    header: tag.clone(),
                    unit: String::new(),
                    scope: scope.clone(),
                    observed_at_ns: observed_at,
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
                }),
            };
            // A row the live table already populated carries one coherent
            // observation — its average alongside its percentiles, sum and
            // count. Splicing the cumulative snapshot average onto it under a
            // newer timestamp would present two observations as one. Only a
            // snapshot-created row (no live-table statistics yet) takes the
            // average and its timestamp.
            let live_table_owns_row = row.count.is_some() || row.p50.is_some() || row.sum.is_some();
            if !live_table_owns_row {
                row.avg = finite_observation(*value);
                row.observed_at_ns = observed_at;
            }
        }
        self.view.metrics_coverage = MetricsCoverage {
            worker_groups_observed: snapshot.coverage.worker_groups_observed,
            worker_groups_expected: snapshot.coverage.worker_groups_expected,
            stale_worker_groups: snapshot.coverage.stale_worker_groups.clone(),
        };
    }

    fn apply_worker_status(&mut self, workers: &WorkerStatusV2) {
        let mut next: BTreeMap<String, WorkerRow> = BTreeMap::new();
        for worker in &workers.workers {
            next.insert(
                worker.worker_id.clone(),
                WorkerRow {
                    id: worker.worker_id.clone(),
                    status: worker_health(worker.status),
                    tasks_total: worker.tasks_total,
                    tasks_completed: worker.tasks_completed,
                    tasks_failed: worker.tasks_failed,
                    in_flight: worker
                        .tasks_total
                        .saturating_sub(worker.tasks_completed)
                        .saturating_sub(worker.tasks_failed),
                    cpu_percent: finite_observation(worker.cpu_percent),
                    rss_bytes: worker.rss_bytes,
                    read_chars: worker.read_chars,
                    write_chars: worker.write_chars,
                },
            );
        }
        self.view.workers = next;
    }

    fn apply_gpu_telemetry(&mut self, gpus: &GpuTelemetryV2) {
        let mut next: BTreeMap<String, GpuRow> = BTreeMap::new();
        for gpu in &gpus.gpus {
            next.insert(
                gpu_key(&gpu.endpoint, gpu.gpu_index),
                GpuRow {
                    endpoint: gpu.endpoint.clone(),
                    gpu_index: gpu.gpu_index,
                    gpu_uuid: gpu.gpu_uuid.clone(),
                    model: gpu.model.clone(),
                    metrics: gpu
                        .metrics
                        .iter()
                        .map(|metric| GpuMetricRow {
                            tag: metric.tag.clone(),
                            name: metric.name.clone(),
                            unit: metric.unit.clone(),
                            current: finite_observation(metric.current),
                            avg: finite_observation(metric.avg),
                            min: finite_observation(metric.min),
                            max: finite_observation(metric.max),
                            p99: finite_observation(metric.p99),
                            p90: finite_observation(metric.p90),
                            p50: finite_observation(metric.p50),
                            std: finite_observation(metric.std),
                        })
                        .collect(),
                },
            );
        }
        self.view.gpus = next;
        self.view.omitted_gpus = gpus.omitted_gpus;
    }

    /// Appends one observation to a metric's bounded event-time series.
    ///
    /// Deterministic bucketing: observations inside one bucket replace each
    /// other (latest wins), so a reconnect or a repeated snapshot cannot
    /// append a duplicate sample, and percentiles are never averaged.
    fn push_series_sample(&mut self, tag: &str, observed_at_ns: i64, values: SeriesValues) {
        let bucket = observed_at_ns.div_euclid(self.bucket_ns) * self.bucket_ns;
        let window_ns = self.window_ns;
        let max_points = self.max_points;
        // A tag the projection already charts is looked up, not re-keyed: the
        // series map never drops a tag, so allocating a fresh key string for
        // every metric on every refresh buys nothing.
        match self.view.series.get_mut(tag) {
            Some(series) => append_sample(
                series,
                bucket,
                observed_at_ns,
                window_ns,
                max_points,
                values,
            ),
            None => {
                let mut series = Series::default();
                append_sample(
                    &mut series,
                    bucket,
                    observed_at_ns,
                    window_ns,
                    max_points,
                    values,
                );
                self.view.series.insert(tag.to_owned(), series);
            }
        }
    }
}

/// Appends one already-bucketed observation to `series`, enforcing the
/// window and point bounds.
fn append_sample(
    series: &mut Series,
    bucket: i64,
    observed_at_ns: i64,
    window_ns: i64,
    max_points: usize,
    values: SeriesValues,
) {
    let point = SeriesPoint {
        t_ns: DecimalI64(bucket),
        values,
    };
    match series.points.last_mut() {
        Some(last) if last.t_ns.get() == bucket => *last = point,
        Some(last) if last.t_ns.get() > bucket => {
            // Out-of-order observation: replace its own bucket if present,
            // otherwise drop it rather than reordering history.
            if let Some(existing) = series
                .points
                .iter_mut()
                .find(|existing| existing.t_ns.get() == bucket)
            {
                *existing = point;
            }
        }
        _ => series.points.push(point),
    }
    let cutoff = observed_at_ns - window_ns;
    if series
        .points
        .first()
        .is_some_and(|first| first.t_ns.get() < cutoff)
    {
        series.points.retain(|point| point.t_ns.get() >= cutoff);
        series.truncated = true;
    }
    if series.points.len() > max_points {
        let excess = series.points.len() - max_points;
        series.points.drain(0..excess);
        series.truncated = true;
    }
}

/// Writes one live-table observation into a row the projection already holds.
///
/// The identity columns are copied through `clone_from`, which reuses the
/// row's existing string buffers; a refresh therefore allocates nothing for a
/// row whose tag, header, unit, and scope are unchanged.
fn assign_live_metric(
    row: &mut MetricRow,
    metric: &LiveMetricV2,
    scope: &MetricScope,
    observed_at: DecimalI64,
) {
    row.tag.clone_from(&metric.tag);
    row.header.clone_from(&metric.header);
    row.unit.clone_from(&metric.unit);
    if row.scope != *scope {
        row.scope = scope.clone();
    }
    row.observed_at_ns = observed_at;
    row.avg = finite_observation(metric.avg);
    row.min = finite_observation(metric.min);
    row.max = finite_observation(metric.max);
    row.p1 = finite_observation(metric.p1);
    row.p5 = finite_observation(metric.p5);
    row.p10 = finite_observation(metric.p10);
    row.p25 = finite_observation(metric.p25);
    row.p50 = finite_observation(metric.p50);
    row.p75 = finite_observation(metric.p75);
    row.p90 = finite_observation(metric.p90);
    row.p95 = finite_observation(metric.p95);
    row.p99 = finite_observation(metric.p99);
    row.std = finite_observation(metric.std);
    row.count = metric.count;
    row.sum = match metric.sum {
        Some(MetricSum::Float(number)) if !number.is_finite() => None,
        sum => sum,
    };
    row.current = finite_observation(metric.current);
}

/// The row for a metric the projection has not observed before.
fn new_metric_row(
    metric: &LiveMetricV2,
    scope: &MetricScope,
    observed_at: DecimalI64,
) -> MetricRow {
    let mut row = MetricRow {
        tag: String::new(),
        header: String::new(),
        unit: String::new(),
        scope: scope.clone(),
        observed_at_ns: observed_at,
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
    assign_live_metric(&mut row, metric, scope, observed_at);
    row
}

/// The view key for a phase index.
#[must_use]
pub fn phase_key(index: u32) -> String {
    index.to_string()
}

/// The view key for a metric row: scope-qualified so a run-scope and a
/// phase-scope row for one tag never collide.
#[must_use]
pub fn metric_key(tag: &str, scope: &MetricScope) -> String {
    match scope {
        MetricScope::Run => tag.to_owned(),
        MetricScope::Phase { phase_index, .. } => format!("{phase_index}:{tag}"),
    }
}

/// The metrics-map key for `tag` in `scope`, borrowed when the scope needs no
/// prefix.
///
/// A run-scope row is keyed by its own tag, so a refresh can look the row up
/// without copying the tag into a key string.
fn metric_row_key<'a>(tag: &'a str, scope: &MetricScope) -> Cow<'a, str> {
    match scope {
        MetricScope::Run => Cow::Borrowed(tag),
        MetricScope::Phase { .. } => Cow::Owned(metric_key(tag, scope)),
    }
}

/// The view key for a GPU row.
#[must_use]
pub fn gpu_key(endpoint: &str, gpu_index: u32) -> String {
    format!("{endpoint}#{gpu_index}")
}

fn metric_scope(scope: &SnapshotScopeV2) -> MetricScope {
    match scope {
        SnapshotScopeV2::Run => MetricScope::Run,
        SnapshotScopeV2::Phase {
            phase_index,
            phase_name,
        } => MetricScope::Phase {
            phase_index: *phase_index,
            phase_name: phase_name.clone(),
        },
    }
}

fn phase_kind(kind: PhaseKindV2) -> PhaseKind {
    match kind {
        PhaseKindV2::Warmup => PhaseKind::Warmup,
        PhaseKindV2::Profiling => PhaseKind::Profiling,
    }
}

fn phase_state(state: PhaseLifecycleStateV2) -> PhaseState {
    match state {
        PhaseLifecycleStateV2::Created => PhaseState::Created,
        PhaseLifecycleStateV2::Started => PhaseState::Started,
        PhaseLifecycleStateV2::SendingComplete => PhaseState::SendingComplete,
        PhaseLifecycleStateV2::Complete => PhaseState::Complete,
    }
}

fn completion_reason(reason: PhaseCompletionReasonV2) -> PhaseCompletionReason {
    match reason {
        PhaseCompletionReasonV2::Completed => PhaseCompletionReason::Completed,
        PhaseCompletionReasonV2::GraceTimeout => PhaseCompletionReason::GraceTimeout,
        PhaseCompletionReasonV2::Cancelled => PhaseCompletionReason::Cancelled,
        PhaseCompletionReasonV2::ForceCompleted => PhaseCompletionReason::ForceCompleted,
        PhaseCompletionReasonV2::Failed => PhaseCompletionReason::Failed,
    }
}

fn worker_health(status: aiperf_core::protocol::runner_v2::event::WorkerHealthV2) -> WorkerHealth {
    use aiperf_core::protocol::runner_v2::event::WorkerHealthV2;
    match status {
        WorkerHealthV2::Healthy => WorkerHealth::Healthy,
        WorkerHealthV2::HighLoad => WorkerHealth::HighLoad,
        WorkerHealthV2::Error => WorkerHealth::Error,
        WorkerHealthV2::Idle => WorkerHealth::Idle,
        WorkerHealthV2::Stale => WorkerHealth::Stale,
    }
}
