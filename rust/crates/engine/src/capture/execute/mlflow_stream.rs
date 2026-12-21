// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native MLflow live-stream composition over the owning exporter API.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::report::export_config::MlflowExportConfig;
use aiperf_workloads::timing::PhaseStats;
use parking_lot::Mutex;
use tokio::task::JoinHandle;

use aiperf_core::clock::Clock;
use {
    crate::capture::live_streaming::CounterRegressionTracker,
    crate::capture::live_streaming::LiveResultsSink,
    crate::capture::live_streaming::merge_phase_snapshots,
};

const MLFLOW_LIVE_QUEUE_CAPACITY: usize = 1_024;
const MLFLOW_LIVE_MAX_BATCH_RECORDS: usize = 256;
const MLFLOW_LIVE_FLUSH_INTERVAL_NS: i64 = 1_000_000_000;
const MLFLOW_LIVE_REQUEST_TIMEOUT_NS: i64 = 10_000_000_000;

type PhaseSnapshot = Option<(PhaseStats, i64)>;
type WorkerPhaseSnapshots = BTreeMap<(usize, String), Vec<PhaseSnapshot>>;

/// Whether live MLflow can make any progress on `clock`.
///
/// A virtual clock's driver advances virtual time to the next scheduled event
/// whenever the body is idle, and it never turns an IO reactor. Neither backend
/// survives that: a REST tracking server can never answer at all, and the
/// FileStore backend's `spawn_blocking` work completes on a blocking thread
/// whose wake the virtual driver never delivers. Measured on a `file://` dry
/// run: live initialization still reaches the 60 s deadline (in ~1 s of wall
/// time, because the deadline is virtual) and leaves a stray run directory
/// behind. So the skip is backend-independent.
pub fn is_live_reachable_on_clock(clock: &Rc<dyn Clock>) -> bool {
    !clock.is_virtual()
}

/// Fan-out that preserves independently enabled live-result consumers.
pub struct FanoutLiveResultsSink {
    sinks: Vec<Rc<dyn LiveResultsSink>>,
}

impl FanoutLiveResultsSink {
    pub fn new(sinks: Vec<Rc<dyn LiveResultsSink>>) -> Self {
        Self { sinks }
    }
}

impl LiveResultsSink for FanoutLiveResultsSink {
    fn emit_record(&self, record: &CapturedRecord) {
        for sink in &self.sinks {
            sink.emit_record(record);
        }
    }

    fn emit_ingest(&self, record: &aiperf_core::model::metrics::RecordIngest) {
        for sink in &self.sinks {
            sink.emit_ingest(record);
        }
    }

    fn emit_phase(&self, stats: &PhaseStats, observed_at_ns: i64, run_origin_ns: i64) {
        for sink in &self.sinks {
            sink.emit_phase(stats, observed_at_ns, run_origin_ns);
        }
    }
}

/// Shared MLflow phase state for a local coordinator and its optional shards.
pub struct NativeMlflowPhaseAggregator {
    handle: Mutex<Option<aiperf_results::export::mlflow::MlflowLiveHandle>>,
    snapshots: Mutex<WorkerPhaseSnapshots>,
    regressions: Mutex<CounterRegressionTracker>,
    worker_count: usize,
}

impl NativeMlflowPhaseAggregator {
    fn new(worker_count: usize) -> Self {
        Self {
            handle: Mutex::new(None),
            snapshots: Mutex::new(BTreeMap::new()),
            regressions: Mutex::new(CounterRegressionTracker::default()),
            worker_count,
        }
    }

    fn attach_handle(&self, handle: aiperf_results::export::mlflow::MlflowLiveHandle) {
        *self.handle.lock() = Some(handle);
    }

    fn emit_record(&self, record: &aiperf_core::model::metrics::RecordIngest) {
        if let Some(handle) = self.handle.lock().as_ref() {
            let _ = handle.emit_record(record);
        }
    }

    fn emit_phase(
        &self,
        worker_id: usize,
        stats: &PhaseStats,
        observed_at_ns: i64,
        run_origin_ns: i64,
    ) {
        let merged = {
            let mut snapshots = self.snapshots.lock();
            let slots = snapshots
                .entry((stats.phase_index, stats.phase_id.clone()))
                .or_insert_with(|| vec![None; self.worker_count]);
            if let Some(slot) = slots.get_mut(worker_id) {
                *slot = Some((stats.clone(), observed_at_ns));
            }
            let mut regressions = self.regressions.lock();
            merge_phase_snapshots(slots, stats, observed_at_ns, &mut regressions)
        };
        if let Some(handle) = self.handle.lock().as_ref() {
            emit_phase_snapshots(handle, &merged.0, merged.1, run_origin_ns);
        }
    }

    fn seal(&self) {
        if let Some(handle) = self.handle.lock().as_ref() {
            handle.seal();
        }
    }
}

fn emit_phase_snapshots(
    handle: &aiperf_results::export::mlflow::MlflowLiveHandle,
    stats: &PhaseStats,
    observed_at_ns: i64,
    run_origin_ns: i64,
) {
    let phase = format!("{}-{}", stats.phase_index, stats.phase_id);
    let phase = Some(phase.as_str());
    let emit = |name: &'static str, value: f64| {
        let _ = handle.emit_snapshot(name, value, phase);
    };

    for (name, value) in phase_metric_snapshots(stats, observed_at_ns, run_origin_ns) {
        emit(name, value);
    }
}

fn phase_metric_snapshots(
    stats: &PhaseStats,
    observed_at_ns: i64,
    run_origin_ns: i64,
) -> Vec<(&'static str, f64)> {
    let mut metrics = vec![
        ("aiperf.timing.requests.sent", stats.requests_sent as f64),
        (
            "aiperf.timing.requests.completed",
            stats.requests_completed as f64,
        ),
        (
            "aiperf.timing.requests.cancelled",
            stats.requests_cancelled as f64,
        ),
        ("aiperf.timing.requests.errors", stats.request_errors as f64),
        ("aiperf.timing.sessions.sent", stats.sent_sessions as f64),
        (
            "aiperf.timing.sessions.completed",
            stats.completed_sessions as f64,
        ),
        (
            "aiperf.timing.sessions.cancelled",
            stats.cancelled_sessions as f64,
        ),
        (
            "aiperf.timing.sessions.turns_total",
            stats.total_session_turns as f64,
        ),
        (
            "aiperf.timing.requests.in_flight",
            stats.in_flight_requests as f64,
        ),
        (
            "aiperf.timing.sessions.in_flight",
            stats.in_flight_sessions as f64,
        ),
        (
            "aiperf.timing.phase.timeout_triggered",
            if stats.timeout_triggered { 1.0 } else { 0.0 },
        ),
        (
            "aiperf.timing.phase.grace_timeout_triggered",
            if stats.grace_period_timeout_triggered {
                1.0
            } else {
                0.0
            },
        ),
        (
            "aiperf.timing.phase.was_cancelled",
            if stats.was_cancelled { 1.0 } else { 0.0 },
        ),
    ];
    if let Some(start_ns) = stats.start_ns {
        let relative_start_ns = start_ns.saturating_sub(run_origin_ns);
        metrics.push((
            "aiperf.timing.phase.elapsed_sec",
            observed_at_ns.saturating_sub(relative_start_ns).max(0) as f64 / 1_000_000_000.0,
        ));
    }
    metrics
}

pub struct NativeMlflowResultsSink {
    phase_aggregator: Arc<NativeMlflowPhaseAggregator>,
    worker_id: usize,
}

impl NativeMlflowResultsSink {
    pub fn new(phase_aggregator: Arc<NativeMlflowPhaseAggregator>, worker_id: usize) -> Self {
        Self {
            phase_aggregator,
            worker_id,
        }
    }
}

impl LiveResultsSink for NativeMlflowResultsSink {
    fn emit_record(&self, record: &CapturedRecord) {
        self.phase_aggregator.emit_record(&record.ingest);
    }

    fn emit_ingest(&self, record: &aiperf_core::model::metrics::RecordIngest) {
        self.phase_aggregator.emit_record(record);
    }

    fn emit_phase(&self, stats: &PhaseStats, observed_at_ns: i64, run_origin_ns: i64) {
        self.phase_aggregator
            .emit_phase(self.worker_id, stats, observed_at_ns, run_origin_ns);
    }
}

/// One local, run-owned native MLflow live service.
///
/// Staging is effect-free. The public exporter service is prepared only in
/// [`Self::activate`], after the execution path owns the artifact directory.
pub struct NativeMlflowLiveRun {
    config: RefCell<Option<aiperf_results::export::mlflow::MlflowLiveConfig>>,
    phase_aggregator: Arc<NativeMlflowPhaseAggregator>,
    task: RefCell<Option<JoinHandle<aiperf_results::export::mlflow::MlflowLiveOutcome>>>,
    control: RefCell<Option<aiperf_results::export::mlflow::MlflowLiveControl>>,
    clock: Rc<dyn Clock>,
    finished: Cell<bool>,
}

impl NativeMlflowLiveRun {
    pub fn prepare(
        export: MlflowExportConfig,
        artifact_dir: PathBuf,
        clock: Rc<dyn Clock>,
        worker_count: usize,
    ) -> Self {
        Self {
            config: RefCell::new(Some(aiperf_results::export::mlflow::MlflowLiveConfig {
                export,
                artifact_dir,
                queue_capacity: MLFLOW_LIVE_QUEUE_CAPACITY,
                max_batch_records: MLFLOW_LIVE_MAX_BATCH_RECORDS,
                flush_interval_ns: MLFLOW_LIVE_FLUSH_INTERVAL_NS,
                request_timeout_ns: MLFLOW_LIVE_REQUEST_TIMEOUT_NS,
            })),
            phase_aggregator: Arc::new(NativeMlflowPhaseAggregator::new(worker_count)),
            task: RefCell::new(None),
            control: RefCell::new(None),
            clock,
            finished: Cell::new(false),
        }
    }

    pub fn sink(&self) -> Rc<dyn LiveResultsSink> {
        Rc::new(NativeMlflowResultsSink::new(
            self.phase_aggregator.clone(),
            0,
        ))
    }

    pub fn phase_aggregator(&self) -> Arc<NativeMlflowPhaseAggregator> {
        self.phase_aggregator.clone()
    }

    /// Prepare and launch MLflow only after the caller has created run artifacts.
    pub async fn activate(&self) {
        let Some(config) = self.config.borrow_mut().take() else {
            return;
        };
        if let Err(error) = std::fs::create_dir_all(&config.artifact_dir) {
            tracing::warn!(
                artifact_dir = %config.artifact_dir.display(),
                error = %error,
                "native MLflow live streaming could not create its export directory; continuing without live MLflow"
            );
            return;
        }
        match aiperf_results::export::mlflow::MlflowLiveService::prepare(config, self.clock.clone())
            .await
        {
            Ok(prepared) => {
                let (service, handle, control) = prepared.into_parts();
                self.phase_aggregator.attach_handle(handle);
                *self.control.borrow_mut() = Some(control);
                let clock = self.clock.clone();
                *self.task.borrow_mut() =
                    Some(tokio::task::spawn_local(
                        async move { service.run(clock).await },
                    ));
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "native MLflow live streaming could not be initialized; continuing without live MLflow"
                );
            }
        }
    }

    pub fn force_seal(&self) {
        if !self.finished.get() {
            self.phase_aggregator.seal();
        }
    }

    /// Join only after the authoritative report commits. Normal sealing leaves
    /// the MLflow run active for the existing final exporter.
    pub async fn release_after_report_commit(&self) {
        let Some(task) = self.task.borrow_mut().take() else {
            return;
        };
        self.finished.set(true);
        match task.await {
            Ok(outcome) => log_mlflow_shutdown_outcome(&outcome),
            Err(error) => {
                tracing::warn!(error = %error, "native MLflow live stream task failed to join");
            }
        }
    }

    /// Abort failed execution/report paths through the public exporter handle.
    pub async fn abort(&self) {
        if self.finished.replace(true) {
            return;
        }
        self.phase_aggregator.seal();
        let task = { self.task.borrow_mut().take() };
        if let Some(task) = task {
            match task.await {
                Ok(outcome) => log_mlflow_shutdown_outcome(&outcome),
                Err(error) => {
                    tracing::warn!(error = %error, "native MLflow live stream abort task failed to join");
                }
            }
        }
        let control = { self.control.borrow().clone() };
        if let Some(control) = control {
            let outcome = control.abort(self.clock.clone()).await;
            if outcome.termination_failures > 0 {
                tracing::warn!(
                    termination_attempts = outcome.termination_attempts,
                    termination_failures = outcome.termination_failures,
                    "native MLflow failed-run termination was incomplete"
                );
            }
        }
    }
}

fn log_mlflow_shutdown_outcome(outcome: &aiperf_results::export::mlflow::MlflowLiveOutcome) {
    let has_loss_or_failure = outcome.queue_evicted_events > 0
        || outcome.closed_rejected_events > 0
        || outcome.dropped_events > 0
        || outcome.buffer_evicted_points > 0
        || outcome.failed_batches > 0;
    if has_loss_or_failure {
        tracing::warn!(
            attempted_batches = outcome.attempted_batches,
            delivered_batches = outcome.delivered_batches,
            retry_attempts = outcome.retry_attempts,
            failed_batches = outcome.failed_batches,
            queue_accepted_events = outcome.queue_accepted_events,
            queue_evicted_events = outcome.queue_evicted_events,
            closed_rejected_events = outcome.closed_rejected_events,
            dropped_events = outcome.dropped_events,
            buffer_evicted_points = outcome.buffer_evicted_points,
            "native MLflow live stream stopped with telemetry loss"
        );
    } else {
        tracing::debug!(
            attempted_batches = outcome.attempted_batches,
            delivered_batches = outcome.delivered_batches,
            retry_attempts = outcome.retry_attempts,
            queue_accepted_events = outcome.queue_accepted_events,
            "native MLflow live stream stopped"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use {aiperf_core::model::metrics::Phase, aiperf_core::model::metrics::RecordIngest};
    use {
        aiperf_core::model::metrics::captured::CapturedModelOutput,
        aiperf_core::model::metrics::captured::CapturedRecord,
    };
    use {
        aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseLifecycle,
        aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
    };

    use super::*;

    struct CountingSink {
        records: Cell<usize>,
        ingests: Cell<usize>,
        phases: Cell<usize>,
    }

    impl LiveResultsSink for CountingSink {
        fn emit_record(&self, _record: &CapturedRecord) {
            self.records.set(self.records.get() + 1);
        }

        fn emit_ingest(&self, _record: &RecordIngest) {
            self.ingests.set(self.ingests.get() + 1);
        }

        fn emit_phase(&self, _stats: &PhaseStats, _observed_at_ns: i64, _run_origin_ns: i64) {
            self.phases.set(self.phases.get() + 1);
        }
    }

    fn captured_record() -> CapturedRecord {
        CapturedRecord {
            uuid: uuid::Uuid::nil(),
            x_correlation_id: "mlflow-live".to_string(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest: RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling),
        }
    }

    fn phase_snapshot() -> PhaseStats {
        let config = PhaseConfig::new(
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
            StopConfig::default(),
        );
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let mut lifecycle = PhaseLifecycle::new(clock, &config);
        lifecycle.start().unwrap();
        PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop))
    }

    fn one_run_dir(root: &Path) -> PathBuf {
        let experiment_dir = std::fs::read_dir(root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .find(|path| {
                path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.')
            })
            .expect("MLflow experiment directory");
        let runs = std::fs::read_dir(experiment_dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        assert_eq!(runs.len(), 1, "runtime owns exactly one local MLflow run");
        runs.into_iter().next().unwrap()
    }

    #[test]
    fn fanout_forwards_records_ingests_and_phases_to_every_enabled_sink() {
        let left = Rc::new(CountingSink {
            records: Cell::new(0),
            ingests: Cell::new(0),
            phases: Cell::new(0),
        });
        let right = Rc::new(CountingSink {
            records: Cell::new(0),
            ingests: Cell::new(0),
            phases: Cell::new(0),
        });
        let fanout = FanoutLiveResultsSink::new(vec![
            left.clone() as Rc<dyn LiveResultsSink>,
            right.clone() as Rc<dyn LiveResultsSink>,
        ]);
        let record = captured_record();

        fanout.emit_record(&record);
        fanout.emit_ingest(&record.ingest);
        fanout.emit_phase(&phase_snapshot(), 123, 0);

        for sink in [&left, &right] {
            assert_eq!(sink.records.get(), 1);
            assert_eq!(sink.ingests.get(), 1);
            assert_eq!(sink.phases.get(), 1);
        }
    }

    #[test]
    fn phase_metric_mapping_preserves_python_keys_and_relative_elapsed() {
        let mut stats = phase_snapshot();
        stats.start_ns = Some(7_000_000_000);
        stats.requests_sent = 8;
        stats.requests_completed = 6;
        stats.requests_cancelled = 1;
        stats.request_errors = 1;
        stats.sent_sessions = 4;
        stats.completed_sessions = 3;
        stats.cancelled_sessions = 1;
        stats.total_session_turns = 12;
        stats.in_flight_requests = 2;
        stats.in_flight_sessions = 1;
        stats.timeout_triggered = true;
        stats.grace_period_timeout_triggered = true;
        stats.was_cancelled = true;

        let metrics = phase_metric_snapshots(&stats, 3_500_000_000, 5_000_000_000)
            .into_iter()
            .collect::<BTreeMap<_, _>>();

        assert_eq!(metrics.len(), 14);
        assert_eq!(metrics["aiperf.timing.requests.sent"], 8.0);
        assert_eq!(metrics["aiperf.timing.requests.completed"], 6.0);
        assert_eq!(metrics["aiperf.timing.requests.cancelled"], 1.0);
        assert_eq!(metrics["aiperf.timing.requests.errors"], 1.0);
        assert_eq!(metrics["aiperf.timing.sessions.sent"], 4.0);
        assert_eq!(metrics["aiperf.timing.sessions.completed"], 3.0);
        assert_eq!(metrics["aiperf.timing.sessions.cancelled"], 1.0);
        assert_eq!(metrics["aiperf.timing.sessions.turns_total"], 12.0);
        assert_eq!(metrics["aiperf.timing.requests.in_flight"], 2.0);
        assert_eq!(metrics["aiperf.timing.sessions.in_flight"], 1.0);
        assert_eq!(metrics["aiperf.timing.phase.timeout_triggered"], 1.0);
        assert_eq!(metrics["aiperf.timing.phase.grace_timeout_triggered"], 1.0);
        assert_eq!(metrics["aiperf.timing.phase.was_cancelled"], 1.0);
        assert_eq!(metrics["aiperf.timing.phase.elapsed_sec"], 1.5);
        assert!(!metrics.contains_key("requests_sent"));
        assert!(!metrics.contains_key("elapsed_seconds"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mlflow_only_prepare_activates_after_artifact_ownership_and_lifecycle_is_idempotent() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let temp = tempfile::tempdir().unwrap();
                let root = temp.path().join("mlruns");
                let artifact_dir = temp.path().join("artifacts");
                std::fs::create_dir_all(&artifact_dir).unwrap();
                let config = MlflowExportConfig {
                    enabled: true,
                    tracking_uri: Some(format!("file://{}", root.display())),
                    benchmark_id: Some("runtime-mlflow-only".to_string()),
                    ..MlflowExportConfig::default()
                };
                let clock: Rc<dyn Clock> = crate::kernel::event_clock::EventClock::new();
                let run = NativeMlflowLiveRun::prepare(config, artifact_dir.clone(), clock, 1);

                assert!(!artifact_dir.join("mlflow_export.json").exists());
                run.activate().await;
                assert!(artifact_dir.join("mlflow_export.json").exists());

                run.force_seal();
                run.force_seal();
                run.release_after_report_commit().await;
                run.release_after_report_commit().await;
                run.abort().await;

                let meta = std::fs::read_to_string(one_run_dir(&root).join("meta.yaml")).unwrap();
                assert!(
                    meta.contains("status: 1"),
                    "normal report completion must leave the live run active for final export"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mlflow_abort_marks_failed_local_run_killed_idempotently() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let temp = tempfile::tempdir().unwrap();
                let root = temp.path().join("mlruns");
                let artifact_dir = temp.path().join("artifacts");
                std::fs::create_dir_all(&artifact_dir).unwrap();
                let config = MlflowExportConfig {
                    enabled: true,
                    tracking_uri: Some(format!("file://{}", root.display())),
                    benchmark_id: Some("runtime-mlflow-abort".to_string()),
                    ..MlflowExportConfig::default()
                };
                let clock: Rc<dyn Clock> = crate::kernel::event_clock::EventClock::new();
                let run = NativeMlflowLiveRun::prepare(config, artifact_dir, clock, 1);

                run.activate().await;
                run.force_seal();
                run.abort().await;
                run.abort().await;

                let meta = std::fs::read_to_string(one_run_dir(&root).join("meta.yaml")).unwrap();
                assert!(
                    meta.contains("status: 5"),
                    "failed execution must terminate the live run as KILLED"
                );
            })
            .await;
    }

    /// The skip is backend-independent: on a virtual clock neither a REST
    /// tracking server (its request can never be answered) nor a local
    /// FileStore (its `spawn_blocking` completion is never delivered) can be
    /// initialized. Both were measured reaching the deadline, so refusing the
    /// attempt loses nothing that works today.
    #[test]
    fn live_mlflow_is_unreachable_on_a_virtual_clock_for_every_backend() {
        let virtual_clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        assert!(virtual_clock.is_virtual());
        assert!(
            !is_live_reachable_on_clock(&virtual_clock),
            "no live MLflow backend can be initialized on a virtual clock"
        );

        let real_clock: Rc<dyn Clock> = crate::kernel::event_clock::EventClock::new();
        assert!(!real_clock.is_virtual());
        assert!(
            is_live_reachable_on_clock(&real_clock),
            "a real clock turns the IO reactor and drives blocking completions, so live MLflow works"
        );
    }
}
