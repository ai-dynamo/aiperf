// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-neutral native MLflow live metric delivery.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
};
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::live::{LiveMetric, LiveTokenType, project_record};
use crossbeam_queue::ArrayQueue;
use tokio::sync::Notify;

use crate::export::mlflow::metadata::{MlflowExportMetadata, write_atomic};
use crate::export::mlflow::{
    DEFAULT_EXPORT_TIMEOUT_SECONDS, MlflowClient, MlflowExportConfig, MlflowMetric,
    MlflowRunIdentity, resolve_run_name, unix_millis,
};

const MAX_BACKOFF_NS: i64 = 60_000_000_000;
const ABORT_IDLE: u8 = 0;
const ABORT_TERMINATING: u8 = 1;
const ABORT_SUCCEEDED: u8 = 2;
const ABORT_FAILED: u8 = 3;

/// Validated configuration for one live MLflow service.
#[derive(Clone, Debug)]
pub struct MlflowLiveConfig {
    /// Shared native MLflow export configuration.
    pub export: MlflowExportConfig,
    /// Run artifact directory containing `mlflow_export.json`.
    pub artifact_dir: PathBuf,
    /// Maximum pending ingress events.
    pub queue_capacity: usize,
    /// Maximum metric points in one live batch.
    pub max_batch_records: usize,
    /// Maximum monotonic interval between live batches.
    pub flush_interval_ns: i64,
    /// Maximum monotonic duration for one batch request.
    pub request_timeout_ns: i64,
}

impl MlflowLiveConfig {
    fn validate(&self) -> anyhow::Result<()> {
        if self.queue_capacity == 0 {
            anyhow::bail!("MLflow live queue capacity must be positive");
        }
        if self.max_batch_records == 0 {
            anyhow::bail!("MLflow live max_batch_records must be positive");
        }
        if self.flush_interval_ns <= 0 {
            anyhow::bail!("MLflow live flush interval must be positive");
        }
        if self.request_timeout_ns <= 0 {
            anyhow::bail!("MLflow live request timeout must be positive");
        }
        Ok(())
    }
}

/// Result of a nonblocking live metric emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MlflowEmitDisposition {
    /// The event entered the queue without displacement.
    Accepted,
    /// The event displaced the oldest queued event.
    Evicted,
    /// The service had already been sealed.
    Closed,
    /// The supplied value projected no finite metric.
    Dropped,
}

enum LiveEventKind {
    Histogram,
    AbsoluteSnapshot,
    CounterDelta,
    GaugeDelta,
}

struct LiveEvent {
    kind: LiveEventKind,
    /// Metric name. Every producer arm resolves this to a `&'static str`
    /// (a literal, or a fallback metric's `native_name`), so the event carries
    /// the borrow instead of allocating a `String` per observation.
    name: &'static str,
    value: f64,
    phase: Option<String>,
}

struct ProducerState {
    value: AtomicUsize,
}

impl ProducerState {
    const CLOSED: usize = 1 << (usize::BITS - 1);
    const ACTIVE_MASK: usize = Self::CLOSED - 1;

    const fn new() -> Self {
        Self {
            value: AtomicUsize::new(0),
        }
    }

    fn acquire(&self) -> bool {
        let mut value = self.value.load(Ordering::Acquire);
        loop {
            if value & Self::CLOSED != 0 || value & Self::ACTIVE_MASK == Self::ACTIVE_MASK {
                return false;
            }
            match self.value.compare_exchange_weak(
                value,
                value + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => value = actual,
            }
        }
    }

    fn release(&self) {
        self.value.fetch_sub(1, Ordering::Release);
    }

    fn close(&self) {
        self.value.fetch_or(Self::CLOSED, Ordering::AcqRel);
    }

    fn is_sealed(&self) -> bool {
        self.value.load(Ordering::Acquire) == Self::CLOSED
    }
}

#[derive(Default)]
struct ProducerCounters {
    accepted: AtomicU64,
    evicted: AtomicU64,
    closed: AtomicU64,
    dropped: AtomicU64,
}

/// Nonblocking sink handle for native runtime metric producers.
#[derive(Clone)]
pub struct MlflowLiveHandle {
    queue: Arc<ArrayQueue<LiveEvent>>,
    state: Arc<ProducerState>,
    counters: Arc<ProducerCounters>,
    wake: Arc<Notify>,
}

impl MlflowLiveHandle {
    /// Emit one histogram observation.
    pub fn emit_histogram(
        &self,
        name: &'static str,
        value: f64,
        phase: Option<&str>,
    ) -> MlflowEmitDisposition {
        self.emit(LiveEventKind::Histogram, name, value, phase)
    }

    /// Emit an absolute cumulative snapshot without applying delta accumulation.
    ///
    /// This is intended for already-merged controller values. `phase` is
    /// appended to the MLflow metric key when present.
    pub fn emit_snapshot(
        &self,
        name: &'static str,
        value: f64,
        phase: Option<&str>,
    ) -> MlflowEmitDisposition {
        self.emit(LiveEventKind::AbsoluteSnapshot, name, value, phase)
    }

    /// Add a delta and emit the resulting cumulative counter snapshot.
    pub fn add_counter(
        &self,
        name: &'static str,
        delta: f64,
        phase: Option<&str>,
    ) -> MlflowEmitDisposition {
        self.emit(LiveEventKind::CounterDelta, name, delta, phase)
    }

    /// Add a delta and emit the resulting cumulative gauge snapshot.
    pub fn add_gauge(
        &self,
        name: &'static str,
        delta: f64,
        phase: Option<&str>,
    ) -> MlflowEmitDisposition {
        self.emit(LiveEventKind::GaugeDelta, name, delta, phase)
    }

    /// Project one native terminal record through `crate::metrics`.
    pub fn emit_record(&self, record: &RecordIngest) -> MlflowEmitDisposition {
        let mut result = MlflowEmitDisposition::Dropped;
        project_record(record, |observation| {
            let name = match observation.metric {
                LiveMetric::Duration => "request_latency",
                LiveMetric::TimeToFirstChunk => "time_to_first_token",
                LiveMetric::TimePerOutputChunk => "inter_chunk_latency",
                LiveMetric::TokenUsage(LiveTokenType::Input) => "input_sequence_length",
                LiveMetric::TokenUsage(LiveTokenType::Output) => "output_sequence_length",
                LiveMetric::Fallback { native_name, .. } => native_name,
            };
            result = merge_disposition(result, self.emit_histogram(name, observation.value, None));
        });
        result
    }

    /// Seal ingress and wake the service for its forced final flush.
    pub fn seal(&self) {
        self.state.close();
        self.wake.notify_one();
    }

    fn emit(
        &self,
        kind: LiveEventKind,
        name: &'static str,
        value: f64,
        phase: Option<&str>,
    ) -> MlflowEmitDisposition {
        if name.is_empty() || !value.is_finite() {
            self.counters.dropped.fetch_add(1, Ordering::Relaxed);
            return MlflowEmitDisposition::Dropped;
        }
        if !self.state.acquire() {
            self.counters.closed.fetch_add(1, Ordering::Relaxed);
            return MlflowEmitDisposition::Closed;
        }
        let evicted = self.queue.force_push(LiveEvent {
            kind,
            name,
            value,
            phase: phase.filter(|value| !value.is_empty()).map(str::to_string),
        });
        self.counters.accepted.fetch_add(1, Ordering::Relaxed);
        self.state.release();
        self.wake.notify_one();
        if evicted.is_some() {
            self.counters.evicted.fetch_add(1, Ordering::Relaxed);
            MlflowEmitDisposition::Evicted
        } else {
            MlflowEmitDisposition::Accepted
        }
    }
}

/// Outcome of an acknowledged failed-run shutdown request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MlflowLiveAbortOutcome {
    /// Backend `KILLED` updates attempted by the control.
    pub termination_attempts: u64,
    /// Backend `KILLED` updates that failed or timed out.
    pub termination_failures: u64,
}

struct MlflowLiveAbortState {
    client: MlflowClient,
    run: MlflowRunIdentity,
    producer_state: Arc<ProducerState>,
    wake: Arc<Notify>,
    drain_complete: AtomicBool,
    drain_notify: Notify,
    termination_state: AtomicU8,
    termination_notify: Notify,
    request_timeout_ns: i64,
}

impl MlflowLiveAbortState {
    fn mark_drained(&self) {
        if !self.drain_complete.swap(true, Ordering::AcqRel) {
            self.drain_notify.notify_waiters();
        }
    }

    async fn wait_for_drain(&self) {
        loop {
            let notified = self.drain_notify.notified();
            if self.drain_complete.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    async fn terminate(&self, clock: Rc<dyn Clock>) -> MlflowLiveAbortOutcome {
        loop {
            let notified = self.termination_notify.notified();
            match self.termination_state.load(Ordering::Acquire) {
                ABORT_SUCCEEDED => {
                    return MlflowLiveAbortOutcome {
                        termination_attempts: 1,
                        termination_failures: 0,
                    };
                }
                ABORT_FAILED => {
                    return MlflowLiveAbortOutcome {
                        termination_attempts: 1,
                        termination_failures: 1,
                    };
                }
                ABORT_TERMINATING => notified.await,
                ABORT_IDLE => {
                    if self
                        .termination_state
                        .compare_exchange(
                            ABORT_IDLE,
                            ABORT_TERMINATING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    let mut reset = AbortAttemptReset::new(self);
                    let termination = self.client.terminate(&self.run, "KILLED");
                    tokio::pin!(termination);
                    let result = tokio::select! {
                        result = &mut termination => result,
                        _ = clock.sleep(self.request_timeout_ns) => {
                            Err(anyhow::anyhow!("native MLflow abort termination timed out"))
                        }
                    };
                    let outcome = if let Err(error) = result {
                        tracing::warn!(
                            error = %error,
                            "failed to mark aborted native MLflow run KILLED"
                        );
                        self.termination_state
                            .store(ABORT_FAILED, Ordering::Release);
                        MlflowLiveAbortOutcome {
                            termination_attempts: 1,
                            termination_failures: 1,
                        }
                    } else {
                        self.termination_state
                            .store(ABORT_SUCCEEDED, Ordering::Release);
                        MlflowLiveAbortOutcome {
                            termination_attempts: 1,
                            termination_failures: 0,
                        }
                    };
                    reset.disarm();
                    self.termination_notify.notify_waiters();
                    return outcome;
                }
                // Only the four ABORT_* values are ever stored; report anything
                // else as a failed termination rather than assuming it away.
                invalid => {
                    tracing::error!(
                        state = invalid,
                        "invalid native MLflow abort state; reporting a failed termination"
                    );
                    return MlflowLiveAbortOutcome {
                        termination_attempts: 1,
                        termination_failures: 1,
                    };
                }
            }
        }
    }
}

struct AbortAttemptReset<'a> {
    state: &'a MlflowLiveAbortState,
    armed: bool,
}

impl<'a> AbortAttemptReset<'a> {
    fn new(state: &'a MlflowLiveAbortState) -> Self {
        Self { state, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AbortAttemptReset<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state
                .termination_state
                .store(ABORT_IDLE, Ordering::Release);
            self.state.termination_notify.notify_waiters();
        }
    }
}

/// Clonable failed-run control that retains no public backend client access.
#[derive(Clone)]
pub struct MlflowLiveControl {
    abort: Arc<MlflowLiveAbortState>,
}

impl MlflowLiveControl {
    /// Seal ingress, await the service's bounded final flush, then mark the run `KILLED`.
    ///
    /// The live service must be running or have completed before this future is
    /// awaited. Repeated and concurrent calls return the same one-trial
    /// outcome, including calls made after normal service completion.
    pub async fn abort(&self, clock: Rc<dyn Clock>) -> MlflowLiveAbortOutcome {
        self.abort.producer_state.close();
        self.abort.wake.notify_one();
        self.abort.wait_for_drain().await;
        self.abort.terminate(clock).await
    }
}

fn merge_disposition(
    left: MlflowEmitDisposition,
    right: MlflowEmitDisposition,
) -> MlflowEmitDisposition {
    use MlflowEmitDisposition::{Accepted, Closed, Dropped, Evicted};
    match (left, right) {
        (Closed, _) | (_, Closed) => Closed,
        (Evicted, _) | (_, Evicted) => Evicted,
        (Accepted, _) | (_, Accepted) => Accepted,
        _ => Dropped,
    }
}

/// Prepared run identity, live service, and producer handle.
pub struct MlflowLivePrepared {
    identity: MlflowRunIdentity,
    service: MlflowLiveService,
    handle: MlflowLiveHandle,
    control: MlflowLiveControl,
}

impl MlflowLivePrepared {
    /// Identity written to `mlflow_export.json`.
    pub fn identity(&self) -> &MlflowRunIdentity {
        &self.identity
    }

    /// Split the prepared resources for service activation.
    pub fn into_parts(self) -> (MlflowLiveService, MlflowLiveHandle, MlflowLiveControl) {
        (self.service, self.handle, self.control)
    }
}

struct PendingValue {
    key: String,
    value: f64,
}

struct PendingBatch {
    /// The wire payload, and the only owner of the batch's metric keys: a
    /// failed delivery restores its pending points from these metrics instead
    /// of retaining a second copy of every key for the whole request.
    metrics: Vec<MlflowMetric>,
}

/// Warning-only accounting returned when the live service stops.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MlflowLiveOutcome {
    /// Live batches attempted, including retries.
    pub attempted_batches: u64,
    /// Live batches accepted by the backend.
    pub delivered_batches: u64,
    /// Retry trials after failed live delivery, including the single
    /// bounded retry granted to the sealed final flush.
    pub retry_attempts: u64,
    /// Batches that remained undelivered at forced shutdown.
    pub failed_batches: u64,
    /// Ingress events accepted before sealing.
    pub queue_accepted_events: u64,
    /// Oldest ingress events displaced by newer work.
    pub queue_evicted_events: u64,
    /// Emissions rejected after sealing.
    pub closed_rejected_events: u64,
    /// Invalid or non-finite emissions dropped before queueing.
    pub dropped_events: u64,
    /// Buffered points discarded when retained retry state exceeded its bound.
    pub buffer_evicted_points: u64,
}

/// Consumer-owned native MLflow live service.
pub struct MlflowLiveService {
    client: MlflowClient,
    run: MlflowRunIdentity,
    queue: Arc<ArrayQueue<LiveEvent>>,
    state: Arc<ProducerState>,
    abort: Arc<MlflowLiveAbortState>,
    counters: Arc<ProducerCounters>,
    wake: Arc<Notify>,
    max_batch_records: usize,
    flush_interval_ns: i64,
    request_timeout_ns: i64,
    pending: VecDeque<PendingValue>,
    cumulative: BTreeMap<String, f64>,
    step: u64,
    last_timestamp_ms: u64,
}

impl MlflowLiveService {
    /// Create the run and publish redacted live metadata before activation.
    ///
    /// `clock` owns every deadline below (run creation, failure cleanup); the
    /// sim driver runs this under a time-less Tokio runtime where any
    /// `tokio::time` call panics, so no Tokio timing primitive may appear here.
    pub async fn prepare(
        config: MlflowLiveConfig,
        clock: Rc<dyn Clock>,
    ) -> anyhow::Result<MlflowLivePrepared> {
        config.validate()?;
        let tracking_uri = config
            .export
            .tracking_uri
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("MLflow tracking URI missing"))?;
        let client = MlflowClient::new(tracking_uri)?;
        let run_name = resolve_run_name(&config.export);
        let initialization_timeout = Duration::from_secs(
            config
                .export
                .export_timeout_seconds
                .unwrap_or(DEFAULT_EXPORT_TIMEOUT_SECONDS),
        );
        let initialization_timeout_ns =
            i64::try_from(initialization_timeout.as_nanos()).unwrap_or(i64::MAX);
        let run = aiperf_core::clock::timeout(
            &clock,
            initialization_timeout_ns,
            client.create_run(&config.export, &run_name),
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "MLflow initialization timed out after {}s",
                initialization_timeout.as_secs()
            )
        })??;
        let metadata = MlflowExportMetadata::live(
            tracking_uri,
            config.export.benchmark_id.clone(),
            &run,
            unix_nanos(),
        );
        if let Err(error) = write_atomic(&config.artifact_dir, &metadata) {
            match aiperf_core::clock::timeout(
                &clock,
                config.request_timeout_ns,
                client.terminate(&run, "KILLED"),
            )
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(terminate_error)) => {
                    tracing::warn!(
                        error = %terminate_error,
                        run_id = run.run_id,
                        "failed to close MLflow run after metadata publication failure"
                    );
                }
                Err(_) => {
                    tracing::warn!(
                        run_id = run.run_id,
                        request_timeout_ns = config.request_timeout_ns,
                        "timed out closing MLflow run after metadata publication failure; remote terminal status is uncertain"
                    );
                }
            }
            return Err(error);
        }

        let queue = Arc::new(ArrayQueue::new(config.queue_capacity));
        let state = Arc::new(ProducerState::new());
        let counters = Arc::new(ProducerCounters::default());
        let wake = Arc::new(Notify::new());
        let abort = Arc::new(MlflowLiveAbortState {
            client: client.clone(),
            run: run.clone(),
            producer_state: state.clone(),
            wake: wake.clone(),
            drain_complete: AtomicBool::new(false),
            drain_notify: Notify::new(),
            termination_state: AtomicU8::new(ABORT_IDLE),
            termination_notify: Notify::new(),
            request_timeout_ns: config.request_timeout_ns,
        });
        let handle = MlflowLiveHandle {
            queue: queue.clone(),
            state: state.clone(),
            counters: counters.clone(),
            wake: wake.clone(),
        };
        let control = MlflowLiveControl {
            abort: abort.clone(),
        };
        let service = Self {
            client,
            run: run.clone(),
            queue,
            state,
            abort,
            counters,
            wake,
            max_batch_records: config.max_batch_records,
            flush_interval_ns: config.flush_interval_ns,
            request_timeout_ns: config.request_timeout_ns,
            pending: VecDeque::new(),
            cumulative: BTreeMap::new(),
            step: 0,
            last_timestamp_ms: 0,
        };
        Ok(MlflowLivePrepared {
            identity: run,
            service,
            handle,
            control,
        })
    }

    /// Drain live ingress until sealed, forcing a final delivery trial.
    ///
    /// The sealed final flush gets exactly one immediate retry on failure
    /// before the loss is reported: a scheduling-delayed first
    /// flush can BE the sealed one, and its timeout must not skip the retry
    /// the open-ingress path would have granted.
    pub async fn run(mut self, clock: Rc<dyn Clock>) -> MlflowLiveOutcome {
        let mut outcome = MlflowLiveOutcome::default();
        let mut pending_batch: Option<PendingBatch> = None;
        let mut retry_count = 0_u32;
        let mut is_retry_due = false;
        let mut is_flush_due = false;
        let mut sealed_final_retry_used = false;
        let mut next_flush_ns = clock.now_ns().saturating_add(self.flush_interval_ns);

        loop {
            self.aggregate_pending(&mut outcome);
            let is_sealed = self.state.is_sealed();
            if pending_batch.is_none()
                && !self.pending.is_empty()
                && (is_retry_due
                    || is_sealed
                    || is_flush_due
                    || self.pending.len() >= self.max_batch_records)
            {
                pending_batch = Some(self.build_batch());
                is_retry_due = false;
            }
            if is_sealed && self.pending.is_empty() && pending_batch.is_none() {
                return self.finish_outcome(outcome);
            }
            if let Some(batch) = pending_batch.take() {
                outcome.attempted_batches += 1;
                let result = {
                    let params = BTreeMap::new();
                    let tags = BTreeMap::new();
                    let delivery = self
                        .client
                        .log_batch(&self.run, &batch.metrics, &params, &tags);
                    tokio::pin!(delivery);
                    tokio::select! {
                        result = &mut delivery => result,
                        _ = clock.clone().sleep(self.request_timeout_ns) => {
                            Err(anyhow::anyhow!("native MLflow live batch timed out"))
                        }
                    }
                };
                match result {
                    Ok(()) => {
                        self.step = self.step.saturating_add(1);
                        outcome.delivered_batches += 1;
                        retry_count = 0;
                        is_flush_due = false;
                        next_flush_ns = clock.now_ns().saturating_add(self.flush_interval_ns);
                    }
                    Err(error) => {
                        tracing::warn!(error = %error, "native MLflow live delivery failed");
                        self.restore_batch(batch);
                        if is_sealed {
                            // The sealed final flush is the last delivery
                            // chance, and a scheduling-delayed first flush can
                            // BE the sealed one: give it exactly one
                            // bounded retry — immediately, since close already
                            // absorbs the request timeout — before reporting
                            // telemetry loss.
                            if sealed_final_retry_used {
                                outcome.failed_batches += 1;
                                return self.finish_outcome(outcome);
                            }
                            sealed_final_retry_used = true;
                            is_retry_due = true;
                            outcome.retry_attempts += 1;
                            continue;
                        }
                        is_retry_due = true;
                        outcome.retry_attempts += 1;
                        let delay_ns = mlflow_retry_delay_ns(retry_count);
                        retry_count = retry_count.saturating_add(1);
                        tokio::select! {
                            _ = clock.clone().sleep(delay_ns) => {},
                            _ = self.wake.notified() => {},
                        }
                    }
                }
                continue;
            }

            let delay_ns = next_flush_ns.saturating_sub(clock.now_ns()).max(0);
            tokio::select! {
                _ = self.wake.notified() => {},
                _ = clock.clone().sleep(delay_ns), if !self.pending.is_empty() => {
                    is_flush_due = true;
                },
            }
        }
    }

    fn aggregate_pending(&mut self, outcome: &mut MlflowLiveOutcome) {
        while let Some(event) = self.queue.pop() {
            let key = live_key(event.name, event.phase.as_deref());
            let value = match event.kind {
                LiveEventKind::Histogram | LiveEventKind::AbsoluteSnapshot => event.value,
                LiveEventKind::CounterDelta | LiveEventKind::GaugeDelta => {
                    let cumulative = self.cumulative.entry(key.clone()).or_default();
                    *cumulative += event.value;
                    *cumulative
                }
            };
            self.pending.push_back(PendingValue { key, value });
        }
        let limit = self.max_batch_records.saturating_mul(5);
        if self.pending.len() > limit {
            let retain = self.max_batch_records.min(self.pending.len());
            let evicted = self.pending.len() - retain;
            self.pending.drain(..evicted);
            outcome.buffer_evicted_points += evicted as u64;
            self.step = self.step.saturating_add(1);
        }
    }

    fn build_batch(&mut self) -> PendingBatch {
        let timestamp_ms = unix_millis().max(self.last_timestamp_ms.saturating_add(1));
        self.last_timestamp_ms = timestamp_ms;
        let count = self.pending.len().min(self.max_batch_records);
        let step = self.step;
        // Drain straight into the wire metrics: moving each pending key into
        // its `MlflowMetric` avoids cloning every key (and avoids holding both
        // copies for the whole request). `restore_batch` rebuilds the pending
        // points from these same metrics when delivery fails.
        let metrics = self
            .pending
            .drain(..count)
            .map(|point| MlflowMetric {
                key: point.key,
                value: point.value,
                timestamp_ms,
                step,
            })
            .collect();
        PendingBatch { metrics }
    }

    fn restore_batch(&mut self, batch: PendingBatch) {
        for metric in batch.metrics.into_iter().rev() {
            self.pending.push_front(PendingValue {
                key: metric.key,
                value: metric.value,
            });
        }
    }

    fn finish_outcome(&self, mut outcome: MlflowLiveOutcome) -> MlflowLiveOutcome {
        outcome.queue_accepted_events = self.counters.accepted.load(Ordering::Relaxed);
        outcome.queue_evicted_events = self.counters.evicted.load(Ordering::Relaxed);
        outcome.closed_rejected_events = self.counters.closed.load(Ordering::Relaxed);
        outcome.dropped_events = self.counters.dropped.load(Ordering::Relaxed);
        self.abort.mark_drained();
        outcome
    }
}

impl Drop for MlflowLiveService {
    fn drop(&mut self) {
        self.abort.mark_drained();
    }
}

fn live_key(name: &str, phase: Option<&str>) -> String {
    match phase {
        Some(phase) => format!("live.{name}.{phase}"),
        None => format!("live.{name}"),
    }
}

pub(crate) fn mlflow_retry_delay_ns(retry_count: u32) -> i64 {
    let shift = retry_count.min(30);
    1_000_000_000_i64
        .saturating_mul(1_i64 << shift)
        .min(MAX_BACKOFF_NS)
}

fn unix_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or_default()
}
