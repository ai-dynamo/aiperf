// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native OTLP live-stream composition: resolved config, run identity,
//! clock/UTC anchor, producer placement, capture/phase attachment,
//! activation, and shutdown.
//!
//! Pure attribute/normalization logic (endpoint normalization, delivery
//! policy, resource/metric attribute construction, phase-snapshot merging)
//! stays in [`crate::capture::live_streaming`] and is reused here, so composition
//! never maintains a second copy of that logic.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::distributed::WorkerGroupPartition as _;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_workloads::timing::PhaseStats;
use anyhow::{Context, Result, anyhow, ensure};
use parking_lot::Mutex;
use tokio::task::JoinHandle;

use aiperf_core::clock::Clock;
use aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan;
use {
    crate::capture::live_streaming::CounterRegressionTracker,
    crate::capture::live_streaming::LiveResultsSink,
    crate::capture::live_streaming::live_endpoint_config,
    crate::capture::live_streaming::merge_phase_snapshots,
    crate::capture::live_streaming::native_otel_delivery_policy,
    crate::capture::live_streaming::native_otel_endpoint,
    crate::capture::live_streaming::native_otel_metric_attributes,
    crate::capture::live_streaming::native_otel_phase_snapshot,
    crate::capture::live_streaming::native_otel_resource_attributes,
};

/// Shutdown drain budget for the native OTLP task once sealed (composition owns shutdown).
const NATIVE_OTEL_FINAL_DRAIN_TIMEOUT_NS: i64 = 30_000_000_000;

fn native_otel_remaining_shutdown_ns(deadline_ns: i64, now_ns: i64) -> i64 {
    deadline_ns.saturating_sub(now_ns).max(0)
}

type NativeOtelProducer = aiperf_results::export::otel::stream::OtelProducer<
    aiperf_results::export::otel::stream::LiveStreamEvent,
>;
type PhaseSnapshot = Option<(PhaseStats, i64)>;
type WorkerPhaseSnapshots = BTreeMap<(usize, String), Vec<PhaseSnapshot>>;

struct NativeOtelPhaseAggregator {
    producer: NativeOtelProducer,
    snapshots: Mutex<WorkerPhaseSnapshots>,
    regressions: Mutex<CounterRegressionTracker>,
    worker_count: usize,
}

impl NativeOtelPhaseAggregator {
    fn new(producer: NativeOtelProducer, worker_count: usize) -> Self {
        Self {
            producer,
            snapshots: Mutex::new(BTreeMap::new()),
            regressions: Mutex::new(CounterRegressionTracker::default()),
            worker_count,
        }
    }

    fn emit_record(&self, record: aiperf_core::model::metrics::RecordIngest) {
        let _ = self.producer.emit_record(record);
    }

    fn emit(
        &self,
        worker_id: usize,
        stats: &PhaseStats,
        observed_at_ns: i64,
        run_origin_ns: i64,
    ) -> aiperf_results::export::otel::stream::LivePhaseSnapshot {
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
        let snapshot = native_otel_phase_snapshot(&merged.0, merged.1, run_origin_ns);
        let _ = self.producer.emit_phase(snapshot.clone());
        snapshot
    }
}

/// One native OTLP producer reserved for each thread-per-core worker.
pub struct NativeOtelWorkerProducers {
    producers: Vec<Mutex<Option<NativeOtelProducer>>>,
    phase_aggregator: Arc<NativeOtelPhaseAggregator>,
    stream_metrics_enabled: bool,
    stream_timing_enabled: bool,
}

impl NativeOtelWorkerProducers {
    fn new(
        producers: Vec<NativeOtelProducer>,
        phase_aggregator: Arc<NativeOtelPhaseAggregator>,
        stream_metrics_enabled: bool,
        stream_timing_enabled: bool,
    ) -> Self {
        Self {
            producers: producers
                .into_iter()
                .map(|producer| Mutex::new(Some(producer)))
                .collect(),
            phase_aggregator,
            stream_metrics_enabled,
            stream_timing_enabled,
        }
    }

    /// Transfer the producer reserved for `worker_id` into its local reactor.
    pub fn take(&self, worker_id: usize) -> Option<NativeOtelProducer> {
        self.producers
            .get(worker_id)
            .and_then(|producer| producer.lock().take())
    }

    pub fn take_sink(&self, worker_id: usize) -> Option<Rc<dyn LiveResultsSink>> {
        self.take(worker_id).map(|producer| {
            Rc::new(NativeOtelResultsSink::with_phase_aggregator(
                vec![producer],
                self.phase_aggregator.clone(),
                worker_id,
                self.stream_metrics_enabled,
                self.stream_timing_enabled,
            )) as Rc<dyn LiveResultsSink>
        })
    }
}

struct NativeOtelResultsSink {
    producers: Vec<NativeOtelProducer>,
    phase_aggregator: Arc<NativeOtelPhaseAggregator>,
    worker_id: usize,
    next_producer: Cell<usize>,
    stream_metrics_enabled: bool,
    stream_timing_enabled: bool,
}

impl NativeOtelResultsSink {
    fn with_phase_aggregator(
        producers: Vec<NativeOtelProducer>,
        phase_aggregator: Arc<NativeOtelPhaseAggregator>,
        worker_id: usize,
        stream_metrics_enabled: bool,
        stream_timing_enabled: bool,
    ) -> Self {
        Self {
            producers,
            phase_aggregator,
            worker_id,
            next_producer: Cell::new(0),
            stream_metrics_enabled,
            stream_timing_enabled,
        }
    }
}

impl NativeOtelResultsSink {
    // Deliberately not named `emit_ingest`: `LiveResultsSink` declares a
    // same-named method taking a reference, and resolution by argument type
    // alone would turn an inherent-signature change into silent recursion.
    fn dispatch_ingest(&self, record: aiperf_core::model::metrics::RecordIngest) {
        if let Some(producer) = self.producers.get(self.next_producer.get()) {
            self.next_producer
                .set((self.next_producer.get() + 1) % self.producers.len());
            let _ = producer.emit_record(record);
        } else {
            self.phase_aggregator.emit_record(record);
        }
    }

    fn emit_phase_snapshot(&self, stats: &PhaseStats, observed_at_ns: i64, run_origin_ns: i64) {
        self.phase_aggregator
            .emit(self.worker_id, stats, observed_at_ns, run_origin_ns);
    }
}

impl LiveResultsSink for NativeOtelResultsSink {
    fn emit_record(&self, record: &CapturedRecord) {
        if self.stream_metrics_enabled {
            self.dispatch_ingest(record.ingest.clone());
        }
    }

    fn emit_ingest(&self, record: &aiperf_core::model::metrics::RecordIngest) {
        if self.stream_metrics_enabled {
            self.dispatch_ingest(record.clone());
        }
    }

    fn emit_phase(&self, stats: &PhaseStats, observed_at_ns: i64, run_origin_ns: i64) {
        if self.stream_timing_enabled {
            self.emit_phase_snapshot(stats, observed_at_ns, run_origin_ns);
        }
    }
}

/// Where live OTLP's record timestamps sit in wall-clock time: the run's single
/// UTC anchor (captured once in sidecar preparation) and the origin the
/// streamed timestamps are measured from.
#[derive(Debug, Clone, Copy)]
pub struct OtelRunTimeline {
    pub anchor: aiperf_core::clock::UtcMonotonicAnchor,
    pub origin_ns: i64,
}

pub struct NativeOtelLiveStreamingRun {
    service: RefCell<Option<aiperf_results::export::otel::stream::OtelStreamService>>,
    control: aiperf_results::export::otel::stream::OtelStreamControl,
    sink: Rc<NativeOtelResultsSink>,
    worker_producers: RefCell<Option<NativeOtelWorkerProducers>>,
    task: RefCell<Option<JoinHandle<aiperf_results::export::otel::stream::OtelStreamOutcome>>>,
    shutdown_deadline_ns: RefCell<Option<i64>>,
    shutdown_budget_starts_at_release: Cell<bool>,
    clock: Rc<dyn Clock>,
}

impl NativeOtelLiveStreamingRun {
    /// Construct the run's live service through the statically registered
    /// [`OtelLiveServiceFactory`](aiperf_results::export::otel::OtelLiveServiceFactory)
    /// capability rather than calling the service constructor directly, so
    /// validation and execution resolve OTLP through the same registration.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        factory: &dyn aiperf_results::export::otel::OtelLiveServiceFactory,
        spec: &aiperf_core::protocol::protocol_dto::LiveStreamingSpec,
        clock: Rc<dyn Clock>,
        timeline: OtelRunTimeline,
        resource_attributes: BTreeMap<String, String>,
        endpoint_urls: &[String],
        worker_count: usize,
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    ) -> Result<Self> {
        ensure!(
            !clock.is_virtual(),
            "native live OTLP does not support virtual-clock runs; {}",
            crate::capture::execute::VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY
        );
        let metrics_url = spec
            .otel
            .metrics_url
            .as_deref()
            .ok_or_else(|| anyhow!("native live OTLP requires otel.metrics_url"))?;
        let endpoint = native_otel_endpoint(metrics_url)?;
        let delivery = native_otel_delivery_policy(&spec.otel)?;
        let producer_count = worker_count
            .checked_add(1)
            .ok_or_else(|| anyhow!("native OTLP worker producer count overflow"))?;
        let (service, control, mut producers) = factory
            .prepare(
                aiperf_results::export::otel::stream::OtelStreamConfig {
                    run_capabilities,
                    endpoint,
                    max_buffered_records: spec.buffer_capacity,
                    delivery,
                },
                timeline.anchor,
                timeline.origin_ns,
                producer_count,
            )
            .context("preparing native live OTLP ingress")?;
        let phase_producer = producers
            .pop()
            .ok_or_else(|| anyhow!("native OTLP did not allocate a coordinator producer"))?;
        let metric_attributes =
            native_otel_metric_attributes(&resource_attributes, &spec.otel, endpoint_urls);
        let mut phase_attributes = metric_attributes.clone();
        if let Some(model) = resource_attributes.get("aiperf.model.name") {
            phase_attributes.insert("gen_ai.request.model".to_string(), model.clone());
        }
        let service = service
            .with_resource_attributes(resource_attributes)
            .with_metric_attributes(metric_attributes)
            .with_phase_attributes(phase_attributes);
        let phase_aggregator =
            Arc::new(NativeOtelPhaseAggregator::new(phase_producer, worker_count));
        Ok(Self {
            service: RefCell::new(Some(service)),
            control,
            sink: Rc::new(NativeOtelResultsSink::with_phase_aggregator(
                Vec::new(),
                phase_aggregator.clone(),
                0,
                spec.otel.stream_metrics_enabled,
                spec.otel.stream_timing_enabled,
            )),
            worker_producers: RefCell::new(Some(NativeOtelWorkerProducers::new(
                producers,
                phase_aggregator,
                spec.otel.stream_metrics_enabled,
                spec.otel.stream_timing_enabled,
            ))),
            task: RefCell::new(None),
            shutdown_deadline_ns: RefCell::new(None),
            shutdown_budget_starts_at_release: Cell::new(false),
            clock,
        })
    }

    pub fn sink(&self) -> Rc<dyn LiveResultsSink> {
        self.sink.clone()
    }

    /// Transfer the worker-reserved producers before worker threads start.
    pub fn take_worker_producers(&self) -> Result<NativeOtelWorkerProducers> {
        self.worker_producers
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow!("native OTLP worker producers were already transferred"))
    }

    pub fn activate(&self) {
        let Some(service) = self.service.borrow_mut().take() else {
            return;
        };
        let clock = self.clock.clone();
        let task = tokio::task::spawn_local(async move { service.run(clock).await });
        *self.task.borrow_mut() = Some(task);
    }

    pub fn force_seal(&self) {
        let now_ns = self.clock.now_ns();
        let deadline_ns = *self
            .shutdown_deadline_ns
            .borrow_mut()
            .get_or_insert_with(|| now_ns.saturating_add(NATIVE_OTEL_FINAL_DRAIN_TIMEOUT_NS));
        self.control.force_seal(Some(deadline_ns));
    }

    /// Seal a worker group's producers without charging artifact upload or
    /// authenticated report-release waiting against the final delivery budget.
    #[cfg(feature = "distributed")]
    pub fn seal_waiting_for_report_commit(&self) {
        self.shutdown_budget_starts_at_release.set(true);
        self.control.force_seal(None);
    }

    pub async fn release_after_report_commit(&self) {
        // Single-process finalization already armed this at force_seal; worker
        // groups first arm it here, after uploads and authenticated release.
        self.force_seal();
        self.control.release_after_report_commit();
        let Some(task) = self.task.borrow_mut().take() else {
            return;
        };
        self.await_shutdown(task).await;
    }

    /// Await the native OTLP task to a terminal outcome (or the shutdown
    /// budget, whichever comes first). A returned outcome logs structured totals;
    /// task failure or hard abort logs a warning without task-local loss totals.
    async fn await_shutdown(
        &self,
        mut task: JoinHandle<aiperf_results::export::otel::stream::OtelStreamOutcome>,
    ) {
        let clock = self.clock.clone();
        let deadline_ns = self
            .shutdown_deadline_ns
            .borrow_mut()
            .take()
            .unwrap_or_else(|| {
                clock
                    .now_ns()
                    .saturating_add(NATIVE_OTEL_FINAL_DRAIN_TIMEOUT_NS)
            });
        let remaining_ns = native_otel_remaining_shutdown_ns(deadline_ns, clock.now_ns());
        tokio::select! {
            result = &mut task => match result {
                Ok(outcome) => log_native_otel_shutdown_outcome(&outcome),
                Err(error) => tracing::warn!(error = %error, "native OTLP live stream task failed"),
            },
            _ = clock.sleep(remaining_ns) => {
                task.abort();
                let _ = task.await;
                tracing::warn!(
                    timeout_seconds = remaining_ns as f64 / 1_000_000_000.0,
                    "native OTLP final drain exceeded its shutdown budget"
                );
            },
        }
    }

    pub async fn abort(&self) {
        if self.shutdown_budget_starts_at_release.get() {
            // No authenticated release means no new delivery allowance on
            // timeout or upload/partition failure. Preserve an already armed budget.
            self.shutdown_deadline_ns
                .borrow_mut()
                .get_or_insert(self.clock.now_ns());
        }
        self.force_seal();
        self.control.abandon();
        let Some(task) = self.task.borrow_mut().take() else {
            return;
        };
        self.await_shutdown(task).await;
    }
}

/// Log the native OTLP service's process totals exactly once at shutdown:
/// `warn!` when any loss or failure total is nonzero, `debug!` otherwise —
/// this line must never be silent (all-zero loss and failure totals log at
/// `debug!`, not end-user `info!`).
fn log_native_otel_shutdown_outcome(
    outcome: &aiperf_results::export::otel::stream::OtelStreamOutcome,
) {
    let has_loss_or_failure = outcome.queue_evicted_events > 0
        || outcome.queue_evicted_observations > 0
        || outcome.closed_rejected_events > 0
        || outcome.encode_rejected_points > 0
        || outcome.permanently_failed_batches > 0
        || outcome.rejected_data_points > 0
        || outcome.abandoned_before_release > 0;
    if has_loss_or_failure {
        tracing::warn!(
            projected_events = outcome.projected_events,
            projected_observations = outcome.projected_observations,
            queue_accepted_events = outcome.queue_accepted_events,
            queue_evicted_events = outcome.queue_evicted_events,
            queue_evicted_observations = outcome.queue_evicted_observations,
            closed_rejected_events = outcome.closed_rejected_events,
            aggregated_events = outcome.aggregated_events,
            aggregated_observations = outcome.aggregated_observations,
            encode_rejected_points = outcome.encode_rejected_points,
            attempted_batches = outcome.attempted_batches,
            delivered_batches = outcome.delivered_batches,
            retry_attempts = outcome.retry_attempts,
            permanently_failed_batches = outcome.permanently_failed_batches,
            rejected_data_points = outcome.rejected_data_points,
            abandoned_before_release = outcome.abandoned_before_release,
            "native OTLP live stream stopped with telemetry loss"
        );
    } else {
        tracing::debug!(
            projected_events = outcome.projected_events,
            projected_observations = outcome.projected_observations,
            queue_accepted_events = outcome.queue_accepted_events,
            queue_evicted_events = outcome.queue_evicted_events,
            queue_evicted_observations = outcome.queue_evicted_observations,
            closed_rejected_events = outcome.closed_rejected_events,
            aggregated_events = outcome.aggregated_events,
            aggregated_observations = outcome.aggregated_observations,
            encode_rejected_points = outcome.encode_rejected_points,
            attempted_batches = outcome.attempted_batches,
            delivered_batches = outcome.delivered_batches,
            retry_attempts = outcome.retry_attempts,
            permanently_failed_batches = outcome.permanently_failed_batches,
            rejected_data_points = outcome.rejected_data_points,
            abandoned_before_release = outcome.abandoned_before_release,
            "native OTLP live stream stopped"
        );
    }
}

pub fn native_otel_resource_attributes_for_run(
    benchmark_id: &str,
    models: &aiperf_core::protocol::protocol_dto::ModelsSpec,
    endpoint: &CanonicalEndpointPlan,
    spec: &aiperf_core::protocol::protocol_dto::LiveStreamingSpec,
) -> Result<BTreeMap<String, String>> {
    let endpoint = live_endpoint_config(endpoint)?;
    let worker_group = aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env()
        .map(|partition| (partition.worker_group_id(), partition.worker_group_count()));
    Ok(native_otel_resource_attributes(
        benchmark_id,
        endpoint.endpoint_id,
        models.items.iter().map(|model| model.name.as_str()),
        worker_group,
        &spec.otel.custom_resource_attributes,
    ))
}

/// Resolve the run's target endpoint URLs, reusing the same resolution
/// [`native_otel_resource_attributes_for_run`] uses for `aiperf.endpoint.type`,
/// for provider hostname inference.
pub fn native_otel_endpoint_urls_for_run(endpoint: &CanonicalEndpointPlan) -> Result<Vec<String>> {
    Ok(live_endpoint_config(endpoint)?.urls.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use aiperf_workloads::timing::PhaseConfig;

    #[test]
    fn native_otel_shutdown_budget_starts_at_force_seal() {
        assert_eq!(native_otel_remaining_shutdown_ns(10_000, 2_000), 8_000);
        assert_eq!(native_otel_remaining_shutdown_ns(10_000, 12_000), 0);
    }

    #[cfg(feature = "distributed")]
    #[tokio::test(start_paused = true)]
    async fn native_otel_unreleased_worker_abort_has_no_fresh_drain_allowance() {
        struct AbortClock {
            now_ns: Cell<i64>,
            sleeps: RefCell<Vec<i64>>,
        }
        impl Clock for AbortClock {
            fn now_ns(&self) -> i64 {
                self.now_ns.get()
            }
            fn sleep(
                self: Rc<Self>,
                duration_ns: i64,
            ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
                self.sleeps.borrow_mut().push(duration_ns);
                Box::pin(async move {
                    if duration_ns > 0 {
                        std::future::pending::<()>().await;
                    }
                    tokio::task::yield_now().await;
                })
            }

            fn drive(
                self: std::rc::Rc<Self>,
                body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
            ) -> aiperf_core::clock::RunOutcome {
                aiperf_core::clock::drive_local(body)
            }
        }
        tokio::task::LocalSet::new()
            .run_until(async {
                for (failure, elapsed_ns) in [
                    ("immediate abandonment", 0),
                    ("abandonment after release budget elapsed", 61_000_000_000),
                ] {
                    let clock = Rc::new(AbortClock {
                        now_ns: Cell::new(0),
                        sleeps: RefCell::new(Vec::new()),
                    });
                    let spec = aiperf_core::protocol::protocol_dto::LiveStreamingSpec {
                        buffer_capacity: 2,
                        otel: aiperf_core::protocol::protocol_dto::OTelStreamingSpec {
                            metrics_url: Some("http://127.0.0.1:9/v1/metrics".into()),
                            stream_metrics_enabled: true,
                            stream_timing_enabled: false,
                            custom_resource_attributes: Default::default(),
                            gen_ai_provider: None,
                            max_batch_records: Some(1),
                            flush_interval_seconds: Some(1.0),
                            request_timeout_seconds: Some(10.0),
                        },
                    };
                    let run = NativeOtelLiveStreamingRun::prepare(
                        &aiperf_results::export::otel::BuiltinOtelLiveServiceFactory,
                        &spec,
                        clock.clone(),
                        OtelRunTimeline {
                            anchor: aiperf_core::clock::UtcMonotonicAnchor::new(1_000_000, 0, 0)
                                .unwrap(),
                            origin_ns: 0,
                        },
                        BTreeMap::new(),
                        &[],
                        1,
                        aiperf_core::model::metrics::capabilities::Capabilities::all(),
                    )
                    .unwrap();
                    run.seal_waiting_for_report_commit();
                    clock.now_ns.set(elapsed_ns);
                    let task = tokio::task::spawn_local(std::future::pending());
                    let abort = task.abort_handle();
                    *run.task.borrow_mut() = Some(task);
                    let watchdog: Rc<dyn Clock> =
                        aiperf_core::clock::test_util::paused_clock::PausedClock::new();
                    aiperf_core::clock::timeout(&watchdog, 1_000_000_000, run.abort())
                        .await
                        .unwrap_or_else(|_| {
                            panic!("{failure} must not add a fresh delivery budget")
                        });
                    assert_eq!(*clock.sleeps.borrow(), vec![0], "{failure}");
                    assert!(
                        abort.is_finished(),
                        "{failure} must retire the blocked OTLP task"
                    );
                    assert!(run.task.borrow().is_none());
                }
            })
            .await;
    }

    #[test]
    fn native_otel_prepare_rejects_virtual_clocks() {
        let spec = aiperf_core::protocol::protocol_dto::LiveStreamingSpec {
            buffer_capacity: 1,
            otel: aiperf_core::protocol::protocol_dto::OTelStreamingSpec {
                metrics_url: Some("http://collector.test/v1/metrics".into()),
                stream_metrics_enabled: true,
                stream_timing_enabled: false,
                custom_resource_attributes: Default::default(),
                gen_ai_provider: None,
                max_batch_records: None,
                flush_interval_seconds: None,
                request_timeout_seconds: None,
            },
        };
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());

        let error = NativeOtelLiveStreamingRun::prepare(
            &aiperf_results::export::otel::BuiltinOtelLiveServiceFactory,
            &spec,
            clock,
            OtelRunTimeline {
                anchor: aiperf_core::clock::UtcMonotonicAnchor::new(1_000_000, 0, 0).unwrap(),
                origin_ns: 0,
            },
            BTreeMap::new(),
            &[],
            1,
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
        )
        .err()
        .unwrap();

        let message = format!("{error:#}");
        assert!(message.contains("virtual-clock"), "{message}");
        assert!(
            message.contains(crate::capture::execute::VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY),
            "the refusal must name the real-clock remedy: {message}"
        );
    }

    #[test]
    fn native_otel_phase_aggregator_sums_latest_worker_snapshots() {
        let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000_000, 0, 0).unwrap();
        let (mut service, _control, mut producers) =
            aiperf_results::export::otel::stream::OtelStreamService::prepare(
                aiperf_results::export::otel::stream::OtelStreamConfig {
                    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(
                    ),
                    endpoint: url::Url::parse("http://collector.test/v1/metrics").unwrap(),
                    max_buffered_records: 4,
                    delivery: Default::default(),
                },
                anchor,
                0,
                1,
            )
            .unwrap();
        let aggregator = NativeOtelPhaseAggregator::new(producers.pop().unwrap(), 2);
        let mut first = phase_snapshot();
        first.requests_sent = 3;
        first.requests_completed = 2;
        first.in_flight_requests = 1;
        let mut second = phase_snapshot();
        second.requests_sent = 5;
        second.requests_completed = 4;
        second.in_flight_requests = 1;

        let first_merged = aggregator.emit(0, &first, 10, 0);
        let merged = aggregator.emit(1, &second, 20, 0);

        assert_eq!(first_merged.requests_sent, 3);
        assert_eq!(merged.requests_sent, 8);
        assert_eq!(merged.requests_completed, 6);
        assert_eq!(merged.in_flight_requests, 2);
        assert_eq!(merged.observed_at_ns, 20);
        assert_eq!(service.aggregate_pending(), 2);
    }

    fn phase_snapshot() -> PhaseStats {
        let config = PhaseConfig::new(
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
            aiperf_workloads::timing::StopConfig::default(),
        );
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let mut lifecycle = aiperf_workloads::timing::PhaseLifecycle::new(clock, &config);
        lifecycle.start().unwrap();
        PhaseStats::snapshot(
            &config,
            &lifecycle,
            &aiperf_workloads::timing::PhaseProgress::new(config.stop),
        )
    }

    #[test]
    fn native_otel_dedicates_one_producer_to_each_worker() {
        let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000_000, 0, 0).unwrap();
        let (mut service, _control, mut producers) =
            aiperf_results::export::otel::stream::OtelStreamService::prepare(
                aiperf_results::export::otel::stream::OtelStreamConfig {
                    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(
                    ),
                    endpoint: url::Url::parse("http://collector.test/v1/metrics").unwrap(),
                    max_buffered_records: 3,
                    delivery: Default::default(),
                },
                anchor,
                0,
                3,
            )
            .unwrap();
        let phase_aggregator =
            Arc::new(NativeOtelPhaseAggregator::new(producers.pop().unwrap(), 2));
        let workers = NativeOtelWorkerProducers::new(producers, phase_aggregator, true, false);
        let record = aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1_000_000_000,
            aiperf_core::model::metrics::Phase::Profiling,
        );

        assert_eq!(
            workers.take(0).unwrap().emit_record(record.clone()),
            aiperf_results::export::otel::stream::EmitDisposition::Accepted
        );
        assert_eq!(
            workers.take(1).unwrap().emit_record(record),
            aiperf_results::export::otel::stream::EmitDisposition::Accepted
        );
        assert!(workers.take(0).is_none());
        assert_eq!(service.aggregate_pending(), 2);
    }

    #[test]
    fn native_otel_sink_emits_terminal_records_to_the_prepared_service() {
        let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000_000, 0, 0).unwrap();
        let (mut service, _control, mut producers) =
            aiperf_results::export::otel::stream::OtelStreamService::prepare(
                aiperf_results::export::otel::stream::OtelStreamConfig {
                    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(
                    ),
                    endpoint: url::Url::parse("http://collector.test/v1/metrics").unwrap(),
                    max_buffered_records: 2,
                    delivery: Default::default(),
                },
                anchor,
                0,
                2,
            )
            .unwrap();
        let phase_aggregator =
            Arc::new(NativeOtelPhaseAggregator::new(producers.pop().unwrap(), 1));
        let sink = NativeOtelResultsSink::with_phase_aggregator(
            producers,
            phase_aggregator,
            0,
            true,
            false,
        );
        let record = CapturedRecord {
            uuid: uuid::Uuid::nil(),
            x_correlation_id: String::new(),
            output: Default::default(),
            raw: None,
            ingest: aiperf_core::model::metrics::RecordIngest::minimal(
                0,
                1_000_000_000,
                aiperf_core::model::metrics::Phase::Profiling,
            ),
        };

        sink.emit_record(&record);

        assert_eq!(service.aggregate_pending(), 1);
    }
}
