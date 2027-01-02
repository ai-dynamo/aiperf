// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded native OTLP ingress lanes.

use std::collections::BTreeMap;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::live::{
    FALLBACK_BOUNDARIES, LiveMetric, LiveTokenType, NANOSECOND_FALLBACK_BOUNDARIES,
    fallback_histogram_name, project_record,
};
use aiperf_core::model::metrics::{Phase, RecordIngest, record_worker_id};
use crossbeam_queue::ArrayQueue;
use hyper::body::Bytes;
use prost::Message as _;
use tokio::sync::Notify;

/// Result of a nonblocking lane push.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PushResult<T> {
    /// The event was queued without displacing pending work.
    Accepted,
    /// The new event replaced the oldest pending event.
    Evicted(T),
}

/// A bounded drop-oldest producer lane.
pub(crate) struct BoundedLane<T> {
    queue: ArrayQueue<T>,
}

impl<T> BoundedLane<T> {
    /// Construct a lane with a positive event capacity.
    pub(crate) fn new(capacity: usize) -> Result<Self, LaneError> {
        if capacity == 0 {
            return Err(LaneError::ZeroCapacity);
        }
        Ok(Self {
            queue: ArrayQueue::new(capacity),
        })
    }

    /// Queue `event`, evicting the oldest pending event when full.
    pub(crate) fn push(&self, event: T) -> PushResult<T> {
        match self.queue.force_push(event) {
            Some(evicted) => PushResult::Evicted(evicted),
            None => PushResult::Accepted,
        }
    }

    /// Dequeue the oldest pending event.
    pub(crate) fn pop(&self) -> Option<T> {
        self.queue.pop()
    }
}

/// Result of a native OTLP producer emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmitDisposition {
    /// The event was added without displacing pending work.
    Accepted,
    /// The event replaced older pending work.
    Evicted,
    /// The producer was already sealed.
    Closed,
    /// The event projected no eligible observation, so nothing was enqueued.
    Dropped,
}

/// A lock-free close bit and active-emitter count.
pub(crate) struct ProducerState {
    value: AtomicUsize,
}

impl ProducerState {
    const CLOSED: usize = 1 << (usize::BITS - 1);
    const ACTIVE_MASK: usize = Self::CLOSED - 1;

    /// Start open with no active emitters.
    pub(crate) const fn new() -> Self {
        Self {
            value: AtomicUsize::new(0),
        }
    }

    /// Acquire an emitter slot unless close has already linearized.
    pub(crate) fn acquire_emit(&self) -> bool {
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

    /// Release a previously acquired emitter slot.
    pub(crate) fn release_emit(&self) {
        self.value.fetch_sub(1, Ordering::Release);
    }

    /// Prevent future emitter-slot acquisition.
    pub(crate) fn close(&self) {
        self.value.fetch_or(Self::CLOSED, Ordering::AcqRel);
    }

    /// Whether close has linearized and every admitted emitter completed.
    pub(crate) fn is_sealed(&self) -> bool {
        self.value.load(Ordering::Acquire) == Self::CLOSED
    }
}

/// Loss and projection accounting for one bounded OTLP lane.
#[derive(Default)]
struct ProducerCounters {
    accepted_events: AtomicU64,
    evicted_events: AtomicU64,
    evicted_observations: AtomicU64,
    closed_rejected_events: AtomicU64,
    projected_events: AtomicU64,
    projected_observations: AtomicU64,
}

/// Nonblocking producer for one bounded OTLP lane.
pub struct OtelProducer<T> {
    lane: Arc<BoundedLane<T>>,
    state: Arc<ProducerState>,
    counters: Arc<ProducerCounters>,
    wake: Arc<Notify>,
    run_capabilities: Capabilities,
}

impl<T> OtelProducer<T> {
    /// Associate a producer with `lane`.
    #[cfg(test)]
    pub(crate) fn new(lane: Arc<BoundedLane<T>>) -> Self {
        Self::with_state(
            lane,
            Arc::new(ProducerState::new()),
            Arc::new(ProducerCounters::default()),
            Arc::new(Notify::new()),
            Capabilities::all(),
        )
    }

    fn with_state(
        lane: Arc<BoundedLane<T>>,
        state: Arc<ProducerState>,
        counters: Arc<ProducerCounters>,
        wake: Arc<Notify>,
        run_capabilities: Capabilities,
    ) -> Self {
        Self {
            lane,
            state,
            counters,
            wake,
            run_capabilities,
        }
    }

    /// Emit one event without waiting for capacity or consumer progress.
    #[cfg(test)]
    pub(crate) fn emit(&self, event: T) -> EmitDisposition {
        self.emit_with_eviction(event).0
    }

    /// Emit one event, returning any displaced pending event for the caller
    /// to account for (e.g. counting its projected observations as evicted).
    fn emit_with_eviction(&self, event: T) -> (EmitDisposition, Option<T>) {
        if !self.state.acquire_emit() {
            self.counters
                .closed_rejected_events
                .fetch_add(1, Ordering::Relaxed);
            return (EmitDisposition::Closed, None);
        }
        let (disposition, evicted) = match self.lane.push(event) {
            PushResult::Accepted => (EmitDisposition::Accepted, None),
            PushResult::Evicted(evicted) => (EmitDisposition::Evicted, Some(evicted)),
        };
        self.counters
            .accepted_events
            .fetch_add(1, Ordering::Relaxed);
        if disposition == EmitDisposition::Evicted {
            self.counters.evicted_events.fetch_add(1, Ordering::Relaxed);
        }
        self.state.release_emit();
        self.wake.notify_one();
        (disposition, evicted)
    }

    /// Prevent subsequent events from entering the lane.
    pub(crate) fn close(&self) {
        self.state.close();
        self.wake.notify_one();
    }

    /// Whether close has linearized and no emitter retains a lane slot.
    #[cfg(test)]
    pub(crate) fn is_sealed(&self) -> bool {
        self.state.is_sealed()
    }
}

impl<T> Drop for OtelProducer<T> {
    fn drop(&mut self) {
        self.close();
    }
}

impl OtelProducer<LiveStreamEvent> {
    /// Emit one terminal record for later projection and aggregation.
    pub fn emit_record(&self, record: RecordIngest) -> EmitDisposition {
        self.emit_projected(LiveStreamEvent::record(record, self.run_capabilities))
    }

    /// Emit one coordinator-aggregated phase snapshot for later projection.
    pub fn emit_phase(&self, snapshot: LivePhaseSnapshot) -> EmitDisposition {
        self.emit_projected(LiveStreamEvent::phase(snapshot))
    }

    /// Emit one already-counted ingress event, and account for displaced
    /// observations when the emission evicts pending work.
    fn emit_projected(&self, event: LiveStreamEvent) -> EmitDisposition {
        let observations = event.observations();
        // An event with no eligible values enqueues nothing. Admitting
        // it would advance the accumulator's freshness without adding a series,
        // leaving the consumer with unflushed work that can never encode. It is
        // counted at no boundary, so `projected_events` stays exactly
        // `queue_accepted_events + closed_rejected_events`.
        if observations == 0 {
            return EmitDisposition::Dropped;
        }
        self.counters
            .projected_events
            .fetch_add(1, Ordering::Relaxed);
        self.counters
            .projected_observations
            .fetch_add(observations as u64, Ordering::Relaxed);
        let (disposition, evicted) = self.emit_with_eviction(event);
        if let Some(evicted) = evicted {
            let evicted_observations = evicted.observations() as u64;
            self.counters
                .evicted_observations
                .fetch_add(evicted_observations, Ordering::Relaxed);
        }
        disposition
    }
}

/// Project the OTLP record population identically at ingress and accumulation.
fn project_otel_record(
    run_capabilities: Capabilities,
    record: &RecordIngest,
    mut emit: impl FnMut(aiperf_core::model::metrics::live::LiveObservation),
) {
    use aiperf_core::model::metrics::catalog::spec_for;
    use aiperf_core::model::report::metric_tag::MetricTagId;

    let caps = Capabilities::of_record(run_capabilities, record);
    project_record(record, |observation| {
        let streaming_tag = match observation.metric {
            LiveMetric::TimeToFirstChunk => Some(MetricTagId::TimeToFirstToken),
            LiveMetric::TimePerOutputChunk => Some(MetricTagId::InterTokenLatency),
            _ => None,
        };
        if streaming_tag.is_none_or(|tag| caps.contains(spec_for(tag).applies)) {
            emit(observation);
        }
    });
}

/// Validated native OTLP delivery policy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OtelDeliveryPolicy {
    /// Maximum queued events merged before an active-run export.
    pub max_batch_records: usize,
    /// Maximum monotonic interval between active-run exports.
    pub flush_interval_ns: i64,
    /// Maximum monotonic duration for one collector request.
    pub request_timeout_ns: i64,
}

/// Accepted range ceiling for `max_batch_records`.
pub const MAX_BATCH_RECORDS_LIMIT: usize = 1_000_000;
const MIN_FLUSH_INTERVAL_NS: i64 = 100_000_000;
const MAX_FLUSH_INTERVAL_NS: i64 = 60_000_000_000;
const MIN_REQUEST_TIMEOUT_NS: i64 = 100_000_000;
const MAX_REQUEST_TIMEOUT_NS: i64 = 300_000_000_000;

impl Default for OtelDeliveryPolicy {
    fn default() -> Self {
        Self {
            max_batch_records: 500,
            flush_interval_ns: 2_000_000_000,
            request_timeout_ns: 10_000_000_000,
        }
    }
}

impl OtelDeliveryPolicy {
    /// Validate the resolved bounds used by the native service.
    pub fn new(
        max_batch_records: usize,
        flush_interval_ns: i64,
        request_timeout_ns: i64,
    ) -> anyhow::Result<Self> {
        let policy = Self {
            max_batch_records,
            flush_interval_ns,
            request_timeout_ns,
        };
        policy.validate()?;
        Ok(policy)
    }

    fn validate(&self) -> anyhow::Result<()> {
        // Accepted ranges. Ceilings matter as much as floors: a
        // flush interval longer than the run silently disables live streaming.
        if !(1..=MAX_BATCH_RECORDS_LIMIT).contains(&self.max_batch_records) {
            anyhow::bail!("OTLP max_batch_records must be between 1 and {MAX_BATCH_RECORDS_LIMIT}");
        }
        if !(MIN_FLUSH_INTERVAL_NS..=MAX_FLUSH_INTERVAL_NS).contains(&self.flush_interval_ns) {
            anyhow::bail!("OTLP flush_interval must be between 0.1 and 60 seconds");
        }
        if !(MIN_REQUEST_TIMEOUT_NS..=MAX_REQUEST_TIMEOUT_NS).contains(&self.request_timeout_ns) {
            anyhow::bail!("OTLP request_timeout must be between 0.1 and 300 seconds");
        }
        Ok(())
    }
}

/// Validated native OTLP streaming policy.
pub struct OtelStreamConfig {
    /// Normalized OTLP/HTTP metrics endpoint.
    pub endpoint: url::Url,
    /// Process-wide terminal-record ingress budget.
    pub max_buffered_records: usize,
    /// Delivery bounds after authoring-time resolution.
    pub delivery: OtelDeliveryPolicy,
    /// Run-level metric eligibility resolved from the actual endpoint configuration.
    pub run_capabilities: Capabilities,
}

/// Return the next clock-driven retry delay for one failed OTLP batch.
pub(crate) fn otel_retry_delay_ns(attempt: u8) -> Option<i64> {
    const BASE_DELAY_NS: i64 = 200_000_000;
    const RETRY_LIMIT: u8 = 5;

    (attempt < RETRY_LIMIT).then(|| BASE_DELAY_NS << attempt)
}

/// Return the remaining duration until the fixed flush deadline.
pub(crate) fn next_otel_flush_delay_ns(now_ns: i64, deadline_ns: i64) -> i64 {
    deadline_ns.saturating_sub(now_ns).max(0)
}

/// Return a bounded collector diagnostic suitable for structured logs: control
/// characters other than tab and CR/LF, and the terminal format set (Cf/Zl/Zp,
/// which `char::is_control` misses), are replaced with spaces, and the result
/// is truncated to at most 1,024 bytes on a UTF-8 char boundary. Interior
/// whitespace is otherwise preserved verbatim.
pub(crate) fn sanitize_otel_diagnostic_message(message: &str) -> String {
    const MAX_BYTES: usize = 1024;

    let sanitized: String = message
        .chars()
        .map(|character| {
            if character == '\r'
                || character == '\n'
                || (character.is_control() && character != '\t')
                || aiperf_core::fsio::text::is_terminal_format_character(character)
            {
                ' '
            } else {
                character
            }
        })
        .collect();

    let boundary = floor_char_boundary(&sanitized, MAX_BYTES);
    sanitized[..boundary].to_string()
}

/// Return the largest char boundary in `text` that is `<= index`.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    let mut boundary = index;
    while boundary > 0 && !text.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

/// Return a bounded diagnostic from a non-2xx collector response body, or
/// `None` when the body is empty or sanitizes to nothing.
fn sanitize_diagnostic_body(body: &[u8]) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    let sanitized = sanitize_otel_diagnostic_message(&String::from_utf8_lossy(body));
    (!sanitized.is_empty()).then_some(sanitized)
}

/// Return whether a collector response status may succeed on a later trial.
pub(crate) fn is_retryable_status(status: hyper::StatusCode) -> bool {
    matches!(
        status,
        hyper::StatusCode::REQUEST_TIMEOUT
            | hyper::StatusCode::TOO_MANY_REQUESTS
            | hyper::StatusCode::BAD_GATEWAY
            | hyper::StatusCode::SERVICE_UNAVAILABLE
            | hyper::StatusCode::GATEWAY_TIMEOUT
    )
}

/// Classification for one failed native OTLP delivery trial.
#[derive(Debug)]
pub(crate) enum OtelDeliveryError {
    /// The collector or transport may accept a later retry.
    Retryable {
        error: anyhow::Error,
        retry_after_ns: Option<i64>,
    },
    /// Retrying cannot make the collector accept this request.
    Permanent(anyhow::Error),
}

impl OtelDeliveryError {
    fn retryable(error: anyhow::Error) -> Self {
        Self::Retryable {
            error,
            retry_after_ns: None,
        }
    }

    fn permanent(error: anyhow::Error) -> Self {
        Self::Permanent(error)
    }

    /// Classify a collector response with its bounded Retry-After delay,
    /// including a sanitized diagnostic from the response body when present.
    pub(crate) fn from_status_with_retry_after(
        status: hyper::StatusCode,
        retry_after_ns: Option<i64>,
        body: &[u8],
    ) -> Self {
        let error = match sanitize_diagnostic_body(body) {
            Some(diagnostic) => {
                anyhow::anyhow!("OTLP collector returned HTTP {status}: {diagnostic}")
            }
            None => anyhow::anyhow!("OTLP collector returned HTTP {status}"),
        };
        if is_retryable_status(status) {
            Self::Retryable {
                error,
                retry_after_ns,
            }
        } else {
            Self::permanent(error)
        }
    }

    /// Return the collector delay when supplied, otherwise the local backoff.
    pub(crate) fn retry_delay_ns(&self, default_delay_ns: i64) -> Option<i64> {
        match self {
            Self::Retryable { retry_after_ns, .. } => {
                Some(retry_after_ns.unwrap_or(default_delay_ns))
            }
            Self::Permanent(_) => None,
        }
    }

    pub(crate) fn is_permanent(&self) -> bool {
        matches!(self, Self::Permanent(_))
    }
}

impl std::fmt::Display for OtelDeliveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Retryable { error, .. } | Self::Permanent(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for OtelDeliveryError {}

/// Result of one OTLP snapshot delivery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OtelFlush {
    /// Terminal records merged before this snapshot.
    pub aggregated_records: usize,
    /// Metrics encoded into the request.
    pub metric_count: usize,
    /// Data points the collector rejected after accepting the request.
    pub rejected_data_points: u64,
}

struct PendingOtelBatch {
    /// Encoded cumulative snapshot. `Bytes` so a delivery attempt (including a
    /// retry) clones a refcount instead of copying the whole encoded body.
    body: Bytes,
    aggregated_records: usize,
    metric_count: usize,
}

/// Best-effort delivery totals for one native OTLP service.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OtelStreamOutcome {
    /// Finite eligible metric observations produced by projection, before
    /// queue admission.
    pub projected_observations: u64,
    /// Record or phase events that underwent projection.
    pub projected_events: u64,
    /// Events accepted into producer lanes, including replacements.
    pub queue_accepted_events: u64,
    /// Pending events displaced by newer telemetry.
    pub queue_evicted_events: u64,
    /// Projected observations discarded with their displaced event; these
    /// never enter cumulative state.
    pub queue_evicted_observations: u64,
    /// Events rejected after their producer lane sealed.
    pub closed_rejected_events: u64,
    /// Dequeued events merged into cumulative series.
    pub aggregated_events: u64,
    /// Observations merged into cumulative series.
    pub aggregated_observations: u64,
    /// Aggregated series snapshots rejected at the protobuf encode boundary.
    pub encode_rejected_points: u64,
    /// Collector requests attempted, including retries.
    pub attempted_batches: u64,
    /// Successful collector requests.
    pub delivered_batches: u64,
    /// Collector requests retried after a retryable failure.
    pub retry_attempts: u64,
    /// Collector requests conclusively abandoned without delivery (permanent
    /// error, exhausted retry budget, or exhausted shutdown budget).
    pub permanently_failed_batches: u64,
    /// Collector-reported rejected data points.
    pub rejected_data_points: u64,
    /// Telemetry that was still queued, aggregated-but-unsent, or in flight
    /// when the service was force-sealed without report-commit release, so
    /// final delivery was never attempted.
    pub abandoned_before_release: u64,
}

/// Run-transaction shutdown handle for a native OTLP service.
pub struct OtelStreamControl {
    states: Vec<Arc<ProducerState>>,
    released: Arc<AtomicBool>,
    abandoned: Arc<AtomicBool>,
    wake: Arc<Notify>,
    shutdown_deadline_ns: Arc<AtomicU64>,
}

impl OtelStreamControl {
    /// Seal every producer lane without waiting for delivery. `deadline_ns`,
    /// when set, caps every post-seal request timeout and retry backoff sleep
    /// in `OtelStreamService::run` to the remaining budget, so shutdown never
    /// blocks on a full timeout/backoff with only a fraction of it left.
    pub fn force_seal(&self, deadline_ns: Option<i64>) {
        if let Some(deadline_ns) = deadline_ns {
            self.shutdown_deadline_ns
                .store(deadline_ns as u64, Ordering::Release);
        }
        for state in &self.states {
            state.close();
        }
        self.wake.notify_one();
    }

    /// Authorize the service's final delivery after report commit.
    pub fn release_after_report_commit(&self) {
        self.released.store(true, Ordering::Release);
        self.wake.notify_one();
    }

    /// Abandon final delivery: report commit failed, or a worker group lost
    /// its controller before `ReportCommitted`. The caller must already have
    /// called [`Self::force_seal`]. A batch that already reached the configured
    /// live-record threshold remains deliverable, subject to the remaining
    /// shutdown budget; below-threshold queued,
    /// aggregated-but-unsent, or in-flight telemetry is counted as abandoned
    /// rather than receiving an unauthorized final delivery.
    pub fn abandon(&self) {
        self.abandoned.store(true, Ordering::Release);
        self.wake.notify_one();
    }
}

/// Prepared native OTLP terminal-record service.
pub struct OtelStreamService {
    lanes: Vec<Arc<BoundedLane<LiveStreamEvent>>>,
    states: Vec<Arc<ProducerState>>,
    counters: Vec<Arc<ProducerCounters>>,
    client: super::OtelHttpClient,
    delivery: OtelDeliveryPolicy,
    anchor: aiperf_core::clock::UtcMonotonicAnchor,
    start_time_unix_nano: u64,
    resource_attributes: Vec<super::proto::KeyValue>,
    metric_attributes: Vec<super::proto::KeyValue>,
    phase_attributes: Vec<super::proto::KeyValue>,
    accumulator: LiveMetricAccumulator,
    aggregated_events: u64,
    aggregated_observations: u64,
    released: Arc<AtomicBool>,
    abandoned: Arc<AtomicBool>,
    wake: Arc<Notify>,
    shutdown_deadline_ns: Arc<AtomicU64>,
}

impl OtelStreamService {
    /// Validate and allocate bounded ingress without opening a socket.
    pub fn prepare(
        config: OtelStreamConfig,
        anchor: aiperf_core::clock::UtcMonotonicAnchor,
        run_origin_ns: i64,
        producer_count: usize,
    ) -> Result<(Self, OtelStreamControl, Vec<OtelProducer<LiveStreamEvent>>), OtelStreamError>
    {
        config
            .delivery
            .validate()
            .map_err(OtelStreamError::Delivery)?;
        if !matches!(config.endpoint.scheme(), "http" | "https") {
            return Err(OtelStreamError::UnsupportedScheme(
                config.endpoint.scheme().to_string(),
            ));
        }
        let client =
            super::OtelHttpClient::new(config.endpoint.clone()).map_err(OtelStreamError::Http)?;
        let start_time_unix_nano = anchor.utc_ns_at(run_origin_ns)? as u64;
        let lanes = allocate_lanes(config.max_buffered_records, producer_count)?;
        let states: Vec<_> = (0..producer_count)
            .map(|_| Arc::new(ProducerState::new()))
            .collect();
        let counters: Vec<_> = (0..producer_count)
            .map(|_| Arc::new(ProducerCounters::default()))
            .collect();
        let released = Arc::new(AtomicBool::new(false));
        let abandoned = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Notify::new());
        let shutdown_deadline_ns = Arc::new(AtomicU64::new(u64::MAX));
        let producers = lanes
            .iter()
            .cloned()
            .zip(states.iter().cloned())
            .zip(counters.iter().cloned())
            .map(|((lane, state), counters)| {
                OtelProducer::with_state(
                    lane,
                    state,
                    counters,
                    wake.clone(),
                    config.run_capabilities,
                )
            })
            .collect();
        let control = OtelStreamControl {
            states: states.clone(),
            released: released.clone(),
            abandoned: abandoned.clone(),
            wake: wake.clone(),
            shutdown_deadline_ns: shutdown_deadline_ns.clone(),
        };
        Ok((
            Self {
                lanes,
                states,
                counters,
                client,
                delivery: config.delivery,
                anchor,
                start_time_unix_nano,
                resource_attributes: vec![super::key_value("service.name", "aiperf")],
                metric_attributes: Vec::new(),
                phase_attributes: Vec::new(),
                accumulator: LiveMetricAccumulator::new(config.run_capabilities),
                aggregated_events: 0,
                aggregated_observations: 0,
                released,
                abandoned,
                wake,
                shutdown_deadline_ns,
            },
            control,
            producers,
        ))
    }

    /// Attach resolved run resource attributes before service activation.
    pub fn with_resource_attributes(mut self, attributes: BTreeMap<String, String>) -> Self {
        let mut merged = BTreeMap::from([("service.name".to_string(), "aiperf".to_string())]);
        merged.extend(attributes);
        self.resource_attributes = merged
            .into_iter()
            .map(|(key, value)| super::key_value(&key, &value))
            .collect();
        self
    }

    /// Attach constant attributes to every emitted metric data point.
    pub fn with_metric_attributes(mut self, attributes: BTreeMap<String, String>) -> Self {
        self.metric_attributes = attributes
            .into_iter()
            .map(|(key, value)| super::key_value(&key, &value))
            .collect();
        self
    }

    /// Attach constant attributes to every emitted phase timing data point.
    pub fn with_phase_attributes(mut self, attributes: BTreeMap<String, String>) -> Self {
        self.phase_attributes = attributes
            .into_iter()
            .map(|(key, value)| super::key_value(&key, &value))
            .collect();
        self
    }

    /// Whether all lanes are closed and have no admitted emitters.
    pub(crate) fn is_sealed(&self) -> bool {
        self.states.iter().all(|state| state.is_sealed())
    }

    /// Drain pending terminal records in fair round-robin lane order.
    pub(crate) fn drain_events(&self) -> Vec<LiveStreamEvent> {
        let mut records = Vec::new();
        loop {
            let mut made_progress = false;
            for lane in &self.lanes {
                if let Some(record) = lane.pop() {
                    records.push(record);
                    made_progress = true;
                }
            }
            if !made_progress {
                return records;
            }
        }
    }

    /// Drain and merge every pending terminal record into cumulative series.
    pub fn aggregate_pending(&mut self) -> usize {
        let events = self.drain_events();
        let count = events.len();
        for event in &events {
            let observations = match event {
                LiveStreamEvent::Record { record, .. } => self.accumulator.observe_record(record),
                LiveStreamEvent::Phase { snapshot, .. } => self.accumulator.observe_phase(snapshot),
            };
            self.aggregated_observations += observations as u64;
        }
        self.aggregated_events += count as u64;
        count
    }

    /// Build a cumulative OTLP snapshot at one monotonic instant.
    pub(crate) fn snapshot_metrics(
        &self,
        monotonic_ns: i64,
    ) -> Result<Vec<super::proto::Metric>, aiperf_core::clock::ClockAnchorError> {
        let time_unix_nano = self.anchor.utc_ns_at(monotonic_ns)? as u64;
        Ok(self.accumulator.metrics_with_attributes(
            self.start_time_unix_nano,
            time_unix_nano,
            &self.metric_attributes,
            &self.phase_attributes,
        ))
    }

    /// Encode every cumulative series in one OTLP metrics request.
    pub fn snapshot_request(
        &self,
        monotonic_ns: i64,
    ) -> Result<super::proto::ExportMetricsServiceRequest, aiperf_core::clock::ClockAnchorError>
    {
        let metrics = self.snapshot_metrics(monotonic_ns)?;
        Ok(super::proto::ExportMetricsServiceRequest {
            resource_metrics: vec![super::proto::ResourceMetrics {
                resource: Some(super::proto::Resource {
                    attributes: self.resource_attributes.clone(),
                    dropped_attributes_count: 0,
                }),
                scope_metrics: vec![super::proto::ScopeMetrics {
                    scope: Some(super::proto::InstrumentationScope {
                        name: super::SCOPE_NAME.to_string(),
                        version: String::new(),
                        attributes: Vec::new(),
                        dropped_attributes_count: 0,
                    }),
                    metrics,
                    schema_url: String::new(),
                }],
                schema_url: String::new(),
            }],
        })
    }

    fn pending_batch(&mut self) -> anyhow::Result<Option<PendingOtelBatch>> {
        let aggregated_records = self.aggregate_pending();
        let Some(latest_event_ns) = self.accumulator.latest_event_ns() else {
            return Ok(None);
        };
        let request = self
            .snapshot_request(latest_event_ns)
            .map_err(|error| anyhow::anyhow!("OTLP UTC snapshot: {error}"))?;
        let metric_count = request.resource_metrics[0].scope_metrics[0].metrics.len();
        if metric_count == 0 {
            return Ok(None);
        }
        Ok(Some(PendingOtelBatch {
            body: prost::Message::encode_to_vec(&request).into(),
            aggregated_records,
            metric_count,
        }))
    }

    async fn deliver(&mut self, batch: &PendingOtelBatch) -> Result<OtelFlush, OtelDeliveryError> {
        // A retried batch is delivered again from the retained snapshot, so the
        // body is shared rather than moved; `Bytes` makes that a refcount bump.
        let response = self
            .client
            .send(batch.body.clone())
            .await
            .map_err(OtelDeliveryError::retryable)?;
        if !response.status.is_success() {
            return Err(OtelDeliveryError::from_status_with_retry_after(
                response.status,
                response.retry_after_ns,
                &response.body,
            ));
        }
        let response = super::proto::ExportMetricsServiceResponse::decode(response.body.as_slice())
            .map_err(|error| {
                OtelDeliveryError::permanent(anyhow::anyhow!("OTLP collector response: {error}"))
            })?;
        let partial_success = response.partial_success;
        let rejected_data_points = partial_success
            .as_ref()
            .map(|partial| partial.rejected_data_points)
            .unwrap_or_default();
        let rejected_data_points = u64::try_from(rejected_data_points).map_err(|_| {
            OtelDeliveryError::permanent(anyhow::anyhow!(
                "OTLP collector returned negative rejected data points"
            ))
        })?;
        if rejected_data_points > 0 {
            let diagnostic = partial_success
                .as_ref()
                .map(|partial| sanitize_otel_diagnostic_message(&partial.error_message))
                .filter(|message| !message.is_empty());
            tracing::warn!(rejected_data_points, diagnostic = ?diagnostic, "OTLP collector partially rejected metrics");
        }
        Ok(OtelFlush {
            aggregated_records: batch.aggregated_records,
            metric_count: batch.metric_count,
            rejected_data_points,
        })
    }

    /// Drain ingress and deliver the current cumulative snapshot once.
    pub async fn flush(&mut self) -> anyhow::Result<OtelFlush> {
        let Some(batch) = self.pending_batch()? else {
            return Ok(OtelFlush {
                aggregated_records: 0,
                metric_count: 0,
                rejected_data_points: 0,
            });
        };
        self.deliver(&batch)
            .await
            .map_err(|error| anyhow::anyhow!(error.to_string()))
    }

    /// Cap `configured_ns` to the remaining post-seal shutdown budget.
    ///
    /// Returns the unmodified `configured_ns` when no deadline has been set
    /// (pre-seal, or a caller that never threads one). Returns `None` once
    /// the budget is exhausted, signaling the caller to abandon delivery
    /// immediately rather than sleep at all.
    fn budget_capped_delay_ns(&self, now_ns: i64, configured_ns: i64) -> Option<i64> {
        let deadline_ns = self.shutdown_deadline_ns.load(Ordering::Acquire);
        if deadline_ns == u64::MAX {
            return Some(configured_ns);
        }
        let remaining_ns = (deadline_ns as i64).saturating_sub(now_ns).max(0);
        if remaining_ns == 0 {
            None
        } else {
            Some(configured_ns.min(remaining_ns))
        }
    }

    fn finish_outcome(&self, mut outcome: OtelStreamOutcome) -> OtelStreamOutcome {
        for counters in &self.counters {
            outcome.projected_events += counters.projected_events.load(Ordering::Relaxed);
            outcome.projected_observations +=
                counters.projected_observations.load(Ordering::Relaxed);
            outcome.queue_accepted_events += counters.accepted_events.load(Ordering::Relaxed);
            outcome.queue_evicted_events += counters.evicted_events.load(Ordering::Relaxed);
            outcome.queue_evicted_observations +=
                counters.evicted_observations.load(Ordering::Relaxed);
            outcome.closed_rejected_events +=
                counters.closed_rejected_events.load(Ordering::Relaxed);
        }
        outcome.aggregated_events += self.aggregated_events;
        outcome.aggregated_observations += self.aggregated_observations;
        outcome
    }

    /// Consume ingress until report commit authorizes the final delivery, or
    /// [`OtelStreamControl::abandon`] denies a final below-threshold delivery.
    /// A batch which had already reached the ordinary live-record threshold
    /// remains deliverable, subject to the remaining shutdown budget, so a
    /// terminal error cannot race the stream shutdown.
    pub async fn run(
        mut self,
        clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
    ) -> OtelStreamOutcome {
        let mut unflushed_records = 0;
        let mut is_flush_due = false;
        let mut next_flush_ns = clock
            .now_ns()
            .saturating_add(self.delivery.flush_interval_ns);
        let mut pending = None;
        let mut retry_count = 0;
        // The accumulator still holds observations whose last snapshot was
        // abandoned. It is never drained, so a dirty accumulator is exactly
        // the condition for scheduling another cumulative attempt — including
        // the final flush, which must not be skipped just because no further
        // record arrived after the outage.
        let mut is_dirty = false;
        let mut outcome = OtelStreamOutcome::default();
        loop {
            unflushed_records += self.aggregate_pending();
            let abandoning = self.abandoned.load(Ordering::Acquire);
            let is_released = self.released.load(Ordering::Acquire);
            let needs_final_flush = self.is_sealed() && is_released;
            if pending.is_none()
                && (unflushed_records > 0 || is_dirty)
                && (is_flush_due
                    || unflushed_records >= self.delivery.max_batch_records
                    || needs_final_flush)
            {
                match self.pending_batch() {
                    Ok(Some(batch)) => pending = Some(batch),
                    // Nothing encodable came out of the accumulator. Clear the
                    // flush state so the select below parks on the wake handle
                    // instead of re-arming an already-elapsed sleep and
                    // spinning.
                    Ok(None) => {
                        unflushed_records = 0;
                        is_flush_due = false;
                        is_dirty = false;
                        next_flush_ns = clock
                            .now_ns()
                            .saturating_add(self.delivery.flush_interval_ns);
                    }
                    Err(error) => {
                        outcome.encode_rejected_points += self.accumulator.series_len() as u64;
                        tracing::warn!(error = %error, "native OTLP snapshot failed");
                        unflushed_records = 0;
                        is_dirty = false;
                    }
                }
            }
            if abandoning && pending.is_none() {
                if unflushed_records > 0 || is_dirty {
                    outcome.abandoned_before_release += 1;
                }
                return self.finish_outcome(outcome);
            }
            if needs_final_flush && pending.is_none() {
                return self.finish_outcome(outcome);
            }
            if let Some(batch) = pending.as_ref() {
                let Some(request_timeout_ns) =
                    self.budget_capped_delay_ns(clock.now_ns(), self.delivery.request_timeout_ns)
                else {
                    outcome.permanently_failed_batches += 1;
                    return self.finish_outcome(outcome);
                };
                outcome.attempted_batches += 1;
                let result = {
                    let delivery = self.deliver(batch);
                    tokio::pin!(delivery);
                    tokio::select! {
                        result = &mut delivery => result,
                        _ = clock.clone().sleep(request_timeout_ns) => {
                            Err(OtelDeliveryError::retryable(anyhow::anyhow!(
                                "native OTLP collector request timed out"
                            )))
                        },
                    }
                };
                match result {
                    Ok(flush) => {
                        outcome.delivered_batches += 1;
                        outcome.rejected_data_points += flush.rejected_data_points;
                        pending = None;
                        unflushed_records = 0;
                        is_flush_due = false;
                        is_dirty = false;
                        next_flush_ns = clock
                            .now_ns()
                            .saturating_add(self.delivery.flush_interval_ns);
                        retry_count = 0;
                        if abandoning {
                            return self.finish_outcome(outcome);
                        }
                    }
                    Err(error) => {
                        tracing::warn!(error = %error, "native OTLP collector delivery failed");
                        if error.is_permanent() {
                            outcome.permanently_failed_batches += 1;
                            return self.finish_outcome(outcome);
                        }
                        let Some(default_delay_ns) = otel_retry_delay_ns(retry_count) else {
                            // This batch has spent its retry budget. Drop the
                            // batch but keep serving, and mark the accumulator
                            // dirty: every snapshot is cumulative, so the next
                            // attempt carries all the observations this batch
                            // held. Ending the service here would silence live
                            // OTLP for the rest of the benchmark after a single
                            // collector outage longer than the ~6.2 s budget,
                            // and clearing the dirty state would lose the data
                            // entirely when no later record arrives to schedule
                            // another snapshot.
                            outcome.permanently_failed_batches += 1;
                            pending = None;
                            unflushed_records = 0;
                            is_flush_due = false;
                            is_dirty = true;
                            next_flush_ns = clock
                                .now_ns()
                                .saturating_add(self.delivery.flush_interval_ns);
                            retry_count = 0;
                            continue;
                        };
                        retry_count += 1;
                        outcome.retry_attempts += 1;
                        if let Some(delay_ns) = error.retry_delay_ns(default_delay_ns) {
                            match self.budget_capped_delay_ns(clock.now_ns(), delay_ns) {
                                Some(capped_delay_ns) => {
                                    clock.clone().sleep(capped_delay_ns).await;
                                }
                                None => {
                                    outcome.permanently_failed_batches += 1;
                                    return self.finish_outcome(outcome);
                                }
                            }
                        }
                    }
                }
                continue;
            }

            let flush_delay_ns = next_otel_flush_delay_ns(clock.now_ns(), next_flush_ns);
            tokio::select! {
                _ = self.wake.notified() => {},
                _ = clock.clone().sleep(flush_delay_ns), if unflushed_records > 0 || is_dirty => {
                    is_flush_due = true;
                },
            }
        }
    }
}

/// Native OTLP streaming preparation failure.
#[derive(Debug)]
pub enum OtelStreamError {
    /// The OTLP HTTP client could not be prepared.
    Http(anyhow::Error),
    /// Delivery bounds were invalid.
    Delivery(anyhow::Error),
    /// A producer-lane allocation was invalid.
    Lane(LaneError),
    /// The endpoint cannot carry OTLP/HTTP metrics.
    UnsupportedScheme(String),
    /// UTC projection for the run origin failed.
    Anchor(aiperf_core::clock::ClockAnchorError),
}

impl From<LaneError> for OtelStreamError {
    fn from(error: LaneError) -> Self {
        Self::Lane(error)
    }
}

impl From<aiperf_core::clock::ClockAnchorError> for OtelStreamError {
    fn from(error: aiperf_core::clock::ClockAnchorError) -> Self {
        Self::Anchor(error)
    }
}

impl std::fmt::Display for OtelStreamError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http(error) | Self::Delivery(error) => error.fmt(formatter),
            Self::Lane(error) => error.fmt(formatter),
            Self::UnsupportedScheme(scheme) => {
                write!(formatter, "OTLP endpoint scheme {scheme:?} is not HTTP(S)")
            }
            Self::Anchor(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for OtelStreamError {}

fn allocate_lanes<T>(
    capacity: usize,
    producer_count: usize,
) -> Result<Vec<Arc<BoundedLane<T>>>, LaneError> {
    lane_capacities(capacity, producer_count)?
        .into_iter()
        .map(BoundedLane::new)
        .collect::<Result<Vec<_>, _>>()
        .map(|lanes| lanes.into_iter().map(Arc::new).collect())
}

/// Prepared bounded ingress for one native OTLP service.
#[cfg(test)]
pub(crate) struct PreparedStream<T> {
    lanes: Vec<Arc<BoundedLane<T>>>,
    producers: Vec<OtelProducer<T>>,
}

#[cfg(test)]
impl<T> PreparedStream<T> {
    /// Allocate deterministic producer lanes without starting network activity.
    pub(crate) fn new(capacity: usize, producer_count: usize) -> Result<Self, LaneError> {
        let capacities = lane_capacities(capacity, producer_count)?;
        let lanes: Vec<_> = capacities
            .into_iter()
            .map(BoundedLane::new)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(Arc::new)
            .collect();
        let producers = lanes.iter().cloned().map(OtelProducer::new).collect();
        Ok(Self { lanes, producers })
    }

    /// Number of independently bounded producer lanes.
    pub(crate) fn producer_count(&self) -> usize {
        self.producers.len()
    }

    /// Return one producer by deterministic lane index.
    pub(crate) fn producer(&self, index: usize) -> Option<&OtelProducer<T>> {
        self.producers.get(index)
    }

    /// Drain pending events in deterministic lane order.
    pub(crate) fn drain(&self) -> Vec<T> {
        let mut events = Vec::new();
        for lane in &self.lanes {
            while let Some(event) = lane.pop() {
                events.push(event);
            }
        }
        events
    }
}

/// Cumulative explicit-bucket histogram for one live OTLP series.
pub(crate) struct CumulativeHistogram {
    bounds: Vec<f64>,
    bucket_counts: Vec<u64>,
    count: u64,
    sum: f64,
    min: Option<f64>,
    max: Option<f64>,
}

impl CumulativeHistogram {
    /// Create an empty histogram with `bounds.len() + 1` buckets.
    pub(crate) fn new(bounds: &[f64]) -> Self {
        Self {
            bounds: bounds.to_vec(),
            bucket_counts: vec![0; bounds.len() + 1],
            count: 0,
            sum: 0.0,
            min: None,
            max: None,
        }
    }

    /// Add one finite observation to the cumulative distribution.
    pub(crate) fn observe(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        let sum = self.sum + value;
        if !sum.is_finite() {
            return;
        }
        let bucket = self.bounds.partition_point(|bound| *bound < value);
        self.bucket_counts[bucket] = self.bucket_counts[bucket].saturating_add(1);
        self.count = self.count.saturating_add(1);
        self.sum = sum;
        self.min = Some(self.min.map_or(value, |current| current.min(value)));
        self.max = Some(self.max.map_or(value, |current| current.max(value)));
    }

    /// Number of aggregated observations.
    #[cfg(test)]
    pub(crate) const fn count(&self) -> u64 {
        self.count
    }

    /// Counts in explicit-bucket order, including the `+Inf` bucket.
    #[cfg(test)]
    pub(crate) fn bucket_counts(&self) -> &[u64] {
        &self.bucket_counts
    }

    /// Sum of aggregated observations.
    #[cfg(test)]
    pub(crate) const fn sum(&self) -> f64 {
        self.sum
    }

    /// Smallest aggregated observation.
    #[cfg(test)]
    pub(crate) const fn min(&self) -> Option<f64> {
        self.min
    }

    /// Largest aggregated observation.
    #[cfg(test)]
    pub(crate) const fn max(&self) -> Option<f64> {
        self.max
    }

    /// Materialize the cumulative distribution as one OTLP data point.
    pub(crate) fn data_point(
        &self,
        attributes: Vec<super::proto::KeyValue>,
        start_time_unix_nano: u64,
        time_unix_nano: u64,
    ) -> super::proto::HistogramDataPoint {
        super::proto::HistogramDataPoint {
            attributes,
            start_time_unix_nano,
            time_unix_nano,
            count: self.count,
            sum: (self.count > 0).then_some(self.sum),
            bucket_counts: self.bucket_counts.clone(),
            explicit_bounds: self.bounds.clone(),
            flags: 0,
            min: self.min,
            max: self.max,
        }
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct LiveMetricSeries {
    metric: LiveMetric,
    model: Option<String>,
    phase_index: Option<usize>,
    phase_name: Option<String>,
    phase_kind: Option<String>,
    /// Numeric worker placement, sourced from `RecordIngest::worker_assignment_index`.
    ///
    /// `RecordIngest::worker_id` (e.g. `"rust-0"`) is not numeric in this codebase, so
    /// it cannot back an OTLP `int_value` attribute; `worker_assignment_index` is the
    /// numeric field the `aiperf.worker.id` int attribute requires instead.
    worker_assignment_index: Option<u64>,
    /// The record's executing-worker identity, matching the per-record artifacts'
    /// `metadata.record_processor_id`; sourced from
    /// [`aiperf_core::model::metrics::record_worker_id`].
    record_processor_id: String,
    benchmark_phase: Phase,
    was_cancelled: bool,
    has_error: bool,
    /// Present only for the duration-flavored observations (`Duration`,
    /// `TimeToFirstChunk`, `TimePerOutputChunk`) that `project_record` attaches an
    /// `error_type` to; always `None` for token-usage and fallback observations.
    error_type: Option<&'static str>,
}

/// One bounded native OTLP ingress event.
///
/// The observation count travels with the event. The producer needs it before
/// enqueueing — an event with no eligible values enqueues nothing and is
/// counted at no boundary — and the consumer needs it to account for the
/// observations it merges. Counting once at construction is the only
/// projection walk outside the merge itself; recomputing it downstream would
/// repeat that walk on the consumer path and again for every displaced event.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveStreamEvent {
    /// A terminal request record.
    Record {
        /// The terminal record to project.
        record: Box<RecordIngest>,
        /// Eligible observations `project_otel_record` emits for `record`.
        observations: usize,
    },
    /// A coordinator-aggregated phase snapshot.
    Phase {
        /// The snapshot to project.
        snapshot: Box<LivePhaseSnapshot>,
        /// Eligible observations `phase_values` yields for `snapshot`.
        observations: usize,
    },
}

impl LiveStreamEvent {
    /// Count and wrap one terminal record.
    fn record(record: RecordIngest, run_capabilities: Capabilities) -> Self {
        let record = Box::new(record);
        let mut observations = 0;
        project_otel_record(run_capabilities, &record, |_| observations += 1);
        Self::Record {
            record,
            observations,
        }
    }

    /// Count and wrap one coordinator-aggregated phase snapshot.
    fn phase(snapshot: LivePhaseSnapshot) -> Self {
        let snapshot = Box::new(snapshot);
        let observations = phase_values(&snapshot).len();
        Self::Phase {
            snapshot,
            observations,
        }
    }

    /// Eligible observations this event projects.
    fn observations(&self) -> usize {
        match self {
            Self::Record { observations, .. } | Self::Phase { observations, .. } => *observations,
        }
    }
}

/// One coordinator-aggregated phase snapshot ready for OTLP projection.
#[derive(Clone, Debug, PartialEq)]
pub struct LivePhaseSnapshot {
    /// Resolved program position of the phase.
    pub phase_index: usize,
    /// Stable phase identifier.
    pub phase_id: String,
    /// Phase role (`warmup` or `profiling`).
    pub phase_kind: String,
    /// Configured request cap.
    pub expected_requests: Option<u64>,
    /// Configured session cap.
    pub expected_sessions: Option<u64>,
    /// Configured duration in seconds.
    pub expected_duration_seconds: Option<f64>,
    /// Monotonic observation timestamp.
    pub observed_at_ns: i64,
    /// Monotonic phase-start timestamp.
    pub start_ns: Option<i64>,
    /// Latest counter values.
    pub requests_sent: u64,
    pub requests_completed: u64,
    pub requests_cancelled: u64,
    pub request_errors: u64,
    pub sessions_sent: u64,
    pub sessions_completed: u64,
    pub sessions_cancelled: u64,
    pub session_turns: u64,
    /// Latest gauge-shaped values.
    pub in_flight_requests: u64,
    pub in_flight_sessions: u64,
    pub timeout_triggered: bool,
    pub grace_timeout_triggered: bool,
    pub was_cancelled: bool,
}

/// Identity of one coordinator phase series. Configured expectations are
/// attributes of the series ([`PhaseSample`]), never part of its identity: a
/// snapshot that learns a cap after an earlier one did not know it is the same
/// phase, and keying on it would leave a stale series beside the fresh one.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PhaseMetricSeries {
    phase_index: usize,
    phase_id: String,
    phase_kind: String,
    metric: PhaseMetric,
}

/// Latest value of a phase series plus the expectations its snapshot carried.
#[derive(Clone, Debug)]
struct PhaseSample {
    observed_at_ns: i64,
    value: f64,
    expected_requests: Option<u64>,
    expected_sessions: Option<u64>,
    expected_duration_seconds_bits: Option<u64>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum PhaseMetric {
    RequestsSent,
    RequestsCompleted,
    RequestsCancelled,
    RequestErrors,
    SessionsSent,
    SessionsCompleted,
    SessionsCancelled,
    SessionTurns,
    RequestsInFlight,
    SessionsInFlight,
    TimeoutTriggered,
    GraceTimeoutTriggered,
    WasCancelled,
    ElapsedSeconds,
}

/// Cumulative OTLP record series owned by the service consumer.
pub(crate) struct LiveMetricAccumulator {
    run_capabilities: Capabilities,
    series: BTreeMap<LiveMetricSeries, CumulativeHistogram>,
    phase_series: BTreeMap<PhaseMetricSeries, PhaseSample>,
    latest_event_ns: Option<i64>,
}

impl LiveMetricAccumulator {
    /// Construct an empty cumulative record accumulator.
    pub(crate) fn new(run_capabilities: Capabilities) -> Self {
        Self {
            run_capabilities,
            series: BTreeMap::new(),
            phase_series: BTreeMap::new(),
            latest_event_ns: None,
        }
    }

    /// Merge the latest coordinator-owned phase snapshot.
    ///
    /// A monotonic counter never moves backwards: a smaller reading for an
    /// existing series is a reset the oracle logs and skips (so the exported
    /// cumulative value is not double counted), and a cumulative OTLP `Sum`
    /// that decreased would be read by a collector as a restart. The series
    /// keeps its high-water mark. Gauge-shaped values follow the latest reading.
    ///
    /// Returns the number of observations merged.
    pub fn observe_phase(&mut self, snapshot: &LivePhaseSnapshot) -> usize {
        self.observe_event_at(snapshot.observed_at_ns);
        let expected_duration_seconds_bits = snapshot
            .expected_duration_seconds
            .filter(|duration| duration.is_finite())
            .map(f64::to_bits);
        let mut merged = 0;
        for (metric, value) in phase_values(snapshot) {
            merged += 1;
            let key = PhaseMetricSeries {
                phase_index: snapshot.phase_index,
                phase_id: snapshot.phase_id.clone(),
                phase_kind: snapshot.phase_kind.clone(),
                metric,
            };
            let is_monotonic = phase_metric_identity(metric).2;
            let (observed_at_ns, value) = match self.phase_series.get(&key) {
                Some(previous) if is_monotonic && value < previous.value => {
                    tracing::debug!(
                        metric = phase_metric_identity(metric).0,
                        previous = previous.value,
                        observed = value,
                        "OTLP phase counter regressed; keeping its high-water value"
                    );
                    (previous.observed_at_ns, previous.value)
                }
                _ => (snapshot.observed_at_ns, value),
            };
            self.phase_series.insert(
                key,
                PhaseSample {
                    observed_at_ns,
                    value,
                    expected_requests: snapshot.expected_requests,
                    expected_sessions: snapshot.expected_sessions,
                    expected_duration_seconds_bits,
                },
            );
        }
        merged
    }

    /// Merge every eligible observation from one completed record.
    ///
    /// Returns the number of observations merged, so the caller never has to
    /// re-project the record to account for them.
    pub(crate) fn observe_record(&mut self, record: &RecordIngest) -> usize {
        let model = record.dimensions.model.clone();
        let phase_index = record.phase_index;
        let phase_name = record.phase_name.clone();
        let phase_kind = record.phase_kind.as_deref().map(str::to_owned);
        let worker_assignment_index = record.worker_assignment_index;
        let record_processor_id = record_worker_id(record);
        let benchmark_phase = record.phase;
        let was_cancelled = record.canceled;
        // Cancellation has its own attribute; a cancellation without a
        // separate error keeps has_error=false. An otherwise completed but
        // contentless request is an error even without a transport marker.
        let has_error = record.errored
            || aiperf_core::model::metrics::outcome::Outcome::of_record(record)
                == aiperf_core::model::metrics::outcome::Outcome::Empty;
        // Every field above is constant for the whole record, so the series key
        // is built once and only `metric`/`error_type` are rewritten per
        // observation. Looking the template up first means the four identity
        // clones happen on a series' first observation instead of once per
        // output chunk. The seeded `metric` is a placeholder, overwritten
        // before the template is ever compared or stored.
        let mut key = LiveMetricSeries {
            metric: LiveMetric::Duration,
            model,
            phase_index,
            phase_name,
            phase_kind,
            worker_assignment_index,
            record_processor_id,
            benchmark_phase,
            was_cancelled,
            has_error,
            error_type: None,
        };
        let mut observed = 0usize;
        project_otel_record(self.run_capabilities, record, |observation| {
            observed += 1;
            key.metric = observation.metric;
            key.error_type = observation.error_type;
            if let Some(histogram) = self.series.get_mut(&key) {
                histogram.observe(observation.value);
            } else {
                self.series
                    .entry(key.clone())
                    .or_insert_with(|| CumulativeHistogram::new(metric_bounds(observation.metric)))
                    .observe(observation.value);
            }
        });
        // Only a record that contributed a series advances freshness; otherwise
        // the consumer would see a snapshot instant with no metrics to encode.
        if observed > 0 {
            self.observe_event_at(record.end_ns);
        }
        observed
    }

    fn observe_event_at(&mut self, event_ns: i64) {
        self.latest_event_ns = Some(
            self.latest_event_ns
                .map_or(event_ns, |latest| latest.max(event_ns)),
        );
    }

    fn latest_event_ns(&self) -> Option<i64> {
        self.latest_event_ns
    }

    /// Materialize every cumulative record series at one UTC snapshot.
    #[cfg(test)]
    pub(crate) fn metrics(
        &self,
        start_time_unix_nano: u64,
        time_unix_nano: u64,
    ) -> Vec<super::proto::Metric> {
        self.metrics_with_attributes(start_time_unix_nano, time_unix_nano, &[], &[])
    }

    fn metrics_with_attributes(
        &self,
        start_time_unix_nano: u64,
        time_unix_nano: u64,
        metric_attributes: &[super::proto::KeyValue],
        phase_attributes: &[super::proto::KeyValue],
    ) -> Vec<super::proto::Metric> {
        let mut groups: BTreeMap<(String, &'static str), Vec<super::proto::HistogramDataPoint>> =
            BTreeMap::new();
        for (key, histogram) in &self.series {
            let (name, unit) = metric_identity(key.metric);
            groups
                .entry((name, unit))
                .or_default()
                .push(histogram.data_point(
                    series_attributes(key, metric_attributes),
                    start_time_unix_nano,
                    time_unix_nano,
                ));
        }
        let mut metrics: Vec<_> = groups
            .into_iter()
            .map(|((name, unit), data_points)| super::proto::Metric {
                description: histogram_description(&name),
                name,
                unit: unit.to_string(),
                data: Some(super::proto::metric::Data::Histogram(
                    super::proto::Histogram {
                        data_points,
                        aggregation_temporality: super::proto::AGGREGATION_TEMPORALITY_CUMULATIVE,
                    },
                )),
            })
            .collect();
        for (series, sample) in &self.phase_series {
            metrics.push(phase_metric(
                series,
                sample,
                start_time_unix_nano,
                time_unix_nano,
                phase_attributes,
            ));
        }
        metrics
    }

    /// Count of distinct metric series retained since the last successful
    /// encode, used to size `encode_rejected_points` when a snapshot fails
    /// to encode into a protobuf batch.
    pub(crate) fn series_len(&self) -> usize {
        self.series.len() + self.phase_series.len()
    }
}

fn phase_values(snapshot: &LivePhaseSnapshot) -> [(PhaseMetric, f64); 14] {
    [
        (PhaseMetric::RequestsSent, snapshot.requests_sent as f64),
        (
            PhaseMetric::RequestsCompleted,
            snapshot.requests_completed as f64,
        ),
        (
            PhaseMetric::RequestsCancelled,
            snapshot.requests_cancelled as f64,
        ),
        (PhaseMetric::RequestErrors, snapshot.request_errors as f64),
        (PhaseMetric::SessionsSent, snapshot.sessions_sent as f64),
        (
            PhaseMetric::SessionsCompleted,
            snapshot.sessions_completed as f64,
        ),
        (
            PhaseMetric::SessionsCancelled,
            snapshot.sessions_cancelled as f64,
        ),
        (PhaseMetric::SessionTurns, snapshot.session_turns as f64),
        (
            PhaseMetric::RequestsInFlight,
            snapshot.in_flight_requests as f64,
        ),
        (
            PhaseMetric::SessionsInFlight,
            snapshot.in_flight_sessions as f64,
        ),
        (
            PhaseMetric::TimeoutTriggered,
            i64::from(snapshot.timeout_triggered) as f64,
        ),
        (
            PhaseMetric::GraceTimeoutTriggered,
            i64::from(snapshot.grace_timeout_triggered) as f64,
        ),
        (
            PhaseMetric::WasCancelled,
            i64::from(snapshot.was_cancelled) as f64,
        ),
        (
            PhaseMetric::ElapsedSeconds,
            snapshot
                .start_ns
                .map(|start_ns| {
                    snapshot.observed_at_ns.saturating_sub(start_ns) as f64 / 1_000_000_000.0
                })
                .unwrap_or_default(),
        ),
    ]
}

fn phase_metric(
    series: &PhaseMetricSeries,
    sample: &PhaseSample,
    start_time_unix_nano: u64,
    time_unix_nano: u64,
    phase_attributes: &[super::proto::KeyValue],
) -> super::proto::Metric {
    let (name, unit, is_monotonic) = phase_metric_identity(series.metric);
    let value = sample.value;
    let mut attributes = phase_attributes.to_vec();
    // The oracle's coarse phase role keeps every timing point groupable the way
    // it was (`aiperf.benchmark_phase`); the per-phase-instance identity is the
    // native refinement beside it, so repeated `kind: profiling` phases stay
    // distinct series whose latest values sum to the true total.
    attributes.push(super::key_value(
        "aiperf.benchmark_phase",
        &series.phase_kind,
    ));
    attributes.extend([
        super::key_value_int("aiperf.phase.index", series.phase_index as i64),
        super::key_value("aiperf.phase.id", &series.phase_id),
        super::key_value("aiperf.phase.kind", &series.phase_kind),
    ]);
    if let Some(expected_requests) = sample.expected_requests {
        // `aiperf.total_expected_requests` is the oracle spelling; the
        // `aiperf.phase.*` key is the native one. Both carry the same value.
        attributes.push(super::key_value_int(
            "aiperf.total_expected_requests",
            expected_requests as i64,
        ));
        attributes.push(super::key_value_int(
            "aiperf.phase.expected_requests",
            expected_requests as i64,
        ));
    }
    if let Some(expected_sessions) = sample.expected_sessions {
        attributes.push(super::key_value_int(
            "aiperf.expected_num_sessions",
            expected_sessions as i64,
        ));
        attributes.push(super::key_value_int(
            "aiperf.phase.expected_sessions",
            expected_sessions as i64,
        ));
    }
    if let Some(expected_duration_seconds_bits) = sample.expected_duration_seconds_bits {
        let seconds = f64::from_bits(expected_duration_seconds_bits);
        attributes.push(super::key_value_double(
            "aiperf.expected_duration_sec",
            seconds,
        ));
        attributes.push(super::key_value_double(
            "aiperf.phase.expected_duration_seconds",
            seconds,
        ));
    }
    super::proto::Metric {
        name: name.to_string(),
        description: phase_metric_description(series.metric, is_monotonic),
        unit: unit.to_string(),
        data: Some(super::proto::metric::Data::Sum(super::proto::Sum {
            data_points: vec![super::proto::NumberDataPoint {
                attributes,
                start_time_unix_nano,
                time_unix_nano,
                value: Some(if series.metric == PhaseMetric::ElapsedSeconds {
                    super::proto::number_data_point::Value::AsDouble(value)
                } else {
                    super::proto::number_data_point::Value::AsInt(value as i64)
                }),
                flags: 0,
            }],
            aggregation_temporality: super::proto::AGGREGATION_TEMPORALITY_CUMULATIVE,
            is_monotonic,
        })),
    }
}

/// The oracle's `AIPerf timing counter|gauge metric: <CreditPhaseStats field>`
/// instrument description.
fn phase_metric_description(metric: PhaseMetric, is_monotonic: bool) -> String {
    let field = match metric {
        PhaseMetric::RequestsSent => "requests_sent",
        PhaseMetric::RequestsCompleted => "requests_completed",
        PhaseMetric::RequestsCancelled => "requests_cancelled",
        PhaseMetric::RequestErrors => "request_errors",
        PhaseMetric::SessionsSent => "sent_sessions",
        PhaseMetric::SessionsCompleted => "completed_sessions",
        PhaseMetric::SessionsCancelled => "cancelled_sessions",
        PhaseMetric::SessionTurns => "total_session_turns",
        PhaseMetric::RequestsInFlight => "in_flight_requests",
        PhaseMetric::SessionsInFlight => "in_flight_sessions",
        PhaseMetric::TimeoutTriggered => "timeout_triggered",
        PhaseMetric::GraceTimeoutTriggered => "grace_period_timeout_triggered",
        PhaseMetric::WasCancelled => "was_cancelled",
        PhaseMetric::ElapsedSeconds => "requests_elapsed_time",
    };
    if is_monotonic {
        format!("AIPerf timing counter: {field}")
    } else {
        format!("AIPerf timing gauge metric: {field}")
    }
}

/// The oracle's histogram instrument descriptions: `GenAI semconv metric: <name>`
/// for the mapped GenAI histograms and `AIPerf streaming metric: <native name>`
/// for every fallback record histogram.
fn histogram_description(name: &str) -> String {
    match name.strip_prefix("aiperf.") {
        Some(native) => format!("AIPerf streaming metric: {native}"),
        None => format!("GenAI semconv metric: {name}"),
    }
}

fn phase_metric_identity(metric: PhaseMetric) -> (&'static str, &'static str, bool) {
    match metric {
        PhaseMetric::RequestsSent => ("aiperf.timing.requests.sent", "1", true),
        PhaseMetric::RequestsCompleted => ("aiperf.timing.requests.completed", "1", true),
        PhaseMetric::RequestsCancelled => ("aiperf.timing.requests.cancelled", "1", true),
        PhaseMetric::RequestErrors => ("aiperf.timing.requests.errors", "1", true),
        PhaseMetric::SessionsSent => ("aiperf.timing.sessions.sent", "1", true),
        PhaseMetric::SessionsCompleted => ("aiperf.timing.sessions.completed", "1", true),
        PhaseMetric::SessionsCancelled => ("aiperf.timing.sessions.cancelled", "1", true),
        PhaseMetric::SessionTurns => ("aiperf.timing.sessions.turns_total", "1", true),
        PhaseMetric::RequestsInFlight => ("aiperf.timing.requests.in_flight", "1", false),
        PhaseMetric::SessionsInFlight => ("aiperf.timing.sessions.in_flight", "1", false),
        PhaseMetric::TimeoutTriggered => ("aiperf.timing.phase.timeout_triggered", "1", false),
        PhaseMetric::GraceTimeoutTriggered => {
            ("aiperf.timing.phase.grace_timeout_triggered", "1", false)
        }
        PhaseMetric::WasCancelled => ("aiperf.timing.phase.was_cancelled", "1", false),
        PhaseMetric::ElapsedSeconds => ("aiperf.timing.phase.elapsed_sec", "s", false),
    }
}

fn metric_identity(metric: LiveMetric) -> (String, &'static str) {
    match metric {
        LiveMetric::Duration => ("gen_ai.client.operation.duration".to_string(), "s"),
        LiveMetric::TimeToFirstChunk => (
            "gen_ai.client.operation.time_to_first_chunk".to_string(),
            "s",
        ),
        LiveMetric::TimePerOutputChunk => (
            "gen_ai.client.operation.time_per_output_chunk".to_string(),
            "s",
        ),
        LiveMetric::TokenUsage(_) => ("gen_ai.client.token.usage".to_string(), "{token}"),
        LiveMetric::Fallback {
            native_name,
            otel_unit,
        } => (fallback_histogram_name(native_name), otel_unit),
    }
}

fn metric_bounds(metric: LiveMetric) -> &'static [f64] {
    match metric {
        LiveMetric::Duration => super::DURATION_BOUNDS,
        LiveMetric::TimeToFirstChunk => super::TTFT_BOUNDS,
        LiveMetric::TimePerOutputChunk => super::TIME_PER_OUTPUT_CHUNK_BOUNDS,
        LiveMetric::TokenUsage(_) => super::TOKEN_USAGE_BOUNDS,
        LiveMetric::Fallback {
            otel_unit: "ns", ..
        } => NANOSECOND_FALLBACK_BOUNDARIES,
        LiveMetric::Fallback { .. } => FALLBACK_BOUNDARIES,
    }
}

fn benchmark_phase_str(phase: Phase) -> &'static str {
    match phase {
        Phase::Warmup => "warmup",
        Phase::Profiling => "profiling",
    }
}

/// A bool-valued OTLP `KeyValue`.
///
/// Not defined in `lib.rs` alongside `key_value`/`key_value_int`/`key_value_double`
/// because this file is the only current caller; move it there if a second one appears.
fn key_value_bool(key: &str, value: bool) -> super::proto::KeyValue {
    super::proto::KeyValue {
        key: key.to_string(),
        value: Some(super::proto::AnyValue {
            value: Some(super::proto::any_value::Value::BoolValue(value)),
        }),
    }
}

fn series_attributes(
    series: &LiveMetricSeries,
    metric_attributes: &[super::proto::KeyValue],
) -> Vec<super::proto::KeyValue> {
    let mut attributes = metric_attributes.to_vec();
    if let Some(model) = &series.model {
        attributes.push(super::key_value("gen_ai.request.model", model));
    }
    if let Some(phase_index) = series.phase_index {
        attributes.push(super::key_value_int(
            "aiperf.phase.index",
            phase_index as i64,
        ));
    }
    if let Some(phase_name) = &series.phase_name {
        attributes.push(super::key_value("aiperf.phase.name", phase_name));
    }
    if let Some(phase_kind) = &series.phase_kind {
        attributes.push(super::key_value("aiperf.phase.kind", phase_kind));
    }
    if let Some(worker_assignment_index) = series.worker_assignment_index {
        attributes.push(super::key_value_int(
            "aiperf.worker.id",
            worker_assignment_index as i64,
        ));
    }
    attributes.push(super::key_value(
        "aiperf.record_processor.id",
        &series.record_processor_id,
    ));
    attributes.push(super::key_value(
        "aiperf.benchmark_phase",
        benchmark_phase_str(series.benchmark_phase),
    ));
    attributes.push(key_value_bool("aiperf.was_cancelled", series.was_cancelled));
    attributes.push(key_value_bool("aiperf.has_error", series.has_error));
    if let Some(error_type) = series.error_type {
        attributes.push(super::key_value("error.type", error_type));
    }
    if let LiveMetric::TokenUsage(token_type) = series.metric {
        let value = match token_type {
            LiveTokenType::Input => "input",
            LiveTokenType::Output => "output",
        };
        attributes.push(super::key_value("gen_ai.token.type", value));
    }
    attributes
}

/// Partition a process event budget across producer lanes.
pub(crate) fn lane_capacities(
    capacity: usize,
    producer_count: usize,
) -> Result<Vec<usize>, LaneError> {
    if producer_count == 0 {
        return Err(LaneError::ZeroProducers);
    }
    if capacity < producer_count {
        return Err(LaneError::InsufficientCapacity {
            capacity,
            producer_count,
        });
    }
    let base = capacity / producer_count;
    let remainder = capacity % producer_count;
    Ok((0..producer_count)
        .map(|index| base + if index < remainder { 1 } else { 0 })
        .collect())
}

/// A lane configuration failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaneError {
    /// A lane cannot retain pending work without a slot.
    ZeroCapacity,
    /// A run must have at least one producer lane.
    ZeroProducers,
    /// The process budget cannot give every producer a pending-event slot.
    InsufficientCapacity {
        /// Total configured process event budget.
        capacity: usize,
        /// Number of producer lanes.
        producer_count: usize,
    },
}

impl std::fmt::Display for LaneError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroCapacity => formatter.write_str("OTLP lane capacity must be nonzero"),
            Self::ZeroProducers => formatter.write_str("OTLP needs at least one producer lane"),
            Self::InsufficientCapacity {
                capacity,
                producer_count,
            } => write!(
                formatter,
                "OTLP event budget {capacity} is smaller than {producer_count} producer lanes"
            ),
        }
    }
}

impl std::error::Error for LaneError {}
