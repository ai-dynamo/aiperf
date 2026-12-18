// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request dimensions and terminal response facts, independent of the metrics engine.

use std::{rc::Rc, sync::Arc};
use {
    crate::clock::Clock,
    crate::model::metrics::{AccumulatorSummary, MetricsConfig, ModelEndpoint, Phase},
};
use {
    crate::model::exchange::measure::RequestTrace, crate::model::exchange::measure::RichTraceData,
};

/// Optional workload dimensions registered before request arrival.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestMetricMetadata {
    /// Absolute zero-based request slot assigned before dispatch.
    pub request_index: Option<usize>,
    /// Client input measurement, when supplied independently of arrival's sizing
    /// hint. Outer `None` uses that hint; `Some(None)` explicitly preserves an
    /// absent count. A genuine measured zero is `Some(Some(0))`.
    pub client_input_tokens: Option<Option<u64>>,
    /// Resolved endpoint profile's count authority; absent uses the run default.
    /// Register before arrival: authority is latched then and later metadata
    /// updates must not undo transport-required server-count promotion.
    pub use_server_token_count: Option<bool>,
    /// Authoritative phase for summary masking.
    pub phase: Phase,
    /// Session sequence number, when the workload assigns one.
    pub session_num: Option<u64>,
    /// Zero-based turn index within a session.
    pub turn_index: u32,
    /// Worker identity for per-worker series.
    ///
    /// A shared handle, not an owned `String`: the executing worker builds its
    /// label once per shard and every request clones the handle, and this whole
    /// struct is cloned again per request when the worker-local observer
    /// registers it. `into_record` materializes the record's owned
    /// [`RecordIngest::worker_id`] once, at the record boundary.
    pub worker_id: Option<Arc<str>>,
    /// Global logical-worker placement sequence for virtual dry runs.
    pub worker_assignment_index: Option<u64>,
    /// Conversation identity for multi-turn series.
    pub conversation_id: Option<String>,
    /// Model and fully resolved endpoint selected for this request.
    pub dimensions: ModelEndpoint,
    /// External request correlation id.
    pub correlation_id: Option<String>,
    /// Source audio duration for ASR real-time-factor metrics.
    pub audio_duration_s: Option<f64>,
    /// Whether arrival represents a genuine source-issued credit whose
    /// queue/effective latency should be reported. The source owns eligibility:
    /// fixed-schedule entries issue credits too; readiness alone is not credit.
    pub has_credit_timestamp: bool,
    /// This request was a non-generating prewarm (authored `generate: false`).
    /// Excluded from every aggregate.
    pub is_prewarm: bool,
    /// Whether the operator explicitly authored an output-length target
    /// (`--osl`, a per-turn `max_tokens`, etc.) for this request.
    ///
    /// `on_arrival`'s `requested_output_length` argument always carries a
    /// concrete `usize` -- the dataset seam substitutes an internal
    /// buffer-sizing default (e.g. the synthetic OSL distribution's expected
    /// value, or `1`) when nothing was authored, so trace/capacity
    /// pre-allocation always has a sane hint to work from. That default must
    /// never surface as `RequestedOutputSequenceLength`, matching Python's
    /// `RequestedOSLMetric`, which raises `NoMetricValue` when unauthored.
    /// Defaults to `true` so call sites that never populate this field (dry
    /// run, graph execution, tests) keep prior always-present
    /// behavior.
    pub requested_output_tokens_authored: bool,
    /// Fixed-schedule replay send offset: actual send time minus the turn's
    /// offered absolute schedule timestamp, in nanoseconds. `None` for every
    /// non-fixed-schedule workload and for delay-scheduled continuation turns,
    /// which carry no absolute intended time
    /// (`crate::dispatch::turn::TurnToSend::timestamp_ms` is `None`).
    ///
    /// Feeds [`MetricTagId::ReplaySendScheduleOffset`], the raw
    /// column the `replay_sched_lag_*` family is injected from
    /// (`aiperf_results::metrics::accumulator`'s `inject_replay_sched_lag`).
    pub schedule_offset_ns: Option<i64>,
    /// Loader-specific origin label (Weka reconstruction kind, SPEED-Bench
    /// category), exported as `metadata.source_kind` on each record so a run
    /// over an aggregate split stays per-category attributable.
    pub source_kind: Option<String>,
    /// Original trace request identity, independent of issued cursor position.
    pub replay_source: Option<crate::model::exchange::replay_source::ReplaySource>,
    /// Oracle `agent_depth` for DAG branch records (0 for a root session,
    /// parent depth + 1 for branch children); 0 on every non-DAG request.
    /// Like `turn_index`, retained even when per-record dimensions are blanked.
    pub agent_depth: u32,
    /// Oracle `parent_correlation_id`: the parent session's correlation id for
    /// post-turn FORK/SPAWN branch children; `None` for root and pre-session
    /// SPAWN records and every non-DAG request. Blanked with the other
    /// per-record identities when dimensions are not retained.
    pub parent_correlation_id: Option<String>,
    /// Oracle `root_correlation_id` (`effective_root_correlation_id`): the
    /// lineage root's correlation id. `None` when no lineage was registered;
    /// record rows fall back to the record's own non-empty correlation id.
    /// Blanked with the other per-record identities when dimensions are not
    /// retained.
    pub root_correlation_id: Option<String>,
    /// Pre-rendered cache-bust marker text for the record's session history
    /// (oracle `Credit.cache_bust_marker`, whitespace edges included); `None`
    /// when cache-bust is disabled. Chained from the issuing turn/credit.
    /// Blanked with the other per-record identities when dimensions are not
    /// retained (the marker is payload content).
    pub cache_bust_marker: Option<String>,
    /// Oracle `CacheBustTarget` snake value; present exactly when
    /// `cache_bust_marker` is.
    pub cache_bust_target: Option<String>,
    /// A loop scenario sent this request for load, not for measurement. Not a
    /// per-record dimension: kept when dimensions are blanked, because it
    /// decides whether the record reaches any aggregate.
    pub outside_slice: bool,
    /// The loop lane whose measured slice holds this request. Not a per-record
    /// dimension: kept when dimensions are blanked.
    pub slice_lane: Option<u32>,
    /// The request was sent with a one-token generation override (a priming
    /// request), so a reply without content is still a valid answer.
    pub asked_for_one_token: bool,
    /// Planned agent-workload facts (`generated_agent` only). Not a per-record
    /// dimension: kept when dimensions are blanked.
    pub agent: Option<Box<crate::model::metrics::ingest::AgentRecordFields>>,
    /// The workflow phase identity the observer writes onto this request's
    /// record. `None` leaves the columns empty for a capture path that stamps
    /// them later; a hosted run, which exports the observer's record as is,
    /// supplies it here.
    pub phase_identity: Option<crate::model::metrics::ingest::RecordPhaseIdentity>,
}

impl Default for RequestMetricMetadata {
    fn default() -> Self {
        Self {
            request_index: None,
            client_input_tokens: None,
            use_server_token_count: None,
            phase: Phase::Profiling,
            session_num: None,
            turn_index: 0,
            worker_id: None,
            worker_assignment_index: None,
            conversation_id: None,
            dimensions: ModelEndpoint::default(),
            correlation_id: None,
            audio_duration_s: None,
            has_credit_timestamp: true,
            is_prewarm: false,
            requested_output_tokens_authored: true,
            schedule_offset_ns: None,
            source_kind: None,
            replay_source: None,
            agent_depth: 0,
            parent_correlation_id: None,
            root_correlation_id: None,
            cache_bust_marker: None,
            cache_bust_target: None,
            outside_slice: false,
            slice_lane: None,
            asked_for_one_token: false,
            agent: None,
            phase_identity: None,
        }
    }
}

/// Transport facts available after one request reaches terminal.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NativeResponseMetadata {
    /// Clock timestamp when transport dispatch began.
    pub start_ns: Option<i64>,
    /// Clock timestamp when transport dispatch ended.
    pub end_ns: Option<i64>,
    /// Clock timestamp of the last response that carried meaningful content,
    /// distinct from `end_ns` when a trailing usage-only chunk or `[DONE]`
    /// frame follows with no intervening await. `None` when no response ever
    /// carried content.
    pub last_content_ns: Option<i64>,
    /// Authoritative server-reported prompt tokens.
    pub prompt_tokens: Option<u64>,
    /// Authoritative server-reported completion tokens.
    pub completion_tokens: Option<u64>,
    /// Fine-grained transport timings and byte/chunk counters.
    pub http: RequestTrace,
    /// Retained rich HTTP trace, present only when the run requests
    /// `--export-http-trace`. Raw clock domain at construction; rebased to
    /// run-origin-relative by the observer response boundary
    /// alongside the other timestamps.
    pub trace_data: Option<Box<RichTraceData>>,
    /// Observed cancellation instant on the dispatch clock
    /// (`RequestRecord::cancellation_ns`), carried independently of the
    /// terminal classification: a cancellation that raced a completed response
    /// is still observed. `None` when no cancellation was observed; rebased to
    /// run-origin-relative by `record_response` like the other timestamps.
    pub cancellation_ns: Option<i64>,
}

/// Measurement authority used by owned request-report reconciliation.
///
/// Transports depend on these callbacks, never on a concrete accumulator.
/// Dimension registration and response retention are the supertrait's
/// [`RequestObserver::register_metadata`] and [`RequestObserver::record_response`].
///
/// [`RequestObserver::register_metadata`]: crate::model::exchange::dispatch::RequestObserver::register_metadata
/// [`RequestObserver::record_response`]: crate::model::exchange::dispatch::RequestObserver::record_response
pub trait ReportObserver: crate::model::exchange::dispatch::RequestObserver {
    /// Read the original operation scalar authority.
    fn request_scalars(
        &self,
        uuid: uuid::Uuid,
    ) -> Option<crate::model::exchange::dispatch::ObservedRequestScalars>;
    /// Retain the producer error without replacing terminal authority.
    fn record_error(&self, uuid: uuid::Uuid, error: crate::model::exchange::measure::ErrorDetails);
    /// Copy a terminal row without consuming it.
    fn snapshot_record(
        &self,
        uuid: uuid::Uuid,
        ordinal: u64,
    ) -> Option<crate::model::metrics::RecordIngest>;
    /// Consume one terminal row exactly once.
    fn drain_terminal_record(
        &self,
        uuid: uuid::Uuid,
        ordinal: u64,
    ) -> Option<crate::model::metrics::RecordIngest>;
}

/// Owned native-summary reduction, independent of the observer's local-loop state.
pub type NativeReportFinalizer = Box<dyn FnOnce() -> AccumulatorSummary + Send>;

/// A report observer that can drain its retained facts into a native summary.
///
/// Workload execution owns when requests run and when the summary boundary is
/// captured. The results crate owns how those observations become metrics.
pub trait NativeReportObserver: ReportObserver {
    /// Drain retained request facts at an absolute clock boundary.
    fn take_finalizer_at(&self, finish_ns: i64) -> NativeReportFinalizer;
}

/// Construction capability supplied by the crate that owns native accumulation.
pub trait NativeReportObserverFactory: Sync {
    /// Construct one observer on the caller's local loop.
    fn create(
        &self,
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        config: MetricsConfig,
        retain_record_dimensions: bool,
    ) -> Rc<dyn NativeReportObserver>;
}
