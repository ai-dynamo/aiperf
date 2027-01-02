// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Translation from boundary observer events into native metric records.
//!
//! The join between request events and metric records depends only on the
//! boundary [`Clock`] plus the observation vocabulary in
//! [`aiperf_core::model::exchange::dispatch`], so it lives beside the metrics engine rather than
//! in the runtime. It is single-loop `Rc`/`RefCell` state and performs one
//! absolute-request-index-addressed accumulator pass after all request tasks
//! drain.

use std::cell::RefCell;
use std::rc::Rc;

use crate::metrics::accumulator::MetricsAccumulator;
use aiperf_core::clock::Clock;
use aiperf_core::fsio::quantity::Ts;
use aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics;
use aiperf_core::model::exchange::dispatch::ObservedLoadReport;
use aiperf_core::model::exchange::dispatch::ObservedRequestScalars;
use aiperf_core::model::exchange::dispatch::ObservedRoundTripMetrics;
use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::exchange::dispatch::ObservedTokenKind;
use aiperf_core::model::exchange::dispatch::ObservedTransportRoute;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::FrameKind;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::RichTraceData;
use aiperf_core::model::metrics::accumulator::{AccumulatorSummary, MetricsConfig};
use aiperf_core::model::metrics::ingest::{
    RecordIngest, TokenCounts, Trace, TransportRouteMetadata, UsageMetrics,
};
use aiperf_core::model::metrics::sample::{Sample, Why};
use aiperf_core::model::metrics::value::MetricValue;
use aiperf_core::model::report::metric_tag::MetricTagId;
use rustc_hash::FxHashMap;
use uuid::Uuid;

use {
    aiperf_core::model::metrics::observer_metadata::NativeReportFinalizer,
    aiperf_core::model::metrics::observer_metadata::NativeReportObserver,
    aiperf_core::model::metrics::observer_metadata::NativeReportObserverFactory,
    aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata,
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
};

/// The two non-obvious reconciliation rules an observed field may declare.
///
/// A `RequestObserver` callback can fire more than once per request — a
/// transport may report usage in a dedicated frame and again in its terminal,
/// or re-report a route after a fallback. Each field on [`PendingRequest`] fed
/// by a callback declares its rule at its declaration; the two that are a bare
/// assignment (last-write-wins and unconditional overwrite) are written inline,
/// and only these two, which discard or condition on the incoming value, are
/// worth a name.
mod reconcile {
    /// Keep the first value; later observations are ignored.
    ///
    /// For facts that are true once and cannot be revised — a request is
    /// dispatched once, and reaches terminal once.
    pub fn first_write_wins<T>(slot: &mut Option<T>, incoming: T) {
        slot.get_or_insert(incoming);
    }

    /// Replace only when the incoming value is present; absence is not news.
    ///
    /// For fields a transport may re-report with the value omitted, where the
    /// omission means "nothing to add" rather than "it is now unknown".
    pub fn present_wins<T>(slot: &mut Option<T>, incoming: Option<T>) {
        if let Some(value) = incoming {
            *slot = Some(value);
        }
    }
}

#[derive(Clone, Debug)]
struct PendingRequest {
    /// Reconciliation: set once at arrival; no callback revises it.
    credit_issued_ns: i64,
    /// Reconciliation: first-write-wins — a request is admitted once.
    dispatch_start_ns: Option<i64>,
    /// Reconciliation: first-write-wins — the first terminal is the terminal.
    terminal_ns: Option<i64>,
    response: PendingResponseMetadata,
    /// Reconciliation: last-write-wins for producer-owned diagnostics; absence
    /// is never synthesized from the terminal status. Boxed to keep the common
    /// successful request's pending state compact.
    error_details: Option<Box<ErrorDetails>>,
    /// Client-side input tokens: the dataset-authored length given at arrival
    /// until the sink reports the sent body's post-response count
    /// ([`RequestObserver::on_input_tokens`]), which replaces it, absence
    /// included.
    input_tokens: Option<u64>,
    requested_output_tokens: u64,
    /// Worker-local frame log, consumed once at fold.
    trace: Trace,
    /// Tokenizer-derived visible output/reasoning token counts over the fully
    /// reconstructed response text, when a worker-local tokenizer is
    /// configured (see [`RequestObserver::on_visible_output_tokens`]). Takes
    /// precedence over the per-frame token counts when present.
    visible_output_tokens: Option<u64>,
    visible_reasoning_tokens: Option<u64>,
    /// `trace.output_tokens()`/`trace.reasoning_tokens()` are only an honest
    /// token count when every frame arrived through
    /// [`RequestObserver::on_output_tokens`], which carries a transport-real
    /// per-frame count. [`RequestObserver::on_classified_token`] (and its
    /// `on_token` default) hardcodes exactly one token per call regardless of
    /// how much text the chunk actually carried, so a trace containing even
    /// one such frame undercounts and must not stand in for the tokenizer
    /// channel. Starts `true`; latched `false` the first time a
    /// classified-token frame is pushed.
    chunk_count_reliable: bool,
    /// The first content-bearing frame was an explicit empty chunk retained
    /// under the chat `allow_empty_content` opt-in. Latched when the trace is
    /// still empty as an empty-content frame arrives; the oracle's ITL divisor
    /// then returns the whole OSL rather than `OSL - 1`.
    first_content_explicit_empty: bool,
    /// Reconciliation: field-wise present-wins across repeated reports.
    endpoint_metrics: Option<Box<ObservedEndpointMetrics>>,
    /// Capability-gated: initialized as `Absent(TransportLacks)` — only
    /// OpenAI-shaped HTTP transports carry this data. gRPC and WebSocket
    /// transports leave it untouched, so absence is a named declaration rather
    /// than a silent `None`. Reconciliation: last-write-wins on the value path.
    spec_decode_acceptance: Sample<Box<ObservedSpecDecodeAcceptance>>,
    spec_decode_zero_step: bool,
    /// Capability-gated: same pattern as `spec_decode_acceptance` — the ORCA
    /// load-report header is HTTP-only.
    load_report: Sample<Box<ObservedLoadReport>>,
    /// Reconciliation: last-write-wins — computed once at drain, revisable.
    round_trip_metrics: Option<ObservedRoundTripMetrics>,
    /// Reconciliation: last-write-wins — a fallback revises the route.
    transport_route: Option<ObservedTransportRoute>,
    /// Reconciliation: field-wise merge into the presence bitset.
    observed_usage: CompactObservedUsage,
    /// Reconciliation: first-write-wins — the first terminal is the terminal.
    terminal: Option<ReplayTerminalStatus>,
    /// Cancellation does not own dispatch once response accounting begins.
    is_response_settled: bool,
    metadata: RequestMetricMetadata,
    /// Emit server `usage.prompt_tokens` as the input-sequence-length instead of
    /// the client-tokenized `input_tokens`.
    use_server_token_count: bool,
    prefer_server_output_token_count: bool,
    input_token_eligible: bool,
    produces_tokens: bool,
}

#[derive(Clone, Debug, Default)]
struct PendingResponseMetadata {
    start_ns: Option<i64>,
    end_ns: Option<i64>,
    last_content_ns: Option<i64>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    http: Option<Box<RequestTrace>>,
    /// Run-origin-relative rich trace, retained for the records writer.
    trace_data: Option<Box<RichTraceData>>,
    /// Run-origin-relative observed cancellation instant, if any.
    cancellation_ns: Option<i64>,
}

// Fixed compact observation layout, not a tunable runtime resource limit.
const OBSERVED_USAGE_FIELD_COUNT: usize = 15;
const _: () = assert!(OBSERVED_USAGE_FIELD_COUNT <= u16::BITS as usize);

/// Slot of each [`ObservedUsage`] count in [`CompactObservedUsage`], in the
/// order [`CompactObservedUsage::set`] packs them.
mod usage_slot {
    pub(super) const PROMPT_TOKENS: usize = 0;
    pub(super) const COMPLETION_TOKENS: usize = 1;
    pub(super) const TOTAL_TOKENS: usize = 2;
    pub(super) const REASONING_TOKENS: usize = 3;
    pub(super) const PROMPT_CACHE_READ_TOKENS: usize = 4;
    pub(super) const PROMPT_CACHE_WRITE_TOKENS: usize = 5;
    pub(super) const PROMPT_CACHE_MISS_TOKENS: usize = 6;
    pub(super) const PROMPT_AUDIO_TOKENS: usize = 7;
    pub(super) const COMPLETION_AUDIO_TOKENS: usize = 8;
    pub(super) const ACCEPTED_PREDICTION_TOKENS: usize = 9;
    pub(super) const REJECTED_PREDICTION_TOKENS: usize = 10;
    pub(super) const TOOL_USE_PROMPT_TOKENS: usize = 11;
    pub(super) const FIRST_CONTENT_CHUNK_TOKENS: usize = 12;
    pub(super) const OUTPUT_TOKEN_IDS_COUNT: usize = 13;
    pub(super) const SERVER_ERROR_INPUT: usize = 14;
}

#[derive(Clone, Copy, Debug, Default)]
struct CompactObservedUsage {
    values: [usize; OBSERVED_USAGE_FIELD_COUNT],
    present: u16,
    prompt_audio_seconds: Option<f64>,
}

impl CompactObservedUsage {
    fn set(&mut self, usage: ObservedUsage) {
        let values: [Option<usize>; OBSERVED_USAGE_FIELD_COUNT] = [
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            usage.reasoning_tokens,
            usage.prompt_cache_read_tokens,
            usage.prompt_cache_write_tokens,
            usage.prompt_cache_miss_tokens,
            usage.prompt_audio_tokens,
            usage.completion_audio_tokens,
            usage.accepted_prediction_tokens,
            usage.rejected_prediction_tokens,
            usage.tool_use_prompt_tokens,
            usage.first_content_chunk_tokens,
            usage.output_token_ids_count,
            usage.server_error_input,
        ];
        for (index, value) in values.into_iter().enumerate() {
            if let Some(value) = value {
                self.values[index] = value;
                self.present |= 1 << index;
            }
        }
        if let Some(value) = usage.prompt_audio_seconds.filter(|value| value.is_finite()) {
            self.prompt_audio_seconds = Some(value);
        }
    }

    fn get(self, index: usize) -> Option<usize> {
        (self.present & (1 << index) != 0).then_some(self.values[index])
    }

    fn to_observed_usage(self) -> ObservedUsage {
        ObservedUsage {
            prompt_tokens: self.get(usage_slot::PROMPT_TOKENS),
            completion_tokens: self.get(usage_slot::COMPLETION_TOKENS),
            total_tokens: self.get(usage_slot::TOTAL_TOKENS),
            reasoning_tokens: self.get(usage_slot::REASONING_TOKENS),
            prompt_cache_read_tokens: self.get(usage_slot::PROMPT_CACHE_READ_TOKENS),
            prompt_cache_write_tokens: self.get(usage_slot::PROMPT_CACHE_WRITE_TOKENS),
            prompt_cache_miss_tokens: self.get(usage_slot::PROMPT_CACHE_MISS_TOKENS),
            prompt_audio_tokens: self.get(usage_slot::PROMPT_AUDIO_TOKENS),
            completion_audio_tokens: self.get(usage_slot::COMPLETION_AUDIO_TOKENS),
            accepted_prediction_tokens: self.get(usage_slot::ACCEPTED_PREDICTION_TOKENS),
            rejected_prediction_tokens: self.get(usage_slot::REJECTED_PREDICTION_TOKENS),
            tool_use_prompt_tokens: self.get(usage_slot::TOOL_USE_PROMPT_TOKENS),
            first_content_chunk_tokens: self.get(usage_slot::FIRST_CONTENT_CHUNK_TOKENS),
            first_content_chunk_usage_seen: false,
            output_token_ids_count: self.get(usage_slot::OUTPUT_TOKEN_IDS_COUNT),
            server_error_input: self.get(usage_slot::SERVER_ERROR_INPUT),
            prompt_audio_seconds: self.prompt_audio_seconds,
        }
    }
}

#[derive(Debug, Default)]
struct ObserverState {
    requests: Vec<Option<PendingEntry>>,
    request_slots: FxHashMap<Uuid, usize>,
    arrival_count: usize,
    metadata: FxHashMap<Uuid, RequestMetricMetadata>,
    /// Row slots vacated by [`Self::take_terminal`], available for reuse by a
    /// later arrival that has no externally-assigned `request_index`. This keeps
    /// the `requests` Vec bounded to the concurrent in-flight count when one
    /// observer is shared across a worker's whole run and every record is drained
    /// on terminal (the graph and sketch paths). Exact retain paths never drain
    /// mid-run, so this list stays empty and slot assignment is unchanged.
    free_slots: Vec<usize>,
    /// Server-usage disclosures latched across every record this observer
    /// finalizes or drains.
    usage_warnings: UsageWarnings,
}

/// Server-count usage disclosures, latched once per observer.
///
/// The reference warns on every affected record. A server that never reports
/// usage would then log once per request from the terminal path, so each
/// disclosure is emitted on its first occurrence and the total is reported
/// once when the observer finalizes.
#[derive(Debug, Default)]
struct UsageWarnings {
    missing_usage: u64,
    inconsistent_reasoning: u64,
}

impl UsageWarnings {
    /// Counts a record without server usage; true on the first one.
    fn is_first_missing_usage(&mut self) -> bool {
        self.missing_usage += 1;
        self.missing_usage == 1
    }

    /// Counts a record whose reasoning exceeds completion; true on the first one.
    fn is_first_inconsistent_reasoning(&mut self) -> bool {
        self.inconsistent_reasoning += 1;
        self.inconsistent_reasoning == 1
    }

    /// Reports the totals when a disclosure repeated after its first warning.
    fn report_repeats(&self) {
        if self.missing_usage > 1 || self.inconsistent_reasoning > 1 {
            tracing::warn!(
                missing_usage_requests = self.missing_usage,
                inconsistent_usage_requests = self.inconsistent_reasoning,
                "Server token usage warnings repeated across requests; each was logged once."
            );
        }
    }
}

#[derive(Debug)]
struct PendingEntry {
    uuid: Uuid,
    request: PendingRequest,
}

impl ObserverState {
    fn request(&self, uuid: Uuid) -> Option<&PendingRequest> {
        let slot = *self.request_slots.get(&uuid)?;
        Some(&self.requests.get(slot)?.as_ref()?.request)
    }

    fn request_mut(&mut self, uuid: Uuid) -> Option<&mut PendingRequest> {
        let slot = *self.request_slots.get(&uuid)?;
        Some(&mut self.requests.get_mut(slot)?.as_mut()?.request)
    }

    fn take_terminal(&mut self, uuid: Uuid) -> Option<PendingEntry> {
        let slot = *self.request_slots.get(&uuid)?;
        self.requests.get(slot)?.as_ref()?.request.terminal?;
        self.request_slots.remove(&uuid);
        let entry = self.requests.get_mut(slot)?.take();
        if entry.is_some() {
            // The row is now vacant; offer it to the next unindexed arrival so a
            // shared observer's row Vec stays bounded to concurrent in-flight.
            self.free_slots.push(slot);
        }
        entry
    }
}

/// Observer-backed native metrics collector sharing the runtime's clock origin.
pub struct NativeMetricsObserver {
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    state: RefCell<ObserverState>,
    accumulator: RefCell<MetricsAccumulator>,
    retain_record_dimensions: bool,
    /// Run-default authority, overridden by pre-arrival resolved-profile metadata.
    /// Strict server-count policy collectors retain this default at their seam.
    use_server_token_count: bool,
    prefer_server_output_token_count: bool,
    input_token_eligible: bool,
    produces_tokens: bool,
}

/// Final aggregate plus the exact request records that produced it.
///
/// Retaining records here lets exporters and convergence consumers reuse
/// [`MetricsAccumulator`] formulas without reconstructing metrics from lossy
/// report statistics.
pub struct NativeMetricsCollection {
    /// Aggregate over every finalized request.
    pub summary: AccumulatorSummary,
    /// Finalized request facts in ascending absolute request-slot order, each
    /// paired with the true drain [`Uuid`] of the request that produced it.
    ///
    /// The uuid is the request's dispatch identity, not `RecordIngest.correlation_id`:
    /// in aggregate-only mode `correlation_id` is the empty string for every
    /// record, so a coordinator that must re-associate a record with its
    /// dispatch identity keys on this uuid. Consumers that only re-ingest the
    /// records (offline direct-graph reports) ignore it.
    pub records: Vec<(Uuid, RecordIngest)>,
}

/// Owned post-drain native-metrics reduction.
///
/// The value contains no clock, `Rc`, observer, or runtime handle, so an
/// offline runtime may move it to a worker after all deterministic callbacks
/// have completed.
pub struct NativeMetricsFinalizer {
    finish_ns: i64,
    state: ObserverState,
    accumulator: MetricsAccumulator,
}

impl NativeMetricsObserver {
    /// Creates an observer with explicit accumulator configuration.
    pub fn new(clock: Rc<dyn Clock>, origin_ns: i64, config: MetricsConfig) -> Self {
        let use_server_token_count = config.use_server_token_count;
        let prefer_server_output_token_count = config.prefer_server_output_token_count;
        let input_token_eligible = config
            .run_capabilities
            .contains(aiperf_core::model::metrics::capabilities::Capabilities::TOKENIZES_INPUT);
        let produces_tokens = config
            .run_capabilities
            .contains(aiperf_core::model::metrics::capabilities::Capabilities::OUTPUT_TOKENS);
        Self {
            clock,
            origin_ns,
            state: RefCell::new(ObserverState::default()),
            accumulator: RefCell::new(MetricsAccumulator::with_config(config)),
            retain_record_dimensions: true,
            use_server_token_count,
            prefer_server_output_token_count,
            input_token_eligible,
            produces_tokens,
        }
    }

    /// Creates an aggregate-only observer without export/join-only row identities.
    pub fn new_aggregate_only(clock: Rc<dyn Clock>, origin_ns: i64, config: MetricsConfig) -> Self {
        let mut observer = Self::new(clock, origin_ns, config);
        observer.retain_record_dimensions = false;
        observer
    }

    /// Configured default count authority, before any request-local override.
    pub const fn uses_server_token_counts_by_default(&self) -> bool {
        self.use_server_token_count
    }

    /// Copy scalar authority before response/terminal reconciliation can reclaim it.
    /// This neither constructs an ingest row nor clones retained token frames.
    pub fn request_scalars(&self, uuid: Uuid) -> Option<ObservedRequestScalars> {
        let state = self.state.borrow();
        let request = state.request(uuid)?;
        Some(ObservedRequestScalars {
            credit_issued_ns: request.credit_issued_ns,
            dispatch_start_ns: request.dispatch_start_ns,
            first_token_ns: request.trace.first_token_ns(),
            last_token_ns: request.trace.last_token_ns(),
            token_frame_count: request
                .trace
                .frames
                .iter()
                .filter(|frame| frame.kind == FrameKind::TokenEmission)
                .count(),
            usage: request.observed_usage.to_observed_usage(),
            first_content_chunk_explicit_empty: request.first_content_explicit_empty,
        })
    }

    /// Retains the producer's structured failure without inferring a stage
    /// from terminal status. Call before [`Self::record_response`], which may
    /// release the identity lookup in dimension-free runs. Artifact writers
    /// remain responsible for their full-detail or suite-typed-only projection.
    pub fn record_error(&self, uuid: Uuid, error: ErrorDetails) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.error_details = Some(Box::new(error));
        }
    }

    /// Snapshot one terminal request without consuming collector state.
    ///
    /// Live exporters use this after terminal metadata and transport facts are
    /// complete. The normal finalizer still owns aggregate construction, so a
    /// best-effort side channel cannot alter the authoritative report.
    pub fn snapshot_record(&self, uuid: Uuid, ordinal: u64) -> Option<RecordIngest> {
        let finish_ns = self.relative_now_ns();
        self.state
            .borrow()
            .request(uuid)
            .cloned()
            .map(|request| request.into_record(uuid, ordinal, finish_ns, None))
    }

    /// Move one terminal request out of the observer without cloning token data.
    ///
    /// Worker-local streaming collectors use this when the returned record is
    /// transferred to a coordinator that owns final aggregation. The request
    /// must already have received its terminal callback; nonterminal or unknown
    /// UUIDs return `None` without changing observer state.
    pub fn drain_terminal_record(&self, uuid: Uuid, ordinal: u64) -> Option<RecordIngest> {
        let finish_ns = self.relative_now_ns();
        let mut state = self.state.borrow_mut();
        let entry = state.take_terminal(uuid)?;
        Some(entry.request.into_record(
            entry.uuid,
            ordinal,
            finish_ns,
            Some(&mut state.usage_warnings),
        ))
    }

    /// Total arrivals and terminal records still retained by this observer.
    pub fn record_counts(&self) -> (usize, usize) {
        let state = self.state.borrow();
        (state.arrival_count, state.request_slots.len())
    }

    /// Finalizes every retained request and returns the full native summary.
    ///
    /// Requests are visited in ascending absolute request-slot order, and every
    /// metric column is written to that same indexed slot.
    pub fn finish(&self) -> AccumulatorSummary {
        self.finish_at(self.clock.now_ns())
    }

    /// Finalizes every retained request at an already captured absolute clock
    /// timestamp.
    ///
    /// Offline runtimes use this after their deterministic event loop has
    /// drained. Capturing the boundary before leaving the loop lets expensive
    /// aggregate reduction run later without extending incomplete records or
    /// changing any simulated timestamp.
    pub fn finish_at(&self, finish_ns: i64) -> AccumulatorSummary {
        self.take_finalizer_at(finish_ns).finish()
    }

    /// Drain observer state into a runtime-neutral owned finalizer.
    pub fn take_finalizer_at(&self, finish_ns: i64) -> NativeMetricsFinalizer {
        let (finish_ns, state, accumulator) = self.take_finalization_state(finish_ns);
        NativeMetricsFinalizer {
            finish_ns,
            state,
            accumulator,
        }
    }

    /// Finalizes every retained request while preserving its ingestion facts.
    ///
    /// The records and summary are created by one pass over absolute request
    /// slots. This method consumes the observer state just like [`Self::finish`];
    /// calling either finalizer again returns an empty collection.
    pub fn finish_with_records(&self) -> NativeMetricsCollection {
        self.take_finalizer_at(self.clock.now_ns())
            .finish_with_records()
    }

    fn take_finalization_state(&self, finish_ns: i64) -> (i64, ObserverState, MetricsAccumulator) {
        (
            finish_ns.saturating_sub(self.origin_ns),
            std::mem::take(&mut *self.state.borrow_mut()),
            std::mem::take(&mut *self.accumulator.borrow_mut()),
        )
    }

    fn relative_now_ns(&self) -> i64 {
        self.clock.now_ns().saturating_sub(self.origin_ns)
    }

    fn relative_absolute_ns(&self, timestamp_ns: i64) -> i64 {
        timestamp_ns.saturating_sub(self.origin_ns)
    }
}

impl NativeMetricsFinalizer {
    /// Reduce retained request facts into the native aggregate.
    pub fn finish(self) -> AccumulatorSummary {
        let finish_ns = self.finish_ns;
        let mut accumulator = self.accumulator;
        let ObserverState {
            requests,
            mut usage_warnings,
            ..
        } = self.state;
        for (slot, entry) in requests.into_iter().enumerate() {
            let Some(entry) = entry else {
                continue;
            };
            let record = entry.request.into_record(
                entry.uuid,
                slot as u64,
                finish_ns,
                Some(&mut usage_warnings),
            );
            accumulator.process_record(&record);
        }
        usage_warnings.report_repeats();
        accumulator.summarize()
    }

    /// Reduce retained request facts while preserving their ingestion records.
    pub fn finish_with_records(self) -> NativeMetricsCollection {
        let finish_ns = self.finish_ns;
        let mut accumulator = self.accumulator;
        let ObserverState {
            requests,
            arrival_count,
            mut usage_warnings,
            ..
        } = self.state;
        let mut records = Vec::with_capacity(arrival_count);
        for (slot, entry) in requests.into_iter().enumerate() {
            let Some(entry) = entry else {
                continue;
            };
            let uuid = entry.uuid;
            let record =
                entry
                    .request
                    .into_record(uuid, slot as u64, finish_ns, Some(&mut usage_warnings));
            accumulator.process_record(&record);
            records.push((uuid, record));
        }
        usage_warnings.report_repeats();
        NativeMetricsCollection {
            summary: accumulator.summarize(),
            records,
        }
    }
}

impl PendingRequest {
    fn into_record(
        self,
        uuid: Uuid,
        ordinal: u64,
        finish_ns: i64,
        usage_warnings: Option<&mut UsageWarnings>,
    ) -> RecordIngest {
        // One walk of the frame log for every trace-derived field below; each
        // `Trace` accessor is an independent O(frames) scan.
        let trace = self.trace.summarize();
        let start_ns = self
            .response
            .start_ns
            .or(self.dispatch_start_ns)
            .unwrap_or(self.credit_issued_ns);
        let end_ns = self
            .response
            .end_ns
            .or(self.terminal_ns)
            .unwrap_or(finish_ns);
        let terminal = self.terminal.unwrap_or(ReplayTerminalStatus::Failed);
        // Absent unless the request's producer exports this record as is; the
        // live capture paths stamp these columns after the observer.
        let phase_identity = self.metadata.phase_identity.unwrap_or_default();
        let completion_tokens = self.response.completion_tokens.or_else(|| {
            self.observed_usage
                .get(usage_slot::COMPLETION_TOKENS)
                .map(|value| value as u64)
        });
        let prompt_tokens = self.response.prompt_tokens.or_else(|| {
            self.observed_usage
                .get(usage_slot::PROMPT_TOKENS)
                .map(|value| value as u64)
        });
        let endpoint_metrics = self
            .endpoint_metrics
            .as_deref()
            .copied()
            .unwrap_or_default();
        let mut metric_overrides = Vec::new();
        if terminal == ReplayTerminalStatus::Completed {
            if let Some(value) = self
                .round_trip_metrics
                .and_then(|metrics| metrics.last_send_to_last_content_ns)
                .filter(|value| *value >= 0)
            {
                metric_overrides.push((
                    MetricTagId::TimeToLastRoundTrip,
                    MetricValue::Finite(value as f64),
                ));
            }
            if let Some(value) = self
                .round_trip_metrics
                .and_then(|metrics| metrics.mean_timestamp_lag_ns)
                .filter(|value| value.is_finite() && *value >= 0.0)
            {
                metric_overrides.push((
                    MetricTagId::AverageRoundTripTime,
                    MetricValue::Finite(value),
                ));
            }
        }
        if let Some(offset_ns) = self.metadata.schedule_offset_ns {
            metric_overrides.push((
                MetricTagId::ReplaySendScheduleOffset,
                MetricValue::Finite(offset_ns as f64),
            ));
        }
        if let Some(usage_warnings) = usage_warnings
            && self.use_server_token_count
        {
            let reasoning_tokens = self
                .observed_usage
                .get(usage_slot::REASONING_TOKENS)
                .map(|value| value as u64);
            // Server output (completion minus reasoning) is absent exactly when
            // completion is, so the reference's three-way absence test reads it
            // directly.
            if prompt_tokens.is_none()
                && completion_tokens.is_none()
                && reasoning_tokens.is_none()
                && usage_warnings.is_first_missing_usage()
            {
                tracing::warn!(
                    "Server did not provide token usage information. Token count metrics will be unavailable. Verify that your API endpoint supports usage reporting (stream_options are automatically configured for OpenAI-compatible endpoints)."
                );
            }
            if let (Some(completion), Some(reasoning)) = (completion_tokens, reasoning_tokens)
                && completion < reasoning
                && usage_warnings.is_first_inconsistent_reasoning()
            {
                tracing::warn!(
                    completion_tokens = completion,
                    reasoning_tokens = reasoning,
                    "Server reported inconsistent token counts. Clamping output tokens to 0."
                );
            }
        }
        // Fall back to the frame-log count only when every frame carried an
        // honest transport-real per-frame token count (`on_output_tokens`, e.g.
        // echoed raw `token_ids`). That reliable channel appends only
        // TokenEmission frames and ignores zero counts, so positive output proves
        // at least one such frame exists. A classified-token frame
        // (`on_classified_token`/`on_token`) hardcodes one token per chunk, so
        // the chunk count undercounts and must not stand in for the absent
        // tokenizer channel. An empty log is unmeasured, not zero: the pinned
        // oracle leaves `TokenCounts.output` absent for error records and for
        // no-text results. Absent stays absent.
        let counted_output_tokens =
            (self.chunk_count_reliable && trace.output_tokens > 0).then_some(trace.output_tokens);
        RecordIngest {
            last_content_ns: self.response.last_content_ns,
            request_index: self.metadata.request_index.or(Some(ordinal as usize)),
            // Assigned by the coordinator's issuer after the worker join, not here: a
            // worker-local observer only knows its own dense arrival slot.
            global_dispatch_index: None,
            correlation_id: self
                .metadata
                .correlation_id
                .unwrap_or_else(|| uuid.to_string()),
            session_num: self.metadata.session_num.unwrap_or(ordinal),
            turn_index: self.metadata.turn_index,
            worker_id: self.metadata.worker_id.as_deref().map(str::to_owned),
            worker_assignment_index: self.metadata.worker_assignment_index,
            conversation_id: self.metadata.conversation_id,
            dimensions: self.metadata.dimensions,
            transport: self
                .transport_route
                .map_or_else(TransportRouteMetadata::default, |route| {
                    TransportRouteMetadata {
                        actual_route: Some(route.actual_route),
                        fallback_reason: route.fallback_reason,
                    }
                }),
            phase: self.metadata.phase,
            phase_index: phase_identity.phase_index,
            phase_name: phase_identity.phase_name,
            phase_kind: phase_identity.phase_kind,
            profiling_index: phase_identity.profiling_index,
            start_ns,
            end_ns,
            admit_ns: self
                .metadata
                .has_credit_timestamp
                .then_some(self.credit_issued_ns),
            credit_drop_ns: self.dispatch_start_ns,
            first_token_ns: trace.first_token_ns,
            second_token_ns: trace.second_token_ns,
            first_output_token_ns: trace.first_output_token_ns,
            last_token_ns: trace.last_token_ns,
            token_frame_count: trace.token_frame_count,
            gaps_ns: trace.gaps_ns,
            // Terminal authority determines the metric class. A canceled
            // operation may retain diagnostics without becoming an error or
            // falling through to a successful outcome.
            errored: matches!(
                terminal,
                ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed
            ),
            canceled: terminal == ReplayTerminalStatus::Canceled,
            // A cancellation that never began response accounting aborted the
            // dispatch before absorption. The run's cancellation accounting
            // keeps `canceled`; the published rows project the failure instead.
            unabsorbed_abort: terminal == ReplayTerminalStatus::Canceled
                && !self.is_response_settled,
            // The transport-observed cancellation instant, independent of the
            // terminal classification above: the oracle's
            // `RequestRecord.was_cancelled` keys on `cancellation_perf_ns`, so
            // a cancellation racing a completed response remains a recorded
            // fact. Absent stays absent.
            cancellation_observed_ns: self.response.cancellation_ns,
            error_details: self.error_details.map(|error| *error),
            tokens: TokenCounts {
                // Server-count authority selects ISL/OSL/reasoning from the
                // server's `usage`, ignoring any client-tokenized counts already
                // collected before request-local promotion. Fields remain absent
                // when server usage is absent (mirrors the
                // Python `InferenceResultParser._compute_server_token_counts` path).
                // Server `completion_tokens` includes reasoning, so visible output
                // tokens are `completion - reasoning` clamped at 0 (Python
                // `_server_output_minus_reasoning`). Otherwise use the
                // client-tokenized counts. Keeping the per-mode decision here (not
                // in the accumulator) makes the record metrics a pure passthrough of
                // `token_counts`, byte-exact with the Python record metrics.
                // Retained authoritative usage is independent of generic count
                // admission. An ineligible endpoint contributes no ISL even when
                // another endpoint makes the run-level union input-eligible.
                input: if !self.input_token_eligible {
                    None
                } else if self.use_server_token_count {
                    prompt_tokens
                } else {
                    self.input_tokens
                },
                client_input: (!self.use_server_token_count && self.input_token_eligible)
                    .then_some(self.input_tokens)
                    .flatten(),
                output: if !self.produces_tokens {
                    None
                } else if self.use_server_token_count {
                    let reasoning = self
                        .observed_usage
                        .get(usage_slot::REASONING_TOKENS)
                        .map(|value| value as u64);
                    completion_tokens
                        .map(|completion| completion.saturating_sub(reasoning.unwrap_or(0)))
                } else if self.prefer_server_output_token_count {
                    // Recorded-agent preference is best-effort: server usage wins
                    // when available, but client accounting remains enabled, so
                    // missing usage may use an honest client count. Unlike the
                    // strict server-count mode above, this is not tokenizer-free.
                    let reasoning = self
                        .observed_usage
                        .get(usage_slot::REASONING_TOKENS)
                        .map(|value| value as u64);
                    completion_tokens
                        .map(|completion| completion.saturating_sub(reasoning.unwrap_or(0)))
                        .or_else(|| self.visible_output_tokens.or(counted_output_tokens))
                } else {
                    self.visible_output_tokens.or(counted_output_tokens)
                },
                reasoning: if !self.produces_tokens {
                    None
                } else if self.use_server_token_count {
                    self.observed_usage
                        .get(usage_slot::REASONING_TOKENS)
                        .map(|value| value as u64)
                } else {
                    let rt = trace.reasoning_tokens;
                    self.visible_reasoning_tokens
                        .or_else(|| (self.chunk_count_reliable && rt > 0).then_some(rt))
                },
                requested_output: (self.produces_tokens
                    && self.metadata.requested_output_tokens_authored)
                    .then_some(self.requested_output_tokens),
                first_content_chunk_tokens: self
                    .observed_usage
                    .get(usage_slot::FIRST_CONTENT_CHUNK_TOKENS)
                    .map(|value| value as u64),
                output_token_ids_count: self
                    .observed_usage
                    .get(usage_slot::OUTPUT_TOKEN_IDS_COUNT)
                    .map(|value| value as u64),
                server_error_input: if self.use_server_token_count && self.input_token_eligible {
                    self.observed_usage
                        .get(usage_slot::SERVER_ERROR_INPUT)
                        .map(|value| value as u64)
                } else {
                    None
                },
                uses_server_counts: self.use_server_token_count,
                first_content_chunk_explicit_empty: self.first_content_explicit_empty,
            },
            usage: UsageMetrics {
                prompt_tokens,
                completion_tokens,
                total_tokens: self
                    .observed_usage
                    .get(usage_slot::TOTAL_TOKENS)
                    .map(|value| value as u64),
                reasoning_tokens: self
                    .observed_usage
                    .get(usage_slot::REASONING_TOKENS)
                    .map(|value| value as u64),
                prompt_cache_read_tokens: self
                    .observed_usage
                    .get(usage_slot::PROMPT_CACHE_READ_TOKENS)
                    .map(|value| value as u64),
                prompt_cache_write_tokens: self
                    .observed_usage
                    .get(usage_slot::PROMPT_CACHE_WRITE_TOKENS)
                    .map(|value| value as u64),
                prompt_cache_miss_tokens: self
                    .observed_usage
                    .get(usage_slot::PROMPT_CACHE_MISS_TOKENS)
                    .map(|value| value as u64),
                prompt_audio_tokens: self
                    .observed_usage
                    .get(usage_slot::PROMPT_AUDIO_TOKENS)
                    .map(|value| value as u64),
                completion_audio_tokens: self
                    .observed_usage
                    .get(usage_slot::COMPLETION_AUDIO_TOKENS)
                    .map(|value| value as u64),
                accepted_prediction_tokens: self
                    .observed_usage
                    .get(usage_slot::ACCEPTED_PREDICTION_TOKENS)
                    .map(|value| value as u64),
                rejected_prediction_tokens: self
                    .observed_usage
                    .get(usage_slot::REJECTED_PREDICTION_TOKENS)
                    .map(|value| value as u64),
                tool_use_prompt_tokens: self
                    .observed_usage
                    .get(usage_slot::TOOL_USE_PROMPT_TOKENS)
                    .map(|value| value as u64),
                prompt_audio_seconds: self.observed_usage.prompt_audio_seconds,
            },
            http: self.response.http.map(|http| *http).unwrap_or_default(),
            audio_duration_s: self.metadata.audio_duration_s,
            num_images: endpoint_metrics.num_images.map(|value| value as u64),
            video_inference_seconds: endpoint_metrics.video_inference_seconds,
            video_peak_memory_mb: endpoint_metrics.video_peak_memory_mb,
            tool_call_count: endpoint_metrics.tool_call_count.map(|v| v as u64),
            tool_payload_tokens: endpoint_metrics.tool_payload_tokens.map(|v| v as u64),
            metric_overrides,
            spec_decode_acceptance: self.spec_decode_acceptance.value().map(|value| *value),
            spec_decode_zero_step: self.spec_decode_zero_step,
            load_report: self.load_report.value().map(|value| *value),
            is_prewarm: self.metadata.is_prewarm,
            // The transport-neutral `RequestObserver::on_terminal` hook carries only a
            // `ReplayTerminalStatus`, never response body/error text, so this observer
            // cannot classify context-overflow itself. The coordinator patches the real
            // value in from its separately captured `RequestRecord::error` text (see
            // `RunCapture::record_http_exchange`/`patch_joined_ingest`/`fold_record`).
            context_overflow: false,
            source_kind: self.metadata.source_kind,
            replay_source: self.metadata.replay_source,
            // Stamped by the coordinator capture alongside `context_overflow`.
            context_overflow_skip: false,
            agent_depth: self.metadata.agent_depth,
            parent_correlation_id: self.metadata.parent_correlation_id,
            root_correlation_id: self.metadata.root_correlation_id,
            cache_bust_marker: self.metadata.cache_bust_marker,
            cache_bust_target: self.metadata.cache_bust_target,
            agent: self.metadata.agent,
            outside_slice: self.metadata.outside_slice,
            slice_lane: self.metadata.slice_lane,
            asked_for_one_token: self.metadata.asked_for_one_token,
            // Coordinator-synthesized pre-transport fallback records are
            // flagged by the capture layer that builds them, not here.
            synthesized_pre_transport: false,
            trace_data: self.response.trace_data,
            produces_tokens: Some(self.produces_tokens),
        }
    }
}

impl RequestObserver for NativeMetricsObserver {
    /// Registers workload dimensions before or after the arrival callback.
    fn register_metadata(&self, uuid: Uuid, mut metadata: RequestMetricMetadata) {
        if !self.retain_record_dimensions {
            metadata.worker_id = None;
            metadata.worker_assignment_index = None;
            metadata.conversation_id = None;
            metadata.correlation_id = Some(String::new());
            metadata.parent_correlation_id = None;
            metadata.root_correlation_id = None;
            // The marker is payload content: blank it with the other
            // per-record identities on retention-limited (raw-off) projections.
            metadata.cache_bust_marker = None;
            metadata.cache_bust_target = None;
        }
        let mut state = self.state.borrow_mut();
        if let Some(request) = state.request_mut(uuid) {
            debug_assert!(
                metadata.use_server_token_count.is_none(),
                "count authority must be registered before arrival"
            );
            metadata.request_index = metadata.request_index.or(request.metadata.request_index);
            if let Some(input_tokens) = metadata.client_input_tokens {
                request.input_tokens = input_tokens;
            }
            request.metadata = metadata;
        } else {
            state.metadata.insert(uuid, metadata);
        }
    }

    /// Adds transport start/end timestamps and authoritative endpoint usage.
    fn record_response(&self, uuid: Uuid, mut response: NativeResponseMetadata) {
        response.start_ns = response
            .start_ns
            .map(|timestamp| self.relative_absolute_ns(timestamp));
        response.end_ns = response
            .end_ns
            .map(|timestamp| self.relative_absolute_ns(timestamp));
        response.last_content_ns = response
            .last_content_ns
            .map(|timestamp| self.relative_absolute_ns(timestamp));
        response.cancellation_ns = response
            .cancellation_ns
            .map(|timestamp| self.relative_absolute_ns(timestamp));
        // The retained rich trace carries raw-clock absolute timestamps; rebase
        // it into the same run-origin-relative domain as the scalars above.
        if let Some(trace_data) = response.trace_data.as_mut() {
            trace_data.rebase_origin(self.origin_ns);
        }
        let mut state = self.state.borrow_mut();
        let release_lookup = if let Some(request) = state.request_mut(uuid) {
            response.prompt_tokens = response.prompt_tokens.or(request.response.prompt_tokens);
            response.completion_tokens = response
                .completion_tokens
                .or(request.response.completion_tokens);
            // An observed cancellation instant survives a later terminal-facts
            // report that carries none (same merge law as the token counts);
            // the observation is never invented here.
            response.cancellation_ns = response
                .cancellation_ns
                .or(request.response.cancellation_ns);
            request.response = PendingResponseMetadata {
                start_ns: response.start_ns,
                end_ns: response.end_ns,
                last_content_ns: response.last_content_ns,
                prompt_tokens: response.prompt_tokens,
                completion_tokens: response.completion_tokens,
                http: (response.http != RequestTrace::default()).then(|| Box::new(response.http)),
                trace_data: response.trace_data,
                cancellation_ns: response.cancellation_ns,
            };
            !self.retain_record_dimensions && request.terminal.is_some()
        } else {
            false
        };
        if release_lookup {
            state.request_slots.remove(&uuid);
        }
    }

    /// Whether per-record exporter and analyzer identities are retained.
    fn retains_record_dimensions(&self) -> bool {
        self.retain_record_dimensions
    }

    fn on_arrival(
        &self,
        uuid: Uuid,
        arrival_ns: i64,
        input_length: usize,
        requested_output_length: usize,
    ) {
        let mut state = self.state.borrow_mut();
        let mut metadata = state.metadata.remove(&uuid).unwrap_or_default();
        if state.request_slots.contains_key(&uuid) {
            return;
        }
        // An externally-assigned `request_index` (exact retain paths) pins the row.
        // Otherwise prefer a slot vacated by a drained record, falling back to a
        // fresh append. Exact retain never drains mid-run, so `free_slots` is empty
        // and this reduces to the original `requests.len()` append.
        let slot = match metadata.request_index {
            Some(slot) => slot,
            None => {
                let slot = state.free_slots.pop().unwrap_or(state.requests.len());
                metadata.request_index = Some(slot);
                slot
            }
        };
        if state.requests.len() <= slot {
            state.requests.resize_with(slot + 1, || None);
        }
        assert!(
            state.requests[slot].is_none(),
            "native metric request slot {slot} was already populated"
        );
        state.request_slots.insert(uuid, slot);
        state.arrival_count += 1;
        state.requests[slot] = Some(PendingEntry {
            uuid,
            request: PendingRequest {
                credit_issued_ns: arrival_ns,
                dispatch_start_ns: None,
                terminal_ns: None,
                response: PendingResponseMetadata::default(),
                error_details: None,
                input_tokens: metadata
                    .client_input_tokens
                    .unwrap_or(Some(input_length as u64)),
                requested_output_tokens: requested_output_length as u64,
                trace: Trace::with_frame_capacity(requested_output_length),
                visible_output_tokens: None,
                visible_reasoning_tokens: None,
                chunk_count_reliable: true,
                first_content_explicit_empty: false,
                endpoint_metrics: None,
                spec_decode_acceptance: Sample::Absent(Why::TransportLacks),
                spec_decode_zero_step: false,
                load_report: Sample::Absent(Why::TransportLacks),
                round_trip_metrics: None,
                transport_route: None,
                observed_usage: CompactObservedUsage::default(),
                terminal: None,
                is_response_settled: false,
                use_server_token_count: metadata
                    .use_server_token_count
                    .unwrap_or(self.use_server_token_count),
                metadata,
                prefer_server_output_token_count: self.prefer_server_output_token_count,
                input_token_eligible: self.input_token_eligible,
                produces_tokens: self.produces_tokens,
            },
        });
    }

    fn on_admit(&self, uuid: Uuid, admit_ns: i64, _reused_input_tokens: usize) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            reconcile::first_write_wins(&mut request.dispatch_start_ns, admit_ns);
        }
    }

    fn on_token(&self, uuid: Uuid, at_ns: i64) {
        self.on_classified_token(uuid, at_ns, ObservedTokenKind::Output);
    }

    fn on_classified_token(&self, uuid: Uuid, at_ns: i64, kind: ObservedTokenKind) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            let (output, reasoning) = match kind {
                ObservedTokenKind::Output => (1, 0),
                ObservedTokenKind::Reasoning => (0, 1),
                // A transition frame carries one chunk of each channel; the
                // output side makes it visible to first-output-token timing.
                ObservedTokenKind::Mixed => (1, 1),
            };
            request.trace.push_frame(
                Ts::from_ns(at_ns),
                FrameKind::TokenEmission,
                output,
                reasoning,
            );
            request.chunk_count_reliable = false;
        }
    }

    fn on_empty_content_frame(&self, uuid: Uuid, at_ns: i64) {
        // A content frame that delivered no new tokens: the deduplicated
        // Responses `output_text.done` placeholder, and — under the chat
        // `allow_empty_content` opt-in — an explicit empty chat content or
        // reasoning chunk. Keep its arrival in the token trace (ICL gaps and
        // TTST walk it, matching the oracle's `content_responses`) with a zero
        // token delta so output-token sums and TTFO (first frame with output >
        // 0) are unaffected. Only the opted-in chat frame may be the request's
        // first frame; the emitter releases the first-token latch for that case
        // before calling here.
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            // A zero-token content frame that arrives before any other content
            // frame is the opted-in explicit empty first chunk (the Responses
            // done placeholder always follows streamed deltas, so it can never
            // be first). Latch the oracle's ITL-divisor signal here, where the
            // trace is still empty.
            if request.trace.frames.is_empty() {
                request.first_content_explicit_empty = true;
            }
            request
                .trace
                .push_frame(Ts::from_ns(at_ns), FrameKind::TokenEmission, 0, 0);
            request.chunk_count_reliable = false;
        }
    }

    fn on_output_tokens(&self, uuid: Uuid, at_ns: i64, tokens: u64) {
        if tokens == 0 {
            return;
        }
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request
                .trace
                .push_frame(Ts::from_ns(at_ns), FrameKind::TokenEmission, tokens, 0);
        }
    }

    fn on_server_token_count(&self, uuid: Uuid) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.use_server_token_count = true;
        }
    }

    fn on_usage(&self, uuid: Uuid, usage: ObservedUsage) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            // present-wins: a transport may emit usage in a dedicated frame and
            // again in an all-absent terminal (the WebSocket Responses API does),
            // and the second must not clear what the first established.
            reconcile::present_wins(
                &mut request.response.prompt_tokens,
                usage.prompt_tokens.map(|tokens| tokens as u64),
            );
            reconcile::present_wins(
                &mut request.response.completion_tokens,
                usage.completion_tokens.map(|tokens| tokens as u64),
            );
            // merge: each present field sets its bit; absent fields stay absent.
            request.observed_usage.set(usage);
        }
    }

    fn on_spec_decode_acceptance(&self, uuid: Uuid, acceptance: &ObservedSpecDecodeAcceptance) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            // An HTTP endpoint that carries this data upgrades the field from
            // its Absent(TransportLacks) default. Repeated reports are
            // last-write-wins: a revised acceptance replaces the old one.
            request.spec_decode_acceptance = Sample::Value(Box::new(acceptance.clone()));
        }
    }

    fn on_spec_decode_zero_step(&self, uuid: Uuid) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.spec_decode_zero_step = true;
        }
    }

    fn on_load_report(&self, uuid: Uuid, report: &ObservedLoadReport) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            // Same capability-gated pattern: only HTTP transports carrying the
            // ORCA header drive this callback.
            request.load_report = Sample::Value(Box::new(report.clone()));
        }
    }

    fn on_token_eligibility(&self, uuid: Uuid, input_token_eligible: bool, produces_tokens: bool) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.input_token_eligible = input_token_eligible;
            request.produces_tokens = produces_tokens;
        }
    }

    fn on_endpoint_metrics(&self, uuid: Uuid, metrics: ObservedEndpointMetrics) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            let endpoint = request
                .endpoint_metrics
                .get_or_insert_with(|| Box::new(ObservedEndpointMetrics::default()));
            // field-wise present-wins: a later report adds facts, never clears them.
            endpoint.num_images = metrics.num_images.or(endpoint.num_images);
            endpoint.video_inference_seconds = metrics
                .video_inference_seconds
                .or(endpoint.video_inference_seconds);
            endpoint.video_peak_memory_mb = metrics
                .video_peak_memory_mb
                .or(endpoint.video_peak_memory_mb);
            endpoint.tool_call_count = metrics.tool_call_count.or(endpoint.tool_call_count);
            endpoint.tool_payload_tokens =
                metrics.tool_payload_tokens.or(endpoint.tool_payload_tokens);
        }
    }

    fn on_round_trip_metrics(&self, uuid: Uuid, metrics: ObservedRoundTripMetrics) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.round_trip_metrics = Some(metrics);
        }
    }

    fn on_transport_route(&self, uuid: Uuid, route: ObservedTransportRoute) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.transport_route = Some(route);
        }
    }

    fn on_visible_output_tokens(
        &self,
        uuid: Uuid,
        output_tokens: Option<usize>,
        reasoning_tokens: Option<usize>,
    ) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            // The tokenizer is authoritative for both presence and absence
            // here, so `None` overwrites: it means "no text on that channel",
            // a real answer rather than a missing one.
            request.visible_output_tokens = output_tokens.map(|value| value as u64);
            request.visible_reasoning_tokens = reasoning_tokens.map(|value| value as u64);
        }
    }

    fn on_input_tokens(&self, uuid: Uuid, input_tokens: Option<usize>) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            // The sent-body count is authoritative for presence and absence:
            // `None` means the sent request had nothing tokenizable.
            request.input_tokens = input_tokens.map(|value| value as u64);
        }
    }

    fn on_response_settled(&self, uuid: Uuid) {
        if let Some(request) = self.state.borrow_mut().request_mut(uuid) {
            request.is_response_settled = true;
        }
    }

    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.state
            .borrow()
            .request(uuid)
            .is_some_and(|request| request.is_response_settled || request.terminal.is_some())
    }

    fn on_terminal(&self, uuid: Uuid, status: ReplayTerminalStatus) {
        self.on_terminal_at(uuid, status, self.relative_now_ns());
    }

    fn on_terminal_at(&self, uuid: Uuid, status: ReplayTerminalStatus, at_ns: i64) {
        let mut state = self.state.borrow_mut();
        let release_lookup = if let Some(request) = state.request_mut(uuid) {
            reconcile::first_write_wins(&mut request.terminal, status);
            reconcile::first_write_wins(&mut request.terminal_ns, at_ns);
            !self.retain_record_dimensions && request.response.end_ns.is_some()
        } else {
            false
        };
        if release_lookup {
            state.request_slots.remove(&uuid);
        }
    }
}

impl aiperf_core::model::metrics::observer_metadata::ReportObserver for NativeMetricsObserver {
    fn request_scalars(
        &self,
        uuid: uuid::Uuid,
    ) -> Option<aiperf_core::model::exchange::dispatch::ObservedRequestScalars> {
        NativeMetricsObserver::request_scalars(self, uuid)
    }
    fn record_error(
        &self,
        uuid: uuid::Uuid,
        error: aiperf_core::model::exchange::measure::ErrorDetails,
    ) {
        NativeMetricsObserver::record_error(self, uuid, error)
    }
    fn snapshot_record(
        &self,
        uuid: uuid::Uuid,
        ordinal: u64,
    ) -> Option<aiperf_core::model::metrics::RecordIngest> {
        NativeMetricsObserver::snapshot_record(self, uuid, ordinal)
    }
    fn drain_terminal_record(
        &self,
        uuid: uuid::Uuid,
        ordinal: u64,
    ) -> Option<aiperf_core::model::metrics::RecordIngest> {
        NativeMetricsObserver::drain_terminal_record(self, uuid, ordinal)
    }
}

impl NativeReportObserver for NativeMetricsObserver {
    fn take_finalizer_at(&self, finish_ns: i64) -> NativeReportFinalizer {
        let finalizer = NativeMetricsObserver::take_finalizer_at(self, finish_ns);
        Box::new(move || finalizer.finish())
    }
}

struct NativeMetricsObserverFactory;

impl NativeReportObserverFactory for NativeMetricsObserverFactory {
    fn create(
        &self,
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        config: MetricsConfig,
        retain_record_dimensions: bool,
    ) -> Rc<dyn NativeReportObserver> {
        Rc::new(if retain_record_dimensions {
            NativeMetricsObserver::new(clock, origin_ns, config)
        } else {
            NativeMetricsObserver::new_aggregate_only(clock, origin_ns, config)
        })
    }
}

static NATIVE_METRICS_OBSERVER_FACTORY: NativeMetricsObserverFactory = NativeMetricsObserverFactory;

/// The native accumulation implementation, for explicit host composition.
///
/// Returning the implementation through this ordinary function keeps the
/// results crate linked without registration calls or linker-specific anchors.
pub fn native_report_observer_factory() -> &'static dyn NativeReportObserverFactory {
    &NATIVE_METRICS_OBSERVER_FACTORY
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::dispatch::observer::ObserverTee;
    use aiperf_core::model::exchange::dispatch::TransportFallbackReason;
    use aiperf_core::model::exchange::dispatch::TransportRoute;
    // Named only by the tests' metadata literals, so the production path does
    // not import it.
    use aiperf_core::model::metrics::ingest::ModelEndpoint;
    use std::cell::Cell;
    use std::future::Future;
    use std::pin::Pin;

    #[test]
    fn results_factory_constructs_and_finalizes_core_native_observer() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let observer =
            native_report_observer_factory().create(clock, 0, MetricsConfig::default(), true);
        let uuid = Uuid::from_u128(42);
        // Timestamps stay inside the oracle's perf-ns domain: a negative one
        // makes the record an invalid inference result, not a request.
        observer.on_arrival(uuid, 1, 3, 2);
        observer.on_admit(uuid, 2, 0);
        // A content-free terminal is Outcome::Empty, not a successful request.
        observer.on_token(uuid, 10);
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 25);

        let summary = observer.take_finalizer_at(30)();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
    }

    #[test]
    fn operation_settlement_tee_preserves_facts_without_native_reconciliation() {
        type Fact = (u8, Uuid, ReplayTerminalStatus, i64, i64);
        struct Recorder(u8, Rc<RefCell<Vec<Fact>>>);
        impl RequestObserver for Recorder {
            fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
            fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
            fn on_token(&self, _: Uuid, _: i64) {}
            fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {
                panic!("operation facts must not emit native terminals");
            }
            fn on_operation_settled(
                &self,
                uuid: Uuid,
                terminal: ReplayTerminalStatus,
                start_ns: i64,
                end_ns: i64,
            ) {
                self.1
                    .borrow_mut()
                    .push((self.0, uuid, terminal, start_ns, end_ns));
            }
        }
        let facts = Rc::new(RefCell::new(Vec::new()));
        let metrics = Rc::new(NativeMetricsObserver::new(
            Rc::new(aiperf_core::clock::SimClock::new()),
            1_000,
            MetricsConfig::default(),
        ));
        let tee = ObserverTee::new(vec![
            Rc::new(Recorder(0, facts.clone())),
            metrics.clone(),
            Rc::new(Recorder(1, facts.clone())),
        ]);
        let mut expected = Vec::new();
        for (index, terminal) in [
            ReplayTerminalStatus::Completed,
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Canceled,
            ReplayTerminalStatus::Rejected,
        ]
        .into_iter()
        .enumerate()
        {
            let uuid = Uuid::from_u128(index as u128 + 100);
            tee.on_arrival(uuid, -15, 3, 4);
            tee.on_admit(uuid, -11, 0);
            tee.on_operation_settled(uuid, terminal, -11, 37);
            expected.extend([(0, uuid, terminal, -11, 37), (1, uuid, terminal, -11, 37)]);
            assert!(!metrics.is_response_settled(uuid));
            assert!(metrics.drain_terminal_record(uuid, index as u64).is_none());
            metrics.on_terminal_at(uuid, terminal, 37);
            assert_eq!(
                metrics
                    .drain_terminal_record(uuid, index as u64)
                    .unwrap()
                    .end_ns,
                37
            );
        }
        assert_eq!(*facts.borrow(), expected);
    }

    #[test]
    fn scalar_projection_preserves_run_time_full_usage_and_presence_before_reclaim() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let observer =
            NativeMetricsObserver::new_aggregate_only(clock, 1_000, MetricsConfig::default());
        let uuid = Uuid::from_u128(9821);
        observer.on_arrival(uuid, 17, 1, 2);
        observer.on_admit(uuid, 23, 0);
        observer.on_token(uuid, 31);
        observer.on_token(uuid, 47);
        let usage = ObservedUsage {
            prompt_tokens: Some(0),
            completion_tokens: Some(usize::MAX),
            total_tokens: Some(usize::MAX),
            reasoning_tokens: Some(9),
            first_content_chunk_tokens: Some(usize::MAX - 1),
            first_content_chunk_usage_seen: false,
            prompt_cache_read_tokens: Some(2),
            prompt_cache_write_tokens: Some(3),
            prompt_cache_miss_tokens: Some(4),
            prompt_audio_tokens: Some(5),
            completion_audio_tokens: Some(6),
            accepted_prediction_tokens: Some(7),
            rejected_prediction_tokens: Some(8),
            tool_use_prompt_tokens: Some(10),
            prompt_audio_seconds: Some(1.25),
            output_token_ids_count: Some(11),
            server_error_input: Some(12),
        };
        observer.on_usage(uuid, usage);
        observer.on_usage(uuid, ObservedUsage::default());
        let scalars = observer.request_scalars(uuid).unwrap();
        assert_eq!(scalars.credit_issued_ns, 17);
        assert_eq!(scalars.dispatch_start_ns, Some(23));
        assert_eq!(scalars.first_token_ns, Some(31));
        assert_eq!(scalars.last_token_ns, Some(47));
        assert_eq!(scalars.token_frame_count, 2usize);
        assert_eq!(scalars.usage, usage);
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(1_023),
                end_ns: Some(1_050),
                ..Default::default()
            },
        );
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Completed, 50);
        assert!(observer.request_scalars(uuid).is_none());
        assert_eq!(scalars.usage.completion_tokens, Some(usize::MAX));
    }

    #[test]
    fn scalar_projection_does_not_synthesize_absent_usage_or_token_frames() {
        let observer = NativeMetricsObserver::new(
            Rc::new(aiperf_core::clock::SimClock::new()),
            0,
            MetricsConfig::default(),
        );
        let uuid = Uuid::from_u128(9822);
        observer.on_arrival(uuid, 19, 1, 1);
        let scalars = observer.request_scalars(uuid).unwrap();
        assert_eq!(scalars.dispatch_start_ns, None);
        assert_eq!(scalars.first_token_ns, None);
        assert_eq!(scalars.last_token_ns, None);
        assert_eq!(scalars.token_frame_count, 0);
        assert_eq!(scalars.usage, ObservedUsage::default());
    }

    /// Minimal deterministic clock: the observer only reads `now_ns`.
    #[derive(Default)]
    struct SimClock {
        now_ns: Cell<i64>,
    }

    impl SimClock {
        fn new() -> Self {
            Self::default()
        }

        fn advance_to(&self, now_ns: i64) {
            self.now_ns.set(now_ns);
        }
    }

    impl Clock for SimClock {
        fn now_ns(&self) -> i64 {
            self.now_ns.get()
        }

        fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            Box::pin(std::future::ready(()))
        }

        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    #[derive(Default)]
    struct SpecDecodeRecorder {
        values: RefCell<Vec<(Uuid, ObservedSpecDecodeAcceptance)>>,
        addresses: RefCell<Vec<*const ObservedSpecDecodeAcceptance>>,
    }

    impl RequestObserver for SpecDecodeRecorder {
        fn on_arrival(&self, _uuid: Uuid, _at_ns: i64, _input: usize, _output: usize) {}

        fn on_admit(&self, _uuid: Uuid, _at_ns: i64, _reused_input_tokens: usize) {}

        fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

        fn on_spec_decode_acceptance(&self, uuid: Uuid, acceptance: &ObservedSpecDecodeAcceptance) {
            self.addresses
                .borrow_mut()
                .push(std::ptr::from_ref(acceptance));
            self.values.borrow_mut().push((uuid, acceptance.clone()));
        }

        fn on_terminal(&self, _uuid: Uuid, _status: ReplayTerminalStatus) {}
    }

    fn sample_spec_decode_acceptance() -> ObservedSpecDecodeAcceptance {
        ObservedSpecDecodeAcceptance {
            engine: "vllm".to_string(),
            mean_acceptance_length: 3.25,
            draft_acceptance_rate: 0.5625,
            acceptance_histogram: std::collections::BTreeMap::from([
                (0, 1),
                (1, 1),
                (2, 2),
                (3, 3),
                (4, 1),
            ]),
            num_accepted_draft_tokens: 18,
            num_draft_tokens: 32,
            num_spec_steps: 8,
            num_spec_tokens: Some(4),
            completion_tokens: Some(26),
            per_step_accepted: Some(vec![2, 3, 1, 4, 2, 0, 3, 3]),
            per_step_drafted: Some(vec![4; 8]),
        }
    }

    #[derive(Default)]
    struct LoadReportRecorder {
        values: RefCell<Vec<(Uuid, ObservedLoadReport)>>,
        addresses: RefCell<Vec<*const ObservedLoadReport>>,
    }

    impl RequestObserver for LoadReportRecorder {
        fn on_arrival(&self, _uuid: Uuid, _at_ns: i64, _input: usize, _output: usize) {}

        fn on_admit(&self, _uuid: Uuid, _at_ns: i64, _reused_input_tokens: usize) {}

        fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

        fn on_load_report(&self, uuid: Uuid, report: &ObservedLoadReport) {
            self.addresses.borrow_mut().push(std::ptr::from_ref(report));
            self.values.borrow_mut().push((uuid, report.clone()));
        }

        fn on_terminal(&self, _uuid: Uuid, _status: ReplayTerminalStatus) {}
    }

    fn sample_load_report() -> ObservedLoadReport {
        ObservedLoadReport {
            raw: "TEXT cpu_utilization=0.25, named_metrics.kv_cache=0.5".to_string(),
            cpu_utilization: Some(0.25),
            mem_utilization: None,
            application_utilization: None,
            rps_fractional: None,
            eps: None,
            named_metrics: std::collections::BTreeMap::from([("kv_cache".to_string(), 0.5)]),
            utilization: std::collections::BTreeMap::new(),
        }
    }

    #[test]
    fn observer_tee_forwards_load_report_once_per_delegate() {
        let first = Rc::new(LoadReportRecorder::default());
        let second = Rc::new(LoadReportRecorder::default());
        let tee = ObserverTee::new(vec![first.clone(), second.clone()]);
        let uuid = Uuid::from_u128(105);
        let report = sample_load_report();

        tee.on_load_report(uuid, &report);

        assert_eq!(first.values.borrow().as_slice(), &[(uuid, report.clone())]);
        assert_eq!(second.values.borrow().as_slice(), &[(uuid, report.clone())]);
        let first_address = first.addresses.borrow()[0];
        let second_address = second.addresses.borrow()[0];
        assert_eq!(first_address, second_address);
        assert_eq!(first_address, std::ptr::from_ref(&report));
    }

    #[test]
    fn observer_tee_forwards_spec_decode_acceptance_once_per_delegate() {
        let first = Rc::new(SpecDecodeRecorder::default());
        let second = Rc::new(SpecDecodeRecorder::default());
        let tee = ObserverTee::new(vec![first.clone(), second.clone()]);
        let uuid = Uuid::from_u128(104);
        let acceptance = sample_spec_decode_acceptance();

        tee.on_spec_decode_acceptance(uuid, &acceptance);

        assert_eq!(
            first.values.borrow().as_slice(),
            &[(uuid, acceptance.clone())]
        );
        assert_eq!(
            second.values.borrow().as_slice(),
            &[(uuid, acceptance.clone())]
        );
        let first_address = first.addresses.borrow()[0];
        let second_address = second.addresses.borrow()[0];
        assert_eq!(first_address, second_address);
        assert_eq!(first_address, std::ptr::from_ref(&acceptance));
    }

    #[test]
    fn output_token_frame_records_one_frame_carrying_every_token() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(99);
        observer.on_arrival(uuid, 0, 4, 3);
        observer.on_output_tokens(uuid, 1_000_000, 3);

        let state = observer.state.borrow();
        let request = state.request(uuid).unwrap();
        assert_eq!(request.trace.token_arrival_ns(), [1_000_000]);
        assert_eq!(request.trace.output_tokens(), 3);
        assert_eq!(request.trace.first_token_ns(), Some(1_000_000));
    }

    #[test]
    fn observer_tee_retains_zero_step_once_in_each_terminal_record() {
        let clock = Rc::new(SimClock::new());
        let first = Rc::new(NativeMetricsObserver::new(
            clock.clone(),
            0,
            MetricsConfig::default(),
        ));
        let second = Rc::new(NativeMetricsObserver::new(
            clock,
            0,
            MetricsConfig::default(),
        ));
        let tee = ObserverTee::new(vec![first.clone(), second.clone()]);
        let uuid = Uuid::from_u128(107);
        tee.on_arrival(uuid, 0, 4, 2);
        tee.on_spec_decode_zero_step(uuid);
        tee.on_spec_decode_zero_step(uuid);
        tee.on_terminal(uuid, ReplayTerminalStatus::Completed);
        for observer in [first, second] {
            let record = observer.snapshot_record(uuid, 0).expect("terminal record");
            assert!(record.spec_decode_zero_step);
            assert!(record.spec_decode_acceptance.is_none());
        }
    }

    #[test]
    fn spec_decode_acceptance_is_retained_in_record() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(103);
        let acceptance = sample_spec_decode_acceptance();

        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_spec_decode_acceptance(uuid, &acceptance);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        assert_eq!(
            observer
                .snapshot_record(uuid, 0)
                .expect("terminal record")
                .spec_decode_acceptance,
            Some(acceptance)
        );
    }

    #[test]
    fn cache_bust_fields_reach_the_terminal_ingest_record() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(211);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                cache_bust_marker: Some("[rid:012345abcdef]\n\n".into()),
                cache_bust_target: Some("first_turn_prefix".into()),
                ..RequestMetricMetadata::default()
            },
        );
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        let record = observer.snapshot_record(uuid, 0).expect("terminal record");
        assert_eq!(
            record.cache_bust_marker.as_deref(),
            Some("[rid:012345abcdef]\n\n")
        );
        assert_eq!(
            record.cache_bust_target.as_deref(),
            Some("first_turn_prefix")
        );
    }

    /// Retention-limited (aggregate-only) projections blank the marker fields
    /// with the other per-record identities: the marker is payload content.
    #[test]
    fn aggregate_only_projection_blanks_cache_bust_fields() {
        let clock = Rc::new(SimClock::new());
        let observer =
            NativeMetricsObserver::new_aggregate_only(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(212);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                cache_bust_marker: Some("[rid:012345abcdef]\n\n".into()),
                cache_bust_target: Some("first_turn_prefix".into()),
                ..RequestMetricMetadata::default()
            },
        );
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        let record = observer.snapshot_record(uuid, 0).expect("terminal record");
        assert_eq!(record.cache_bust_marker, None);
        assert_eq!(record.cache_bust_target, None);
    }

    /// The loop-slice and priming facts decide aggregate membership, so they
    /// reach the record even on an aggregate-only projection that blanks the
    /// per-record identities.
    #[test]
    fn slice_and_priming_facts_survive_dimension_blanking() {
        for aggregate_only in [false, true] {
            let clock = Rc::new(SimClock::new());
            let observer = if aggregate_only {
                NativeMetricsObserver::new_aggregate_only(clock, 0, MetricsConfig::default())
            } else {
                NativeMetricsObserver::new(clock, 0, MetricsConfig::default())
            };
            let load = Uuid::from_u128(213);
            let slice = Uuid::from_u128(214);
            observer.register_metadata(
                load,
                RequestMetricMetadata {
                    outside_slice: true,
                    asked_for_one_token: true,
                    ..RequestMetricMetadata::default()
                },
            );
            observer.register_metadata(
                slice,
                RequestMetricMetadata {
                    slice_lane: Some(4),
                    ..RequestMetricMetadata::default()
                },
            );
            for uuid in [load, slice] {
                observer.on_arrival(uuid, 0, 4, 2);
                observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
            }
            let load = observer.snapshot_record(load, 0).expect("terminal record");
            assert!(load.outside_slice);
            assert_eq!(load.slice_lane, None);
            assert!(load.asked_for_one_token);
            let slice = observer.snapshot_record(slice, 0).expect("terminal record");
            assert!(!slice.outside_slice);
            assert_eq!(slice.slice_lane, Some(4));
            assert!(!slice.asked_for_one_token);
        }
    }

    #[test]
    fn load_report_is_retained_in_record() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(106);
        let report = sample_load_report();

        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_load_report(uuid, &report);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        assert_eq!(
            observer
                .snapshot_record(uuid, 0)
                .expect("terminal record")
                .load_report,
            Some(report)
        );
    }

    #[test]
    fn non_token_endpoint_excludes_client_fallbacks_but_retains_usage_and_audio() {
        let clock = Rc::new(SimClock::new());
        // Union eligibility in a mixed run must not permit this individual
        // transcription request's synthetic text to become measured ISL.
        let observer = Rc::new(NativeMetricsObserver::new(
            clock.clone(),
            0,
            MetricsConfig::default(),
        ));
        let tee = ObserverTee::new(vec![observer.clone()]);
        let uuid = Uuid::from_u128(2626);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                audio_duration_s: Some(2.0),
                ..RequestMetricMetadata::default()
            },
        );
        tee.on_arrival(uuid, 0, 999, 123);
        tee.on_token_eligibility(uuid, false, false);
        tee.on_admit(uuid, 0, 0);
        tee.on_visible_output_tokens(uuid, Some(17), Some(3));
        tee.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(7),
                completion_tokens: Some(9),
                prompt_audio_tokens: Some(4),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(100_000_000);
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(0),
                end_ns: Some(100_000_000),
                last_content_ns: Some(100_000_000),
                ..NativeResponseMetadata::default()
            },
        );
        tee.on_terminal(uuid, ReplayTerminalStatus::Completed);
        let record = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(record.tokens.input, None);
        assert_eq!(record.tokens.client_input, None);
        assert_eq!(record.tokens.output, None);
        assert_eq!(record.tokens.reasoning, None);
        assert_eq!(record.tokens.requested_output, None);
        assert_eq!(record.usage.prompt_tokens, Some(7));
        assert_eq!(record.usage.completion_tokens, Some(9));
        assert_eq!(record.audio_duration_s, Some(2.0));
        let mut accumulator = MetricsAccumulator::new();
        accumulator.process_record(&record);
        let summary = accumulator.summarize();
        assert_eq!(
            summary.finite_value(MetricTagId::UsagePromptTokens),
            Some(7.0)
        );
        assert!(summary.result(MetricTagId::UsageCompletionTokens).is_none());
        assert!(summary.result(MetricTagId::InputSequenceLength).is_none());
        assert!(summary.result(MetricTagId::OutputSequenceLength).is_none());
        assert!(
            summary
                .result(MetricTagId::EffectiveDecodeThroughput)
                .is_none()
        );
        assert!(
            summary
                .result(MetricTagId::EffectivePrefillThroughput)
                .is_none()
        );
    }

    #[test]
    fn non_token_run_defaults_reject_synthetic_counts_in_both_count_modes() {
        for use_server_token_count in [false, true] {
            let clock = Rc::new(SimClock::new());
            let config = MetricsConfig {
                run_capabilities:
                    aiperf_core::model::metrics::capabilities::Capabilities::AUDIO_INPUT,
                use_server_token_count,
                ..MetricsConfig::default()
            };
            let observer = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
            let uuid = Uuid::from_u128(2438);
            observer.on_arrival(uuid, 0, 999, 123);
            observer.on_admit(uuid, 0, 0);
            observer.on_usage(
                uuid,
                ObservedUsage {
                    prompt_tokens: Some(7),
                    completion_tokens: Some(9),
                    ..ObservedUsage::default()
                },
            );
            clock.advance_to(100_000_000);
            observer.record_response(
                uuid,
                NativeResponseMetadata {
                    start_ns: Some(0),
                    end_ns: Some(100_000_000),
                    last_content_ns: Some(100_000_000),
                    ..NativeResponseMetadata::default()
                },
            );
            observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
            let record = observer.snapshot_record(uuid, 0).unwrap();
            assert_eq!(record.tokens.input, None);
            assert_eq!(record.tokens.client_input, None);
            assert_eq!(record.tokens.output, None);
            assert_eq!(record.tokens.requested_output, None);
            assert_eq!(record.usage.completion_tokens, Some(9));
            let mut accumulator = MetricsAccumulator::with_config(config);
            accumulator.process_record(&record);
            let summary = accumulator.summarize();
            assert!(summary.result(MetricTagId::InputSequenceLength).is_none());
            assert!(summary.result(MetricTagId::OutputSequenceLength).is_none());
            // Usage observations are independent of client token eligibility.
            assert_eq!(
                summary.finite_value(MetricTagId::UsagePromptTokens),
                Some(7.0)
            );
        }
    }

    #[test]
    fn optional_client_input_preserves_absence_and_measured_zero() {
        for client_input in [None, Some(0), Some(7)] {
            for use_server_token_count in [false, true] {
                let clock = Rc::new(SimClock::new());
                let observer = NativeMetricsObserver::new(
                    clock.clone(),
                    0,
                    MetricsConfig {
                        use_server_token_count,
                        ..MetricsConfig::default()
                    },
                );
                let uuid = Uuid::from_u128(2174);
                observer.register_metadata(
                    uuid,
                    RequestMetricMetadata {
                        client_input_tokens: Some(client_input),
                        ..RequestMetricMetadata::default()
                    },
                );
                // A concrete sizing hint must not replace an absent measurement.
                observer.on_arrival(uuid, 0, 999, 2);
                observer.on_admit(uuid, 0, 0);
                observer.on_usage(
                    uuid,
                    ObservedUsage {
                        prompt_tokens: Some(11),
                        completion_tokens: Some(2),
                        ..ObservedUsage::default()
                    },
                );
                observer.on_output_tokens(uuid, 1, 2);
                clock.advance_to(10);
                observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
                let collection = observer.finish_with_records();
                let record = &collection.records[0].1;
                let expected = if use_server_token_count {
                    Some(11)
                } else {
                    client_input
                };
                assert_eq!(record.tokens.input, expected);
                assert_eq!(
                    record.tokens.client_input,
                    if use_server_token_count {
                        None
                    } else {
                        client_input
                    }
                );
                assert_eq!(record.tokens.output, Some(2));
                assert_eq!(
                    collection
                        .summary
                        .finite_value(MetricTagId::TotalInputSequenceLength),
                    expected.map(|value| value as f64)
                );
            }
        }
    }

    #[test]
    fn late_client_input_metadata_can_remove_an_arrival_hint() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(2175);
        observer.on_arrival(uuid, 0, 999, 2);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                client_input_tokens: Some(None),
                ..RequestMetricMetadata::default()
            },
        );
        observer.on_output_tokens(uuid, 1, 2);
        clock.advance_to(10);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        let record = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(record.tokens.input, None);
        assert_eq!(record.tokens.client_input, None);
    }

    #[test]
    fn raw_token_input_accounting_survives_both_count_modes() {
        for use_server_token_count in [false, true] {
            let clock = Rc::new(SimClock::new());
            let observer = NativeMetricsObserver::new(
                clock.clone(),
                0,
                MetricsConfig {
                    use_server_token_count,
                    ..MetricsConfig::default()
                },
            );
            let uuid = Uuid::from_u128(2630);
            observer.on_arrival(uuid, 0, 4, 3);
            // Raw token IDs are countable without text tokenization.
            observer.on_token_eligibility(uuid, true, true);
            observer.on_admit(uuid, 0, 0);
            observer.on_usage(
                uuid,
                ObservedUsage {
                    prompt_tokens: Some(4),
                    completion_tokens: Some(3),
                    ..ObservedUsage::default()
                },
            );
            observer.on_output_tokens(uuid, 10_000_000, 3);
            clock.advance_to(100_000_000);
            observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
            let collection = observer.finish_with_records();
            let record = &collection.records[0].1;
            assert_eq!(record.tokens.input, Some(4));
            assert_eq!(
                record.tokens.client_input,
                (!use_server_token_count).then_some(4)
            );
            assert_eq!(
                collection
                    .summary
                    .finite_value(MetricTagId::TotalInputSequenceLength),
                Some(4.0)
            );
        }
    }

    #[test]
    fn mixed_endpoint_counts_admit_only_eligible_contributions_in_both_modes() {
        for use_server_token_count in [false, true] {
            let clock = Rc::new(SimClock::new());
            let config = MetricsConfig {
                use_server_token_count,
                ..MetricsConfig::default()
            };
            let observer = NativeMetricsObserver::new(clock.clone(), 0, config.clone());
            for failed in [false, true] {
                for (slot, input, eligible) in [(0, 2, true), (1, 4, true), (2, 7, false)] {
                    let uuid = Uuid::from_u128(100 + slot + u128::from(failed) * 3);
                    // Chat and raw-token endpoints are eligible; transcription
                    // carries usage but its synthetic input is not sent.
                    observer.on_arrival(uuid, 0, if eligible { input } else { 999 }, 3);
                    observer.on_token_eligibility(uuid, eligible, eligible);
                    observer.on_admit(uuid, 0, 0);
                    observer.on_usage(
                        uuid,
                        ObservedUsage {
                            prompt_tokens: Some(input),
                            completion_tokens: Some(3),
                            server_error_input: failed.then_some(input),
                            ..ObservedUsage::default()
                        },
                    );
                    if !failed {
                        observer.record_response(
                            uuid,
                            NativeResponseMetadata {
                                start_ns: Some(0),
                                end_ns: Some(100_000_000),
                                last_content_ns: Some(100_000_000),
                                ..NativeResponseMetadata::default()
                            },
                        );
                    }
                    clock.advance_to(100_000_000);
                    observer.on_terminal(
                        uuid,
                        if failed {
                            ReplayTerminalStatus::Failed
                        } else {
                            ReplayTerminalStatus::Completed
                        },
                    );
                    let record = observer.snapshot_record(uuid, 0).unwrap();
                    assert_eq!(record.tokens.input, eligible.then_some(input as u64));
                    assert_eq!(
                        record.tokens.client_input,
                        (eligible && !use_server_token_count).then_some(input as u64)
                    );
                    assert_eq!(
                        record.tokens.server_error_input,
                        (eligible && failed && use_server_token_count).then_some(input as u64)
                    );
                    assert_eq!(record.usage.prompt_tokens, Some(input as u64));
                }
            }
            let collection = observer.finish_with_records();
            // The Option admission decision survives the existing wire shapes;
            // re-ingesting under the union cannot restore ineligible counts.
            let retained: Vec<_> = collection
                .records
                .iter()
                .map(|(_, record)| record)
                .collect();
            let bytes = rmp_serde::to_vec(&retained).unwrap();
            let records: Vec<RecordIngest> = rmp_serde::from_slice(&bytes).unwrap();
            let mut replay = MetricsAccumulator::with_config(config);
            for record in records {
                replay.process_record(&record);
            }
            for summary in [collection.summary, replay.summarize()] {
                assert_eq!(
                    summary.finite_value(MetricTagId::TotalInputSequenceLength),
                    Some(6.0)
                );
                assert_eq!(
                    summary.finite_value(MetricTagId::TotalErrorInputSequenceLength),
                    Some(6.0)
                );
                assert_eq!(
                    summary.finite_value(MetricTagId::TotalUsagePromptTokens),
                    Some(13.0)
                );
            }
        }
    }

    #[test]
    fn absent_load_report_leaves_the_record_field_none() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(107);

        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        assert_eq!(
            observer
                .snapshot_record(uuid, 0)
                .expect("terminal record")
                .load_report,
            None
        );
    }

    #[test]
    fn round_trip_facts_are_recorded_only_for_completed_requests() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(100);
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_round_trip_metrics(
            uuid,
            ObservedRoundTripMetrics {
                last_send_to_last_content_ns: Some(300_000_000),
                mean_timestamp_lag_ns: Some(250_000_000.5),
            },
        );
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let record = observer.snapshot_record(uuid, 0).unwrap();
        assert_eq!(
            record.metric_overrides,
            vec![
                (
                    MetricTagId::TimeToLastRoundTrip,
                    MetricValue::Finite(300_000_000.0),
                ),
                (
                    MetricTagId::AverageRoundTripTime,
                    MetricValue::Finite(250_000_000.5),
                ),
            ]
        );

        let failed = Uuid::from_u128(101);
        observer.on_arrival(failed, 0, 4, 2);
        observer.on_round_trip_metrics(
            failed,
            ObservedRoundTripMetrics {
                last_send_to_last_content_ns: Some(1),
                mean_timestamp_lag_ns: Some(1.0),
            },
        );
        observer.on_terminal(failed, ReplayTerminalStatus::Failed);
        assert!(
            observer
                .snapshot_record(failed, 1)
                .unwrap()
                .metric_overrides
                .is_empty()
        );
    }

    #[test]
    fn invalid_round_trip_facts_remain_absent() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(102);
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_round_trip_metrics(
            uuid,
            ObservedRoundTripMetrics {
                last_send_to_last_content_ns: Some(-1),
                mean_timestamp_lag_ns: Some(f64::NAN),
            },
        );
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        assert!(
            observer
                .snapshot_record(uuid, 0)
                .unwrap()
                .metric_overrides
                .is_empty()
        );
    }

    #[test]
    fn classified_events_produce_ttfo_reasoning_and_usage_metrics() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(1);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                session_num: Some(9),
                turn_index: 2,
                conversation_id: Some("conversation".to_string()),
                ..RequestMetricMetadata::default()
            },
        );
        observer.on_arrival(uuid, 0, 8, 2);
        observer.on_admit(uuid, 1000000, 0);
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Reasoning);
        observer.on_classified_token(uuid, 20000000, ObservedTokenKind::Output);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(8),
                completion_tokens: Some(2),
                first_content_chunk_tokens: Some(1),
                prompt_cache_read_tokens: Some(3),
                prompt_cache_write_tokens: Some(4),
                prompt_cache_miss_tokens: Some(5),
                prompt_audio_tokens: Some(6),
                completion_audio_tokens: Some(7),
                accepted_prediction_tokens: Some(8),
                rejected_prediction_tokens: Some(9),
                tool_use_prompt_tokens: Some(10),
                prompt_audio_seconds: Some(1.25),
                ..ObservedUsage::default()
            },
        );
        observer.on_endpoint_metrics(
            uuid,
            ObservedEndpointMetrics {
                num_images: Some(2),
                video_inference_seconds: Some(0.25),
                video_peak_memory_mb: Some(512.0),
                tool_call_count: None,
                tool_payload_tokens: None,
            },
        );
        clock.advance_to(25_000_000);
        // Classified-token frames alone hardcode one token per chunk and are
        // not an honest count; supply the tokenizer-derived channel so this
        // test's token-count assertions reflect an honest report rather than
        // the chunk-count fallback.
        observer.on_visible_output_tokens(uuid, Some(1), Some(1));
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(1_000_000),
                end_ns: Some(25_000_000),
                last_content_ns: None,
                prompt_tokens: None,
                completion_tokens: None,
                http: RequestTrace::default(),
                trace_data: None,
                cancellation_ns: None,
            },
        );

        let collection = observer.finish_with_records();
        assert_eq!(collection.records.len(), 1);
        assert_eq!(collection.records[0].0, uuid);
        assert_eq!(collection.records[0].1.correlation_id, uuid.to_string());
        assert_eq!(collection.records[0].1.session_num, 9);
        assert_eq!(collection.records[0].1.turn_index, 2);
        assert_eq!(
            collection.records[0].1.tokens.first_content_chunk_tokens,
            Some(1)
        );
        assert_eq!(
            collection.records[0].1.usage,
            UsageMetrics {
                prompt_tokens: Some(8),
                completion_tokens: Some(2),
                total_tokens: None,
                reasoning_tokens: None,
                prompt_audio_tokens: Some(6),
                completion_audio_tokens: Some(7),
                accepted_prediction_tokens: Some(8),
                rejected_prediction_tokens: Some(9),
                prompt_cache_read_tokens: Some(3),
                prompt_cache_write_tokens: Some(4),
                prompt_cache_miss_tokens: Some(5),
                tool_use_prompt_tokens: Some(10),
                prompt_audio_seconds: Some(1.25),
            }
        );
        assert_eq!(collection.records[0].1.gaps_ns, vec![10_000_000]);
        let summary = collection.summary;
        assert_eq!(
            summary.finite_value(MetricTagId::ReasoningTokenCount),
            Some(1.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalOutputTokens),
            Some(1.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalOutputSequenceLength),
            Some(2.0)
        );
        assert_eq!(
            summary
                .result(MetricTagId::TimeToFirstOutputToken)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(19.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsageTotalTokens),
            None
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsagePromptAudioTokens),
            Some(6.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsageCompletionAudioTokens),
            Some(7.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsageAcceptedPredictionTokens),
            Some(8.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsageRejectedPredictionTokens),
            Some(9.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsageToolUsePromptTokens),
            Some(10.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalUsagePromptAudioSeconds),
            Some(1.25)
        );
        assert_eq!(summary.finite_value(MetricTagId::NumImages), Some(2.0));
        assert_eq!(
            summary.finite_value(MetricTagId::VideoInferenceTime),
            Some(250.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::VideoPeakMemory),
            Some(512.0)
        );
        // credit_drop_latency is gated to turn_index == 0 (matches Python's
        // drop_perf_ns capture, which only stamps the first turn of
        // a conversation); this record is turn_index 2, so it must be absent.
        assert!(summary.result(MetricTagId::CreditDropLatency).is_none());
    }

    #[test]
    fn credit_drop_latency_measures_dispatch_hop_on_first_turn_only() {
        // CreditDropLatency must measure the worker-local scheduling hop
        // (on_admit, aka the "credit dropped to the worker" moment) rather
        // than the credit-issuance stamp carried into `admit_ns`
        // (on_arrival), and only for turn_index == 0.
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(1);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                session_num: Some(1),
                turn_index: 0,
                conversation_id: Some("conversation".to_string()),
                ..RequestMetricMetadata::default()
            },
        );
        // Controller issues the credit at t=0; the worker only gets around to
        // scheduling/dispatching it at t=3ms (on_admit); the request itself
        // starts sending at t=5ms.
        observer.on_arrival(uuid, 0, 8, 2);
        observer.on_admit(uuid, 3_000_000, 0);
        clock.advance_to(10_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(5_000_000),
                end_ns: Some(10_000_000),
                last_content_ns: None,
                prompt_tokens: None,
                completion_tokens: None,
                http: RequestTrace::default(),
                trace_data: None,
                cancellation_ns: None,
            },
        );

        let summary = observer.finish();
        // start_ns (5ms) - on_admit dispatch timestamp (3ms) = 2ms, not
        // start_ns - credit_issued_ns (5ms), which is CreditToStartLatency's
        // job.
        assert_eq!(
            summary
                .result(MetricTagId::CreditDropLatency)
                .unwrap()
                .distribution()
                .unwrap()
                .avg,
            MetricValue::Finite(2.0)
        );
    }

    #[test]
    fn snapshot_record_yields_complete_record_without_consuming() {
        // The realtime reporter ingests one `snapshot_record` per completion; it
        // must carry token arrivals + terminal status and must NOT consume state.
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let a = Uuid::from_u128(31);
        observer.on_arrival(a, 0, 4, 0);
        observer.on_token(a, 10000000);
        observer.on_token(a, 20000000);
        clock.advance_to(40_000_000);
        observer.on_terminal(a, ReplayTerminalStatus::Completed);

        let record = observer.snapshot_record(a, 0).expect("completed record");
        assert_eq!(record.gaps_ns, vec![10_000_000]);
        assert!(!record.errored, "a Completed request is not an error");
        // Non-consuming: the authoritative finish still counts it.
        assert_eq!(
            observer.finish().finite_value(MetricTagId::RequestCount),
            Some(1.0)
        );
    }

    #[test]
    fn observed_cancellation_rebases_to_origin_and_survives_later_none_merge() {
        // guard: `record_response` rebases the observed cancellation
        // instant from the dispatch clock onto the (nonzero) run origin, and a
        // later terminal-facts report carrying no observation must not erase
        // it — the `.or()` merge law shared with the token counts.
        let clock = Rc::new(SimClock::new());
        let observer =
            NativeMetricsObserver::new(clock.clone(), 5_000_000_000, MetricsConfig::default());
        let uuid = Uuid::from_u128(311);
        observer.on_arrival(uuid, 0, 4, 0);
        // Observed on the dispatch clock 40 ns after the run origin.
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(5_000_000_010),
                end_ns: None,
                last_content_ns: None,
                prompt_tokens: None,
                completion_tokens: None,
                http: RequestTrace::default(),
                trace_data: None,
                cancellation_ns: Some(5_000_000_040),
            },
        );
        clock.advance_to(5_000_030_000);
        // The later terminal-facts report carries no cancellation observation;
        // the earlier rebased instant must survive the merge.
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: None,
                end_ns: Some(5_000_030_000),
                last_content_ns: Some(5_000_020_000),
                prompt_tokens: Some(3),
                completion_tokens: Some(7),
                http: RequestTrace::default(),
                trace_data: None,
                cancellation_ns: None,
            },
        );
        let record = observer.snapshot_record(uuid, 0).expect("arrived request");
        assert_eq!(record.cancellation_observed_ns, Some(40));
        assert!(
            !record.canceled,
            "an observed cancellation is not a terminal classification"
        );
    }

    /// Upstream ai-dynamo/aiperf#1273: the pinned Python oracle gates
    /// phase completion on a record-count barrier (`success + error >=
    /// final_requests_completed`), so a credit counted
    /// complete without emitting a record hangs a local run forever. Native has no
    /// record-count barrier — and this pins the records-side half of why the
    /// deficit cannot form: a request that was admitted but NEVER reached a
    /// terminal still materializes an errored record at finalization
    /// (`PendingRequest::into_record` defaults the absent terminal to
    /// `ReplayTerminalStatus::Failed`), so the drained record population can
    /// never be short of the admitted population.
    #[test]
    fn a_never_terminated_request_still_materializes_an_errored_record_at_finish() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let completed = Uuid::from_u128(41);
        let orphaned = Uuid::from_u128(42);
        observer.on_arrival(completed, 0, 4, 1);
        observer.on_arrival(orphaned, 0, 4, 1);
        clock.advance_to(10_000_000);
        observer.on_terminal(completed, ReplayTerminalStatus::Completed);
        // `orphaned` is admitted but never terminates: no token, no terminal,
        // no response — the producer-side gap the oracle's barrier could not
        // survive.

        let collection = observer.finish_with_records();

        assert_eq!(
            collection.records.len(),
            2,
            "every admitted request materializes a record at finalization"
        );
        let orphan = collection
            .records
            .iter()
            .find(|(uuid, _)| *uuid == orphaned)
            .map(|(_, record)| record)
            .expect("the never-terminated request still has a record");
        assert!(
            orphan.errored,
            "an absent terminal defaults to Failed, so the record is errored"
        );
        assert!(
            !orphan.canceled,
            "a never-terminated request is not a cancel"
        );
        let complete = collection
            .records
            .iter()
            .find(|(uuid, _)| *uuid == completed)
            .map(|(_, record)| record)
            .expect("the completed request has a record");
        assert!(
            !complete.errored,
            "a request terminated Completed is not errored"
        );
    }

    #[test]
    fn interleaved_tokens_survive_zero_and_underestimated_requested_output_lengths() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let zero_osl = Uuid::from_u128(20);
        let underestimated_osl = Uuid::from_u128(21);

        observer.on_arrival(zero_osl, 0, 4, 0);
        observer.on_arrival(underestimated_osl, 0, 4, 1);
        observer.on_token(zero_osl, 10000000);
        observer.on_token(underestimated_osl, 11000000);
        observer.on_token(zero_osl, 20000000);
        observer.on_token(underestimated_osl, 21000000);
        observer.on_token(underestimated_osl, 31000000);
        clock.advance_to(40_000_000);
        // Classified-token frames alone hardcode one token per chunk and are
        // not an honest count; supply the tokenizer-derived channel so the
        // TotalOutputTokens assertion below reflects an honest report.
        observer.on_visible_output_tokens(zero_osl, Some(2), None);
        observer.on_visible_output_tokens(underestimated_osl, Some(3), None);
        observer.on_terminal(zero_osl, ReplayTerminalStatus::Completed);
        observer.on_terminal(underestimated_osl, ReplayTerminalStatus::Completed);

        // Default metadata here is genuinely authored: unlike an unauthored
        // capacity hint, both explicit zero and a positive request survive.
        assert_eq!(
            observer
                .snapshot_record(zero_osl, 0)
                .unwrap()
                .tokens
                .requested_output,
            Some(0)
        );
        assert_eq!(
            observer
                .snapshot_record(underestimated_osl, 1)
                .unwrap()
                .tokens
                .requested_output,
            Some(1)
        );
        assert_eq!(
            observer.snapshot_record(zero_osl, 0).unwrap().gaps_ns,
            vec![10_000_000]
        );
        assert_eq!(
            observer
                .snapshot_record(underestimated_osl, 1)
                .unwrap()
                .gaps_ns,
            vec![10_000_000, 10_000_000]
        );

        let summary = observer.finish();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(2.0));
        assert_eq!(
            summary.finite_value(MetricTagId::TotalOutputTokens),
            Some(5.0)
        );
    }

    #[test]
    fn requested_output_sequence_length_absent_when_osl_never_authored() {
        // Python's RequestedOSLMetric raises NoMetricValue when `--osl` was
        // never explicitly authored (request_info.max_tokens is None), so
        // RequestedOutputSequenceLength/OslMismatchDiffPct/OslMismatchCount
        // must all go genuinely absent -- not report the dataset's internal
        // buffer-sizing default. `register_metadata` with
        // `requested_output_tokens_authored: false` is how the runtime signals
        // this (the on_arrival `requested_output_length` argument stays a
        // plain sizing hint used for trace/buffer capacity regardless).
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(40);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                requested_output_tokens_authored: false,
                ..RequestMetricMetadata::default()
            },
        );
        // requested_output_length=4 here is only a capacity hint (the
        // dataset's computed default for an unauthored --osl); it must not
        // surface as a "requested" value once unauthored.
        observer.on_arrival(uuid, 0, 4, 4);
        observer.on_token(uuid, 10_000_000);
        clock.advance_to(20_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.requested_output, None);
        let summary = collection.summary;
        assert_eq!(
            summary.finite_value(MetricTagId::RequestedOutputSequenceLength),
            None
        );
        assert_eq!(summary.finite_value(MetricTagId::OslMismatchCount), None);
        assert_eq!(summary.finite_value(MetricTagId::OslMismatchDiffPct), None);
        assert_eq!(
            summary.finite_value(MetricTagId::OslMismatchFullLengthCount),
            None
        );
    }

    #[test]
    fn max_response_timestamp_stays_content_bounded_matching_request_latency() {
        // Locks in the content-bounded endpoint at ingest.rs's `latency_ns` and
        // store.rs's `populate_raw_metrics`: MaxResponseTimestamp (and
        // therefore BenchmarkDuration) reads the last content-bearing frame
        // (`last_content_ns`), the same boundary RequestLatency uses,
        // instead of the raw transport terminal (`end_ns`). A trailing
        // usage-only chunk or `[DONE]` frame must not silently widen
        // BenchmarkDuration -- and every rate metric dividing by it
        // (RequestThroughput, Goodput, output-token throughput) -- past what
        // the response actually delivered. Matches Python's
        // content-bounded MaxResponseTimestamp.
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(41);
        observer.on_arrival(uuid, 0, 4, 4);
        observer.on_token(uuid, 10_000_000);
        clock.advance_to(20_000_000);
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(0),
                // Last content frame at 10ms; transport terminal (trailing
                // usage-only/[DONE] frame) trails another 10ms after that.
                last_content_ns: Some(10_000_000),
                end_ns: Some(20_000_000),
                ..NativeResponseMetadata::default()
            },
        );
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(
            collection.records[0].1.latency_ns(),
            10_000_000,
            "RequestLatency ends at the last content frame"
        );
        let summary = collection.summary;
        assert_eq!(
            summary.finite_value(MetricTagId::MaxResponseTimestamp),
            Some(10_000_000.0),
            "MaxResponseTimestamp stays content-bounded, ignoring the trailing frame"
        );
        assert_eq!(
            summary.finite_value(MetricTagId::BenchmarkDuration),
            Some(0.01),
            "BenchmarkDuration inherits MaxResponseTimestamp's content-bounded endpoint (seconds display unit)"
        );
    }

    #[test]
    fn canceled_record_with_native_cancellation_error_is_canceled_not_successful() {
        let observer =
            NativeMetricsObserver::new(Rc::new(SimClock::new()), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(71);
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_admit(uuid, 1, 0);
        observer.on_token(uuid, 2);
        // Native HTTP report completion retains the cancellation error before
        // reconciling its Canceled settlement. Partial content must not turn
        // this record into a Complete or Truncated success.
        observer.record_error(uuid, ErrorDetails::cancelled("request cancelled"));
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Canceled, 3);
        let record = observer.drain_terminal_record(uuid, 0).unwrap();
        assert!(!record.errored);
        assert!(record.canceled);
        assert_eq!(record.error_details.as_ref().unwrap().code, Some(499));
        assert_eq!(
            aiperf_core::model::metrics::outcome::Outcome::of_record(&record),
            aiperf_core::model::metrics::outcome::Outcome::Canceled,
        );
    }

    #[test]
    fn wall_limit_cancellation_keeps_the_canceled_class_and_native_error() {
        let observer =
            NativeMetricsObserver::new(Rc::new(SimClock::new()), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(72);
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_admit(uuid, 1, 0);
        // The agent wall limit aborts an in-flight request before response
        // accounting. HTTP finalization retains this diagnostic on the abort.
        observer.record_error(uuid, ErrorDetails::cancelled("HTTP operation cancelled"));
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                cancellation_ns: Some(3),
                ..NativeResponseMetadata::default()
            },
        );
        observer.on_terminal_at(uuid, ReplayTerminalStatus::Canceled, 3);
        let record = observer.drain_terminal_record(uuid, 0).unwrap();
        assert!(record.canceled);
        assert!(!record.errored);
        assert!(record.unabsorbed_abort);
        assert_eq!(record.cancellation_observed_ns, Some(3));
        assert_eq!(record.error_details.as_ref().unwrap().code, Some(499));
        assert_eq!(
            aiperf_core::model::metrics::outcome::Outcome::of_record(&record),
            aiperf_core::model::metrics::outcome::Outcome::Canceled,
        );
    }

    #[test]
    fn terminal_snapshot_does_not_consume_authoritative_record() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(7);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                session_num: Some(12),
                ..RequestMetricMetadata::default()
            },
        );
        observer.on_arrival(uuid, 1000000, 4, 2);
        observer.on_admit(uuid, 2000000, 0);
        clock.advance_to(9_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let snapshot = observer.snapshot_record(uuid, 12).unwrap();
        assert_eq!(snapshot.request_index, Some(0));
        assert_eq!(snapshot.session_num, 12);
        assert_eq!(snapshot.start_ns, 2_000_000);
        assert_eq!(snapshot.end_ns, 9_000_000);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records, vec![(uuid, snapshot)]);
    }

    #[test]
    fn terminal_at_preserves_observed_time_in_delayed_retained_and_folded_records() {
        for status in [ReplayTerminalStatus::Failed, ReplayTerminalStatus::Canceled] {
            for aggregate_only in [false, true] {
                for consume in [false, true] {
                    let clock = Rc::new(SimClock::new());
                    let origin_ns = 100_000_000;
                    let config = MetricsConfig::default();
                    let observer = Rc::new(if aggregate_only {
                        NativeMetricsObserver::new_aggregate_only(
                            clock.clone(),
                            origin_ns,
                            config.clone(),
                        )
                    } else {
                        NativeMetricsObserver::new(clock.clone(), origin_ns, config.clone())
                    });
                    let tee = ObserverTee::new(vec![observer.clone()]);
                    let uuid = Uuid::from_u128(30);
                    tee.on_arrival(uuid, 1_000_000, 4, 2);
                    tee.on_admit(uuid, 2_000_000, 0);
                    clock.advance_to(origin_ns + 5_000_000);
                    let observed_terminal_ns = clock.now_ns() - origin_ns;

                    // Enrichment delays the callback, not the observed terminal.
                    clock.advance_to(origin_ns + 50_000_000);
                    tee.on_input_tokens(uuid, Some(7));
                    tee.on_terminal_at(uuid, status, observed_terminal_ns);
                    clock.advance_to(origin_ns + 90_000_000);

                    let snapshot = observer.snapshot_record(uuid, 0).unwrap();
                    assert_eq!(snapshot.start_ns, 2_000_000);
                    assert_eq!(snapshot.end_ns, 5_000_000);
                    assert_eq!(snapshot.errored, status == ReplayTerminalStatus::Failed);
                    assert_eq!(snapshot.canceled, status == ReplayTerminalStatus::Canceled);
                    assert_eq!(snapshot.tokens.client_input, Some(7));
                    assert_eq!(snapshot.first_token_ns, None);
                    assert_eq!(snapshot.last_token_ns, None);
                    assert_eq!(snapshot.last_content_ns, None);
                    assert_eq!(snapshot.token_frame_count, 0);
                    assert_eq!(snapshot.http, RequestTrace::default());
                    assert!(snapshot.trace_data.is_none());

                    if consume {
                        let record = observer.drain_terminal_record(uuid, 0).unwrap();
                        assert_eq!(record, snapshot);
                        let mut folded = MetricsAccumulator::with_config(config);
                        folded.process_record(&record);
                        assert_eq!(
                            folded.summarize().record_span_ns(),
                            Some((2_000_000, 5_000_000))
                        );
                        assert!(observer.finish_with_records().records.is_empty());
                    } else {
                        let collection = observer.finish_with_records();
                        assert_eq!(collection.records, vec![(uuid, snapshot)]);
                        assert_eq!(
                            collection.summary.record_span_ns(),
                            Some((2_000_000, 5_000_000))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn terminal_at_and_current_time_callbacks_keep_the_first_terminal() {
        let clock = Rc::new(SimClock::new());
        let observer =
            NativeMetricsObserver::new(clock.clone(), 100_000_000, MetricsConfig::default());
        let explicit = Uuid::from_u128(31);
        let current = Uuid::from_u128(32);
        for uuid in [explicit, current] {
            observer.on_arrival(uuid, 0, 4, 2);
        }
        clock.advance_to(150_000_000);
        observer.on_terminal_at(explicit, ReplayTerminalStatus::Failed, 5_000_000);
        observer.on_terminal(current, ReplayTerminalStatus::Canceled);
        clock.advance_to(190_000_000);
        observer.on_terminal(explicit, ReplayTerminalStatus::Canceled);
        observer.on_terminal_at(current, ReplayTerminalStatus::Failed, 6_000_000);

        let explicit = observer.snapshot_record(explicit, 0).unwrap();
        assert_eq!(explicit.end_ns, 5_000_000);
        assert!(explicit.errored && !explicit.canceled);
        let current = observer.snapshot_record(current, 1).unwrap();
        assert_eq!(current.end_ns, 50_000_000);
        assert!(current.canceled && !current.errored);
    }

    #[test]
    fn transport_response_end_precedes_explicit_terminal_time_in_record_projection() {
        for aggregate_only in [false, true] {
            for response_first in [false, true] {
                let clock = Rc::new(SimClock::new());
                let observer = if aggregate_only {
                    NativeMetricsObserver::new_aggregate_only(
                        clock.clone(),
                        100_000_000,
                        MetricsConfig::default(),
                    )
                } else {
                    NativeMetricsObserver::new(clock.clone(), 100_000_000, MetricsConfig::default())
                };
                let uuid = Uuid::from_u128(33);
                observer.on_arrival(uuid, 0, 4, 2);
                let response = NativeResponseMetadata {
                    start_ns: Some(102_000_000),
                    end_ns: Some(104_000_000),
                    ..NativeResponseMetadata::default()
                };
                clock.advance_to(150_000_000);
                if response_first {
                    observer.record_response(uuid, response);
                    observer.on_terminal_at(uuid, ReplayTerminalStatus::Failed, 5_000_000);
                } else {
                    observer.on_terminal_at(uuid, ReplayTerminalStatus::Failed, 5_000_000);
                    observer.record_response(uuid, response);
                }
                assert_eq!(observer.record_counts(), (1, usize::from(!aggregate_only)));
                let collection = observer.finish_with_records();
                assert_eq!(collection.records[0].1.start_ns, 2_000_000);
                assert_eq!(collection.records[0].1.end_ns, 4_000_000);
            }
        }
    }

    #[test]
    fn terminal_drain_moves_token_storage_to_streaming_owner() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(8);
        observer.on_arrival(uuid, 0, 4, 1);
        observer.on_token(uuid, 2000000);
        observer.on_token(uuid, 4000000);
        clock.advance_to(5_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        assert_eq!(observer.record_counts(), (1, 1));
        let record = observer.drain_terminal_record(uuid, 0).unwrap();
        assert_eq!(record.gaps_ns, vec![2_000_000]);
        assert_eq!(observer.record_counts(), (1, 0));
        assert!(observer.drain_terminal_record(uuid, 0).is_none());

        let collection = observer.finish_with_records();
        assert!(collection.records.is_empty());
        assert_eq!(
            collection.summary.finite_value(MetricTagId::RequestCount),
            None
        );
    }

    #[test]
    fn finalizer_visits_absolute_request_slots_not_arrival_order() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let slot_two = Uuid::from_u128(20);
        let slot_zero = Uuid::from_u128(21);
        for (uuid, request_index, correlation_id) in
            [(slot_two, 2, "slot-two"), (slot_zero, 0, "slot-zero")]
        {
            observer.register_metadata(
                uuid,
                RequestMetricMetadata {
                    request_index: Some(request_index),
                    correlation_id: Some(correlation_id.to_owned()),
                    ..RequestMetricMetadata::default()
                },
            );
            observer.on_arrival(uuid, request_index as i64, 4, 1);
            observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        }

        let collection = observer.finish_with_records();
        assert_eq!(
            collection
                .records
                .iter()
                .map(|(_uuid, record)| (record.request_index, record.correlation_id.as_str()))
                .collect::<Vec<_>>(),
            vec![(Some(0), "slot-zero"), (Some(2), "slot-two")]
        );
    }

    #[test]
    fn observer_retains_actual_transport_route_and_fallback_reason() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(23);
        observer.on_arrival(uuid, 0, 4, 1);
        observer.on_transport_route(
            uuid,
            ObservedTransportRoute {
                actual_route: TransportRoute::HttpSse,
                fallback_reason: Some(TransportFallbackReason::UnsupportedUpgrade),
            },
        );
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(
            collection.records[0].1.transport.actual_route,
            Some(TransportRoute::HttpSse)
        );
        assert_eq!(
            collection.records[0].1.transport.fallback_reason,
            Some(TransportFallbackReason::UnsupportedUpgrade)
        );
    }

    #[test]
    fn aggregate_only_observer_releases_completed_uuid_lookup() {
        let clock = Rc::new(SimClock::new());
        let observer =
            NativeMetricsObserver::new_aggregate_only(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(22);
        observer.on_arrival(uuid, 0, 4, 1);
        clock.advance_to(2_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        assert_eq!(observer.record_counts(), (1, 1));
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                end_ns: Some(2_000_000),
                ..NativeResponseMetadata::default()
            },
        );

        assert_eq!(observer.record_counts(), (1, 0));
        let summary = observer.finish();
        assert_eq!(summary.finite_value(MetricTagId::RequestCount), None);
        assert_eq!(
            summary.finite_value(MetricTagId::ErrorRequestCount),
            Some(1.0)
        );
    }

    #[test]
    fn observer_keeps_chunk_facts_and_uses_client_token_counts_in_default_mode() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(9);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                dimensions: ModelEndpoint {
                    endpoint_url: Some("https://endpoint/v1/chat/completions".to_string()),
                    model: Some("model-a".to_string()),
                },
                ..RequestMetricMetadata::default()
            },
        );
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        observer.on_token(uuid, 10000000);
        observer.on_token(uuid, 20000000);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(8),
                completion_tokens: Some(5),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(100_000_000);
        // The client token count is the tokenizer-derived channel, not the raw
        // per-chunk arrival count (which hardcodes one token per chunk and
        // would undercount multi-token chunks) -- report it as production code
        // does via `on_visible_output_tokens`.
        observer.on_visible_output_tokens(uuid, Some(2), None);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.token_frame_count, 2);
        assert_eq!(collection.records[0].1.tokens.output, Some(2));
        assert_eq!(collection.records[0].1.usage.completion_tokens, Some(5));
        // DEFAULT mode: OSL is the CLIENT count (2 observed tokens), byte-exact
        // with Python; the server `usage.completion_tokens` (5) is retained for the
        // usage_* metrics and discrepancy diagnostic but is NOT authoritative here.
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalOutputSequenceLength),
            Some(2.0)
        );
        assert_eq!(collection.summary.inference_series().len(), 1);
        assert_eq!(
            collection.summary.inference_series()[0]
                .dimensions()
                .model
                .as_deref(),
            Some("model-a")
        );
        let icl = collection
            .summary
            .result(MetricTagId::InterChunkLatency)
            .unwrap();
        assert_eq!(icl.distribution().unwrap().count, 1);
    }

    // A provider (e.g. Anthropic) that never reports a total-tokens synonym
    // must leave `usage_total_tokens` absent, matching Python's `Usage.total_tokens`
    // which never falls through to `prompt_tokens + completion_tokens`.
    #[test]
    fn usage_total_tokens_is_never_derived_when_the_provider_omits_it() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(200);
        observer.on_arrival(uuid, 0, 4, 2);
        observer.on_admit(uuid, 0, 0);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(100),
                completion_tokens: Some(50),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(1);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let usage = &collection.records[0].1.usage;
        assert_eq!(usage.prompt_tokens, Some(100));
        assert_eq!(usage.completion_tokens, Some(50));
        assert_eq!(usage.total_tokens, None);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "count authority must be registered before arrival")]
    fn resolved_profile_count_authority_rejects_registration_after_arrival() {
        let observer =
            NativeMetricsObserver::new(Rc::new(SimClock::new()), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(1);
        observer.on_arrival(uuid, 0, 5, 4);
        observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                use_server_token_count: Some(true),
                ..RequestMetricMetadata::default()
            },
        );
    }

    #[test]
    fn resolved_profile_count_authority_overrides_run_default_in_both_directions() {
        for run_default in [false, true] {
            let observer = NativeMetricsObserver::new(
                Rc::new(SimClock::new()),
                0,
                MetricsConfig {
                    use_server_token_count: run_default,
                    ..MetricsConfig::default()
                },
            );
            for (index, profile) in [Some(true), Some(false), None].into_iter().enumerate() {
                let uuid = Uuid::from_u128(index as u128 + 1);
                observer.register_metadata(
                    uuid,
                    RequestMetricMetadata {
                        use_server_token_count: profile,
                        ..RequestMetricMetadata::default()
                    },
                );
                observer.on_arrival(uuid, 0, 5, 4);
                observer.on_visible_output_tokens(uuid, Some(3), Some(1));
                observer.on_usage(
                    uuid,
                    ObservedUsage {
                        prompt_tokens: Some(17),
                        completion_tokens: Some(9),
                        reasoning_tokens: Some(2),
                        ..ObservedUsage::default()
                    },
                );
                observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
                let counts = observer.snapshot_record(uuid, 0).unwrap().tokens;
                let server_counts = profile.unwrap_or(run_default);
                assert_eq!(counts.uses_server_counts, server_counts);
                assert_eq!(counts.input, Some(if server_counts { 17 } else { 5 }));
                assert_eq!(counts.output, Some(if server_counts { 7 } else { 3 }));
                assert_eq!(counts.reasoning, Some(if server_counts { 2 } else { 1 }));
                assert_eq!(counts.client_input, (!server_counts).then_some(5));
            }
        }
    }

    #[test]
    fn request_local_server_counts_are_strict_and_do_not_change_other_requests() {
        for usage in [
            ObservedUsage::default(),
            ObservedUsage {
                prompt_tokens: Some(17),
                completion_tokens: Some(9),
                reasoning_tokens: Some(2),
                ..ObservedUsage::default()
            },
        ] {
            let clock = Rc::new(SimClock::new());
            let observer = Rc::new(NativeMetricsObserver::new(
                clock.clone(),
                0,
                MetricsConfig::default(),
            ));
            let tee = ObserverTee::new(vec![observer.clone()]);
            for (index, promoted) in [true, false].into_iter().enumerate() {
                let uuid = Uuid::from_u128(index as u128 + 1);
                tee.on_arrival(uuid, 0, 5, 4);
                tee.on_admit(uuid, 0, 0);
                tee.on_visible_output_tokens(uuid, Some(3), Some(1));
                if promoted {
                    tee.on_server_token_count(uuid);
                    tee.on_server_token_count(uuid); // promotion is idempotent
                }
                tee.on_usage(uuid, usage);
                tee.on_terminal(uuid, ReplayTerminalStatus::Completed);
                let record = observer.snapshot_record(uuid, 0).unwrap();
                let counts = record.tokens;
                assert_eq!(counts.uses_server_counts, promoted);
                assert_eq!(counts.client_input, (!promoted).then_some(5));
                assert_eq!(
                    counts.input,
                    if promoted {
                        usage.prompt_tokens.map(|n| n as u64)
                    } else {
                        Some(5)
                    }
                );
                assert_eq!(
                    counts.output,
                    if promoted {
                        usage.completion_tokens.map(|n| n as u64 - 2)
                    } else {
                        Some(3)
                    }
                );
                assert_eq!(
                    counts.reasoning,
                    if promoted {
                        usage.reasoning_tokens.map(|n| n as u64)
                    } else {
                        Some(1)
                    }
                );
                // Same-binary retained records carry authority through shipment.
                let decoded: aiperf_core::model::metrics::ingest::RecordIngest =
                    rmp_serde::from_slice(&rmp_serde::to_vec(&record).unwrap()).unwrap();
                assert_eq!(decoded.tokens, counts);
            }
        }
    }

    #[test]
    fn observer_uses_server_usage_for_token_counts_under_use_server_token_count() {
        let clock = Rc::new(SimClock::new());
        let config = MetricsConfig {
            use_server_token_count: true,
            ..MetricsConfig::default()
        };
        let observer = NativeMetricsObserver::new(clock.clone(), 0, config);
        let uuid = Uuid::from_u128(11);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        // Two observed client tokens, but server usage is authoritative here.
        observer.on_token(uuid, 10000000);
        observer.on_token(uuid, 20000000);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(8),
                completion_tokens: Some(5),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(100_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        // Under `use_server_token_count`, ISL comes from `usage.prompt_tokens` (8)
        // and OSL/output from `usage.completion_tokens` (5) — NOT the two observed
        // client tokens — matching the Python server-token-count path.
        assert_eq!(collection.records[0].1.tokens.input, Some(8));
        assert_eq!(collection.records[0].1.tokens.output, Some(5));
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalOutputSequenceLength),
            Some(5.0)
        );
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalInputSequenceLength),
            Some(8.0)
        );
    }

    #[test]
    fn partial_server_usage_preserves_absent_output_and_client_fallbacks() {
        for use_server_token_count in [false, true] {
            for prefer_server_output_token_count in [false, true] {
                for use_visible_count in [false, true] {
                    for reasoning_tokens in [None, Some(0), Some(1)] {
                        let clock = Rc::new(SimClock::new());
                        let observer = NativeMetricsObserver::new(
                            clock.clone(),
                            0,
                            MetricsConfig {
                                use_server_token_count,
                                prefer_server_output_token_count,
                                ..MetricsConfig::default()
                            },
                        );
                        let uuid = Uuid::from_u128(25);
                        observer.on_arrival(uuid, 0, 8, 5);
                        observer.on_admit(uuid, 0, 0);
                        if use_visible_count {
                            observer.on_classified_token(
                                uuid,
                                10_000_000,
                                ObservedTokenKind::Output,
                            );
                            observer.on_visible_output_tokens(uuid, Some(2), None);
                        } else {
                            observer.on_output_tokens(uuid, 10_000_000, 2);
                        }
                        observer.on_usage(
                            uuid,
                            ObservedUsage {
                                prompt_tokens: Some(5),
                                reasoning_tokens,
                                ..ObservedUsage::default()
                            },
                        );
                        clock.advance_to(20_000_000);
                        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

                        let collection = observer.finish_with_records();
                        let record = &collection.records[0].1;
                        assert_eq!(record.usage.prompt_tokens, Some(5));
                        assert_eq!(record.usage.completion_tokens, None);
                        assert_eq!(
                            record.tokens.input,
                            Some(if use_server_token_count { 5 } else { 8 })
                        );
                        assert_eq!(record.tokens.output, (!use_server_token_count).then_some(2));
                        let expected_osl = if use_server_token_count {
                            reasoning_tokens.map(|value| value as u64)
                        } else {
                            Some(2)
                        };
                        assert_eq!(record.tokens.output_sequence_length(), expected_osl);
                        assert_eq!(
                            collection
                                .summary
                                .finite_value(MetricTagId::TotalOutputSequenceLength),
                            expected_osl.map(|value| value as f64)
                        );
                        if use_server_token_count {
                            assert_eq!(
                                record.tokens.reasoning,
                                reasoning_tokens.map(|value| value as u64)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn server_output_preserves_zero_and_subtracts_reasoning_without_client_fallback() {
        for completion_tokens in [0_u64, 5] {
            for reasoning_tokens in [None, Some(0), Some(1), Some(9)] {
                let clock = Rc::new(SimClock::new());
                let observer = NativeMetricsObserver::new(
                    clock.clone(),
                    0,
                    MetricsConfig {
                        use_server_token_count: true,
                        prefer_server_output_token_count: true,
                        ..MetricsConfig::default()
                    },
                );
                let uuid = Uuid::from_u128(26);
                observer.on_arrival(uuid, 0, 8, 5);
                observer.on_admit(uuid, 0, 0);
                observer.on_output_tokens(uuid, 10_000_000, 2);
                observer.on_visible_output_tokens(uuid, Some(2), None);
                observer.on_usage(
                    uuid,
                    ObservedUsage {
                        prompt_tokens: Some(5),
                        completion_tokens: Some(completion_tokens as usize),
                        reasoning_tokens,
                        ..ObservedUsage::default()
                    },
                );
                clock.advance_to(20_000_000);
                observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
                let collection = observer.finish_with_records();
                assert_eq!(
                    collection.records[0].1.tokens.output,
                    Some(completion_tokens.saturating_sub(reasoning_tokens.unwrap_or(0) as u64))
                );
            }
        }
    }

    #[test]
    fn server_count_mode_warns_when_usage_is_absent() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(
            clock.clone(),
            0,
            MetricsConfig {
                use_server_token_count: true,
                ..MetricsConfig::default()
            },
        );
        let uuid = Uuid::from_u128(2601);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        observer.on_output_tokens(uuid, 10_000_000, 2);
        observer.on_usage(uuid, ObservedUsage::default());
        clock.advance_to(20_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let (collection, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| observer.finish_with_records());
        assert!(
            logs.contains("Server did not provide token usage information"),
            "missing server-usage warning: {logs}"
        );
        let tokens = &collection.records[0].1.tokens;
        assert_eq!(tokens.input, None);
        assert_eq!(tokens.output, None);
        assert_eq!(tokens.reasoning, None);
    }

    #[test]
    fn server_count_mode_latches_repeated_usage_warnings() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(
            clock.clone(),
            0,
            MetricsConfig {
                use_server_token_count: true,
                ..MetricsConfig::default()
            },
        );
        let drained = Uuid::from_u128(2603);
        let retained = [Uuid::from_u128(2604), Uuid::from_u128(2605)];
        for uuid in std::iter::once(drained).chain(retained) {
            observer.on_arrival(uuid, 0, 8, 5);
            observer.on_admit(uuid, 0, 0);
            observer.on_output_tokens(uuid, 10_000_000, 2);
            observer.on_usage(uuid, ObservedUsage::default());
        }
        clock.advance_to(20_000_000);
        for uuid in std::iter::once(drained).chain(retained) {
            observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        }

        let ((drained_record, collection), logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| {
                (
                    observer.drain_terminal_record(drained, 0),
                    observer.finish_with_records(),
                )
            });
        assert!(drained_record.is_some());
        assert_eq!(collection.records.len(), 2);
        assert_eq!(
            logs.matches("Server did not provide token usage information")
                .count(),
            1,
            "the missing-usage warning must be latched: {logs}"
        );
        assert!(
            logs.contains("Server token usage warnings repeated")
                && logs.contains("missing_usage_requests=3")
                && logs.contains("inconsistent_usage_requests=0"),
            "repeated warnings must be totalled once: {logs}"
        );
    }

    #[test]
    fn server_count_mode_warns_when_reasoning_exceeds_completion() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(
            clock.clone(),
            0,
            MetricsConfig {
                use_server_token_count: true,
                ..MetricsConfig::default()
            },
        );
        let uuid = Uuid::from_u128(2602);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        observer.on_output_tokens(uuid, 10_000_000, 2);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(8),
                completion_tokens: Some(2),
                reasoning_tokens: Some(3),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(20_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let (collection, logs) =
            aiperf_test_support::tracing_capture::capture_logs(|| observer.finish_with_records());
        assert!(
            logs.contains("Server reported inconsistent token counts")
                && logs.contains("completion_tokens=2")
                && logs.contains("reasoning_tokens=3"),
            "missing completion/reasoning inconsistency warning: {logs}"
        );
        assert_eq!(collection.records[0].1.tokens.output, Some(0));
    }

    #[test]
    fn server_error_input_requires_an_explicit_marker_and_server_count_mode() {
        for server_counts in [false, true] {
            for is_marked in [false, true] {
                for reported_input in [0, 5] {
                    let clock = Rc::new(SimClock::new());
                    let observer = NativeMetricsObserver::new(
                        clock.clone(),
                        0,
                        MetricsConfig {
                            use_server_token_count: server_counts,
                            ..MetricsConfig::default()
                        },
                    );
                    let uuid = Uuid::from_u128(12);
                    observer.on_arrival(uuid, 0, 8, 5);
                    observer.on_admit(uuid, 0, 0);
                    observer.on_usage(
                        uuid,
                        ObservedUsage {
                            prompt_tokens: Some(reported_input),
                            server_error_input: is_marked.then_some(reported_input),
                            ..ObservedUsage::default()
                        },
                    );
                    clock.advance_to(10_000_000);
                    observer.on_terminal(uuid, ReplayTerminalStatus::Failed);
                    let collection = observer.finish_with_records();
                    let tokens = collection.records[0].1.tokens;
                    assert_eq!(
                        tokens.input,
                        Some(if server_counts {
                            reported_input as u64
                        } else {
                            8
                        })
                    );
                    assert_eq!(tokens.client_input, (!server_counts).then_some(8));
                    assert_eq!(
                        tokens.server_error_input,
                        (server_counts && is_marked).then_some(reported_input as u64)
                    );
                    assert_eq!(
                        collection
                            .summary
                            .finite_value(MetricTagId::TotalErrorInputSequenceLength),
                        if server_counts {
                            is_marked.then_some(reported_input as f64)
                        } else {
                            Some(8.0)
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn error_input_sequence_length_is_absent_under_use_server_token_count() {
        // The pinned Python parser disables input tokenization on transport
        // errors in server-count mode. Without server usage, error ISL stays
        // absent rather than falling back to the pre-dispatch client count.
        let clock = Rc::new(SimClock::new());
        let config = MetricsConfig {
            use_server_token_count: true,
            ..MetricsConfig::default()
        };
        let observer = NativeMetricsObserver::new(clock.clone(), 0, config);
        let uuid = Uuid::from_u128(12);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        clock.advance_to(10_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Failed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.client_input, None);
        assert_eq!(collection.records[0].1.tokens.input, None);
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalErrorInputSequenceLength),
            None
        );
    }

    /// The post-response sent-body count replaces the authored arrival
    /// length, and its absence (nothing tokenizable) leaves no client ISL.
    #[test]
    fn post_response_input_tokens_replace_the_authored_arrival_length() {
        for (reported, expected) in [(Some(13), Some(13)), (None, None)] {
            let clock = Rc::new(SimClock::new());
            let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
            let uuid = Uuid::from_u128(13);
            observer.on_arrival(uuid, 0, 8, 5);
            observer.on_admit(uuid, 0, 0);
            clock.advance_to(10_000_000);
            observer.on_input_tokens(uuid, reported);
            observer.on_terminal(uuid, ReplayTerminalStatus::Failed);

            let collection = observer.finish_with_records();
            assert_eq!(collection.records[0].1.tokens.client_input, expected);
            assert_eq!(collection.records[0].1.tokens.input, expected);
        }
    }

    #[test]
    fn error_input_sequence_length_remains_client_tokenized_in_client_mode() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(12);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        clock.advance_to(10_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Failed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.client_input, Some(8));
        assert_eq!(collection.records[0].1.tokens.input, Some(8));
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalErrorInputSequenceLength),
            Some(8.0)
        );
    }

    // An empty frame log is "not measured", not "measured zero", for every
    // terminal: a request that failed or was rejected before its first frame,
    // one canceled before any frame, or one that completed without a token
    // frame (the oracle turns a no-content success into an error record). The
    // absent first token and OSL are what graph replay consumes: such a call
    // reports `invalid_ttft` and `missing_observed_osl`, never a zero decode.
    #[test]
    fn empty_trace_never_reports_a_measured_zero_output_count() {
        for status in [
            ReplayTerminalStatus::Failed,
            ReplayTerminalStatus::Rejected,
            ReplayTerminalStatus::Canceled,
            ReplayTerminalStatus::Completed,
        ] {
            for prefer_server_output_token_count in [false, true] {
                let clock = Rc::new(SimClock::new());
                let config = MetricsConfig {
                    prefer_server_output_token_count,
                    ..MetricsConfig::default()
                };
                let observer = NativeMetricsObserver::new(clock.clone(), 0, config);
                let uuid = Uuid::from_u128(0x5e01);
                observer.on_arrival(uuid, 0, 8, 5);
                observer.on_admit(uuid, 0, 0);
                clock.advance_to(10_000_000);
                observer.on_terminal(uuid, status);

                let collection = observer.finish_with_records();
                let record = &collection.records[0].1;
                let context = format!(
                    "status={status:?} prefer_server_output_token_count={prefer_server_output_token_count}"
                );
                assert_eq!(
                    record.errored,
                    matches!(
                        status,
                        ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected
                    ),
                    "{context}"
                );
                assert_eq!(
                    record.canceled,
                    status == ReplayTerminalStatus::Canceled,
                    "{context}"
                );
                assert_eq!(record.token_frame_count, 0, "{context}");
                assert_eq!(record.first_token_ns, None, "{context}");
                assert_eq!(record.tokens.output, None, "{context}");
                assert_eq!(record.tokens.output_sequence_length(), None, "{context}");
                assert_eq!(
                    collection
                        .summary
                        .finite_value(MetricTagId::TotalOutputSequenceLength),
                    None,
                    "{context}"
                );
                assert!(
                    collection
                        .summary
                        .result(MetricTagId::OutputSequenceLength)
                        .is_none(),
                    "{context}"
                );
            }
        }
    }

    // The empty-log rule must not hide a real transport-reported frame count.
    // Pin the reliable-channel invariant behind the positive-output gate: zero
    // callbacks are ignored and every retained frame is a TokenEmission.
    #[test]
    fn reliable_output_frame_count_still_reports_when_the_log_is_not_empty() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(0x5e02);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        observer.on_output_tokens(uuid, 4_000_000, 0);
        observer.on_output_tokens(uuid, 5_000_000, 3);
        {
            let state = observer.state.borrow();
            let request = state.request(uuid).unwrap();
            assert!(request.chunk_count_reliable);
            assert_eq!(request.trace.frames.len(), 1);
            assert!(
                request
                    .trace
                    .frames
                    .iter()
                    .all(|frame| frame.kind == FrameKind::TokenEmission)
            );
        }
        clock.advance_to(10_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let record = &collection.records[0].1;
        assert!(!record.errored);
        assert_eq!(record.token_frame_count, 1);
        assert_eq!(record.tokens.output, Some(3));
        assert_eq!(record.tokens.output_sequence_length(), Some(3));
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalOutputSequenceLength),
            Some(3.0)
        );
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::OutputSequenceLength),
            Some(3.0)
        );
    }

    // Server-reported and gRPC usage can measure a successful zero without any
    // token frame. The visible count keeps that zero distinct from an empty log.
    #[test]
    fn visible_zero_output_count_remains_a_measured_zero() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(0x5e03);
        observer.on_arrival(uuid, 0, 8, 5);
        observer.on_admit(uuid, 0, 0);
        observer.on_visible_output_tokens(uuid, Some(0), None);
        clock.advance_to(10_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let record = &collection.records[0].1;
        assert!(!record.errored);
        assert_eq!(record.token_frame_count, 0);
        assert_eq!(record.tokens.output, Some(0));
        assert_eq!(record.tokens.output_sequence_length(), Some(0));
        assert_eq!(
            collection
                .summary
                .finite_value(MetricTagId::TotalOutputSequenceLength),
            None
        );
        assert!(
            collection
                .summary
                .result(MetricTagId::OutputSequenceLength)
                .is_none(),
            "the record produced-tokens capability gate still suppresses aggregate OSL"
        );
    }

    // The token-ID count crosses the observer seam as an independent sibling of
    // the text-derived OSL: it lands on `TokenCounts` without displacing
    // `output`/`reasoning`, so `output_sequence_length()` is unchanged.
    #[test]
    fn output_token_ids_count_crosses_the_observer_seam() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(7);
        observer.on_arrival(uuid, 0, 8, 2);
        observer.on_admit(uuid, 1000000, 0);
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Output);
        observer.on_classified_token(uuid, 20000000, ObservedTokenKind::Output);
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(8),
                completion_tokens: Some(2),
                output_token_ids_count: Some(5),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(25_000_000);
        // Tokenizer-derived count crosses the seam independently of the
        // token-ID-count assertion this test targets.
        observer.on_visible_output_tokens(uuid, Some(2), None);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let tokens = collection.records[0].1.tokens;
        assert_eq!(tokens.output_token_ids_count, Some(5));
        assert_eq!(tokens.output, Some(2));
        assert_eq!(tokens.output_sequence_length(), Some(2));
    }

    // A single SSE chunk can carry text worth several tokenizer tokens,
    // but the arrival path emits one `on_classified_token` event per chunk
    // (arrival timing is chunk-granular, not token-granular). The visible
    // output/reasoning count must come from the tokenizer-derived override
    // when present, not from the chunk-count fallback, so it is not
    // undercounted relative to Python's tokenizer-over-reconstructed-text
    // definition.
    #[test]
    fn visible_output_tokens_override_replaces_undercounted_chunk_total() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(21);
        observer.on_arrival(uuid, 0, 8, 10);
        observer.on_admit(uuid, 1000000, 0);
        // One SSE chunk whose text is "hello world foo" (3 tokenizer tokens),
        // but arrival timing only ever sees one chunk-granular classified event.
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Output);
        clock.advance_to(25_000_000);
        // The reconstructed-text tokenizer count crosses the seam independently
        // of the chunk-count arrival events above.
        observer.on_visible_output_tokens(uuid, Some(3), None);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let tokens = collection.records[0].1.tokens;
        // Chunk-count would undercount this at 1; the tokenizer-derived
        // override must be authoritative for the visible OSL.
        assert_eq!(tokens.output, Some(3));
        // Arrival timing is untouched: still one recorded arrival event.
        assert_eq!(collection.records[0].1.token_frame_count, 1);
    }

    // Without a tokenizer-derived override, a classified-token frame is not an
    // honest token count -- it hardcodes one token per chunk regardless of how
    // much text that chunk actually carried (`on_classified_token`) -- so it
    // must not stand in for the absent tokenizer channel. Absent stays absent,
    // matching Python's client-tokenization path (which has no such fallback
    // and reports `None` for empty text).
    #[test]
    fn visible_output_tokens_stays_absent_without_an_honest_count() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(22);
        observer.on_arrival(uuid, 0, 8, 10);
        observer.on_admit(uuid, 1000000, 0);
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Output);
        observer.on_classified_token(uuid, 20000000, ObservedTokenKind::Output);
        clock.advance_to(25_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.output, None);
    }

    // `on_output_tokens` carries a transport-real per-frame count (e.g. echoed
    // raw `token_ids`), so a trace built entirely from that path remains an
    // honest fallback when the tokenizer channel never reports.
    #[test]
    fn visible_output_tokens_falls_back_to_an_honest_frame_count() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(24);
        observer.on_arrival(uuid, 0, 8, 10);
        observer.on_admit(uuid, 1000000, 0);
        observer.on_output_tokens(uuid, 10000000, 4);
        observer.on_output_tokens(uuid, 20000000, 3);
        clock.advance_to(25_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.output, Some(7));
    }

    // Same as `visible_output_tokens_stays_absent_without_an_honest_count`,
    // reasoning channel: a classified-token frame is not an honest count, so
    // it must not stand in for the absent tokenizer channel. Matches Python's
    // client-tokenization path (no such fallback, reports `None` for empty
    // text).
    #[test]
    fn visible_reasoning_tokens_stays_absent_without_an_honest_count() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(23);
        observer.on_arrival(uuid, 0, 8, 10);
        observer.on_admit(uuid, 1000000, 0);
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Reasoning);
        observer.on_classified_token(uuid, 20000000, ObservedTokenKind::Reasoning);
        clock.advance_to(25_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.reasoning, None);
    }

    // An absent token-ID echo must stay absent rather than becoming a zero.
    #[test]
    fn absent_output_token_ids_count_stays_absent() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(8);
        observer.on_arrival(uuid, 0, 8, 2);
        observer.on_admit(uuid, 1000000, 0);
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Output);
        observer.on_usage(
            uuid,
            ObservedUsage {
                completion_tokens: Some(1),
                ..ObservedUsage::default()
            },
        );
        clock.advance_to(25_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        assert_eq!(collection.records[0].1.tokens.output_token_ids_count, None);
    }

    // Each observed field resolves repeats by its declared rule.
    #[test]
    fn repeated_observations_resolve_by_their_declared_reconciliation_rule() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(300);
        observer.on_arrival(uuid, 0, 4, 2);

        // first-write-wins: the first admission is the admission.
        observer.on_admit(uuid, 1_000_000, 0);
        observer.on_admit(uuid, 9_000_000, 0);

        // present-wins: an all-absent second usage must not clear the first.
        observer.on_usage(
            uuid,
            ObservedUsage {
                prompt_tokens: Some(11),
                completion_tokens: Some(7),
                ..ObservedUsage::default()
            },
        );
        observer.on_usage(uuid, ObservedUsage::default());

        // last-write-wins: a fallback revises the route.
        observer.on_transport_route(
            uuid,
            ObservedTransportRoute {
                actual_route: TransportRoute::Websocket,
                fallback_reason: None,
            },
        );
        observer.on_transport_route(
            uuid,
            ObservedTransportRoute {
                actual_route: TransportRoute::HttpSse,
                fallback_reason: Some(TransportFallbackReason::UnsupportedUpgrade),
            },
        );

        // field-wise present-wins: a later report adds facts, never clears them.
        observer.on_endpoint_metrics(
            uuid,
            ObservedEndpointMetrics {
                num_images: Some(3),
                ..ObservedEndpointMetrics::default()
            },
        );
        observer.on_endpoint_metrics(
            uuid,
            ObservedEndpointMetrics {
                tool_call_count: Some(2),
                ..ObservedEndpointMetrics::default()
            },
        );

        // first-write-wins: the first terminal is the terminal.
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        observer.on_terminal(uuid, ReplayTerminalStatus::Failed);

        let record = observer.snapshot_record(uuid, 0).expect("record");
        // `dispatch_start_ns` surfaces as the record's start; the first admit wins.
        assert_eq!(record.start_ns, 1_000_000);
        assert_eq!(record.usage.prompt_tokens, Some(11));
        assert_eq!(record.usage.completion_tokens, Some(7));
        assert_eq!(
            record.transport.actual_route,
            Some(TransportRoute::HttpSse),
            "the later route supersedes"
        );
        assert_eq!(record.num_images, Some(3), "the earlier fact survives");
        assert_eq!(record.tool_call_count, Some(2), "the later fact is added");
        assert!(
            !record.errored,
            "the first terminal wins over the later Failed"
        );
    }

    // Text response: three output-token frames at known timestamps.
    #[test]
    fn trace_fixture_text_response_ttft_ttst_icl_match_analytic_values() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(200);

        observer.on_arrival(uuid, 0, 10, 5);
        observer.on_admit(uuid, 1000000, 0);
        // Three text output frames at 10ms, 20ms, 35ms after arrival.
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Output);
        observer.on_classified_token(uuid, 20000000, ObservedTokenKind::Output);
        observer.on_classified_token(uuid, 35000000, ObservedTokenKind::Output);
        clock.advance_to(50_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let record = &collection.records[0].1;

        // TTFT: first token emission at 10ms.
        assert_eq!(record.first_token_ns, Some(10_000_000));
        // TTST: second-first delta = 20ms - 10ms = 10ms.
        assert_eq!(record.second_token_ns, Some(20_000_000));
        // TTFO matches TTFT for text responses.
        assert_eq!(record.first_output_token_ns, Some(10_000_000));
        // ICL gaps: [20-10=10ms, 35-20=15ms].
        assert_eq!(record.gaps_ns, [10_000_000, 15_000_000]);
        // Three content frames from the trace.
        assert_eq!(record.token_frame_count, 3);
        assert_eq!(record.last_token_ns, Some(35_000_000));
    }

    // A deduplicated Responses done placeholder is a zero-token
    // content frame — the oracle keeps it in content_responses, so TTST/ICL
    // see its arrival while output-token sums and TTFO do not.
    #[test]
    fn empty_content_frame_extends_ttst_and_icl_without_tokens() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(202);

        observer.on_arrival(uuid, 0, 10, 5);
        observer.on_admit(uuid, 1000000, 0);
        // One real delta at 10ms; the deduplicated done placeholder at 35ms.
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Output);
        observer.on_empty_content_frame(uuid, 35000000);
        clock.advance_to(50_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let record = &collection.records[0].1;

        assert_eq!(record.first_token_ns, Some(10_000_000));
        // TTST is the done placeholder's arrival.
        assert_eq!(record.second_token_ns, Some(35_000_000));
        // ICL walks the delta→done gap.
        assert_eq!(record.gaps_ns, [25_000_000]);
        // The placeholder counts as a content frame (oracle content_responses
        // geometry) but carries no tokens: TTFO stays on the real delta.
        assert_eq!(record.token_frame_count, 2);
        assert_eq!(record.first_output_token_ns, Some(10_000_000));
        assert_eq!(record.last_token_ns, Some(35_000_000));
    }

    // The oracle's ITL divisor returns the whole OSL when the FIRST content
    // response is an explicit empty chunk (`--allow-empty-content`). The
    // observer latches that fact from the first zero-token content frame; a
    // later empty frame (the Responses done placeholder) must not set it.
    #[test]
    fn first_empty_content_frame_marks_explicit_empty_first_chunk() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let first_empty = Uuid::from_u128(204);
        let later_empty = Uuid::from_u128(205);
        for uuid in [first_empty, later_empty] {
            observer.on_arrival(uuid, 0, 10, 5);
            observer.on_admit(uuid, 1_000_000, 0);
        }
        // Explicit empty first chunk, then a real delta.
        observer.on_empty_content_frame(first_empty, 5_000_000);
        observer.on_classified_token(first_empty, 10_000_000, ObservedTokenKind::Output);
        // A real delta first, then a deduplicated done placeholder.
        observer.on_classified_token(later_empty, 10_000_000, ObservedTokenKind::Output);
        observer.on_empty_content_frame(later_empty, 35_000_000);
        // The adaptive scalar input carries the same latch, so the adaptive
        // ITL divisor sees the explicit empty first chunk before terminal
        // reconciliation releases the identity lookup.
        assert!(
            observer
                .request_scalars(first_empty)
                .unwrap()
                .first_content_chunk_explicit_empty
        );
        assert!(
            !observer
                .request_scalars(later_empty)
                .unwrap()
                .first_content_chunk_explicit_empty
        );
        clock.advance_to(50_000_000);
        observer.on_terminal(first_empty, ReplayTerminalStatus::Completed);
        observer.on_terminal(later_empty, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let by_uuid = |uuid| {
            collection
                .records
                .iter()
                .find(|(recorded, _)| *recorded == uuid)
                .map(|(_, record)| record)
                .unwrap()
        };
        assert!(
            by_uuid(first_empty)
                .tokens
                .first_content_chunk_explicit_empty
        );
        assert!(
            !by_uuid(later_empty)
                .tokens
                .first_content_chunk_explicit_empty
        );
    }

    // A mixed reasoning+content transition chunk is the first
    // output-content frame — the oracle's TTFO qualifies on non-empty content
    // regardless of reasoning, so the frame registers on the output channel.
    #[test]
    fn mixed_reasoning_content_frame_qualifies_for_first_output_token() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(203);

        observer.on_arrival(uuid, 0, 10, 5);
        observer.on_admit(uuid, 1000000, 0);
        // Reasoning-only at 10ms, the transition chunk at 20ms, then a
        // content-only chunk at 35ms.
        observer.on_classified_token(uuid, 10000000, ObservedTokenKind::Reasoning);
        observer.on_classified_token(uuid, 20000000, ObservedTokenKind::Mixed);
        observer.on_classified_token(uuid, 35000000, ObservedTokenKind::Output);
        clock.advance_to(50_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let record = &collection.records[0].1;

        assert_eq!(record.first_token_ns, Some(10_000_000));
        // TTFO is the transition chunk, not the following content-only chunk.
        assert_eq!(record.first_output_token_ns, Some(20_000_000));
        assert_eq!(record.last_token_ns, Some(35_000_000));
    }

    // Token-ID response: one frame carrying 3 tokens, no gaps.
    #[test]
    fn trace_fixture_token_id_response_single_chunk_icl_is_empty() {
        let clock = Rc::new(SimClock::new());
        let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
        let uuid = Uuid::from_u128(201);

        observer.on_arrival(uuid, 0, 10, 5);
        observer.on_admit(uuid, 1000000, 0);
        // One token-ID chunk at 15ms carrying 3 tokens.
        observer.on_output_tokens(uuid, 15_000_000, 3);
        clock.advance_to(30_000_000);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);

        let collection = observer.finish_with_records();
        let record = &collection.records[0].1;

        // TTFT: first token emission at 15ms.
        assert_eq!(record.first_token_ns, Some(15_000_000));
        // TTST: absent — only one frame.
        assert_eq!(record.second_token_ns, None);
        // TTFO matches TTFT.
        assert_eq!(record.first_output_token_ns, Some(15_000_000));
        // ICL gaps: empty — one frame yields no gaps.
        assert_eq!(record.gaps_ns, Vec::<i64>::new());
        // One frame per chunk, not per token.
        assert_eq!(record.token_frame_count, 1);
        // Trace output_tokens: 3 tokens in one frame.
        assert_eq!(record.tokens.output, Some(3));
    }

    #[test]
    fn record_response_rebases_rich_trace_to_run_origin() {
        use aiperf_core::model::exchange::measure::TraceData;

        let clock = Rc::new(SimClock::new());
        let origin_ns = 1_000_000_000;
        let observer = NativeMetricsObserver::new(clock, origin_ns, MetricsConfig::default());
        let uuid = Uuid::from_u128(77);
        observer.on_arrival(uuid, 0, 1, 1);
        observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
        observer.record_response(
            uuid,
            NativeResponseMetadata {
                start_ns: Some(origin_ns + 5_000_000),
                end_ns: Some(origin_ns + 25_000_000),
                trace_data: Some(Box::new(RichTraceData {
                    trace: TraceData {
                        request_send_start_ns: Some(origin_ns + 5_000_000),
                        request_send_end_ns: Some(origin_ns + 7_000_000),
                        response_receive_start_ns: Some(origin_ns + 10_000_000),
                        response_receive_end_ns: Some(origin_ns + 25_000_000),
                        request_chunks: vec![
                            (origin_ns + 5_500_000, 128),
                            (origin_ns + 6_500_000, 256),
                        ],
                        response_chunks: vec![(origin_ns + 12_000_000, 64)],
                        request_chunks_count: 2,
                        response_chunks_count: 1,
                        ..TraceData::default()
                    },
                    request_headers: None,
                    response_headers: None,
                })),
                ..NativeResponseMetadata::default()
            },
        );

        let collection = observer.finish_with_records();
        assert_eq!(collection.records.len(), 1);
        let rich = collection.records[0]
            .1
            .trace_data
            .as_ref()
            .expect("rich trace retained");
        // Raw-clock values must be rebased to run-origin-relative, including
        // the chunk vectors; a missed rebase would surface raw clock-ns here.
        assert_eq!(rich.trace.request_send_start_ns, Some(5_000_000));
        assert_eq!(rich.trace.request_send_end_ns, Some(7_000_000));
        assert_eq!(rich.trace.response_receive_start_ns, Some(10_000_000));
        assert_eq!(rich.trace.response_receive_end_ns, Some(25_000_000));
        assert_eq!(
            rich.trace.request_chunks,
            vec![(5_500_000, 128), (6_500_000, 256)]
        );
        assert_eq!(rich.trace.response_chunks, vec![(12_000_000, 64)]);
    }
}
