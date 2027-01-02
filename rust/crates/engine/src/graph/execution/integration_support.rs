// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual graph worker and report ownership for native integration proofs.

use std::cell::{Cell, Ref, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::model::metrics::Phase;
use aiperf_core::segment_store::SegmentStore;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use aiperf_workloads::adaptive::SlotPool;
use aiperf_workloads::graph::cache_bust::GraphCacheBust;
use aiperf_workloads::graph::errors::TraceError;
use aiperf_workloads::graph::events::{
    ChannelRunnerGraphExecutionEventSink, GraphExecutionEvent, GraphExecutionEventSink,
    GraphReportSessionSequence, ObservedRunnerGraphPlacement,
};
use aiperf_workloads::graph::materialize::SegmentItemsMaterializer;
use aiperf_workloads::graph::policy::NodeDispatchPolicy;
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::graph::request_identity;
use aiperf_workloads::graph::tools::TraceProgramDriverFactory;
use aiperf_workloads::timing::replay_idle::PhaseReplayTimers;
use {
    aiperf_workloads::graph::execution::TraceCancellation,
    aiperf_workloads::graph::execution::TraceCompletion,
    aiperf_workloads::graph::execution::TraceFinalization,
    aiperf_workloads::graph::execution::TracePlacement,
};

use crate::graph::execution::{GraphEndpointRuntime, GraphWorkerBackend};

/// Supplied owners for worker proofs without selected-output capture.
pub struct GraphWorkerProbeParts {
    /// The exact worker clock, retaining its real/virtual classification.
    pub clock: Rc<dyn Clock>,
    /// The already-prepared native endpoint runtime.
    pub endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    /// The materializer bound to the retained source arena.
    pub materializer: Rc<SegmentItemsMaterializer>,
    /// The original immutable source arena.
    pub segments: Arc<dyn SegmentStore>,
    /// The authored replay identity, when one is required.
    pub replay_run_identity: Option<ReplayRunIdentity>,
    /// The actual native record observer retained by every trace sink.
    pub observer: Rc<NativeMetricsObserver>,
    /// The request observer, including any authored observer tee.
    pub request_observer: Rc<dyn RequestObserver>,
    /// Optional idle observations retained alongside request observations.
    pub idle_observer: Option<Rc<dyn RequestObserver>>,
    /// The measured phase.
    pub phase: Phase,
    /// The actual worker identity.
    pub worker_id: usize,
    /// The worker's model, independently of endpoint preparation metadata.
    pub model: String,
    /// The fallback output-token limit.
    pub default_max_tokens: usize,
    /// Whether a public authored graph binds that fallback into the request
    /// body's generation slot.
    pub bind_default_output_tokens: bool,
    /// The same run origin used by request observations.
    pub run_origin_ns: i64,
    /// Whether the native worker retains raw evidence.
    pub raw_enabled: bool,
    /// The actual event publication owner.
    pub events: Arc<dyn GraphExecutionEventSink>,
    /// Optional node admission and cancellation policies.
    pub node_policy: Option<Rc<dyn NodeDispatchPolicy>>,
    /// The authored node failure discipline.
    pub on_failure: OnFailure,
    /// Optional original cache-bust configuration used by native dispatch.
    pub cache_bust: Option<GraphCacheBustProbe>,
    /// Whether recorded delays are ignored.
    pub ignore_trace_delays: bool,
    /// Whether node offsets anchor to the profiling origin.
    pub absolute_start_offsets: bool,
    /// The recorded fixed schedule driving this trace, if any.
    pub recorded_schedule: aiperf_workloads::graph::executor::RecordedSchedule,
    /// The actual phase timer domain, when one is installed.
    pub phase_replay_timers: Option<Rc<PhaseReplayTimers>>,
    /// Optional per-tree idle cap.
    pub trace_idle_gap_cap_seconds: Option<f64>,
    /// The actual trace driver factory.
    pub trace_driver: Arc<dyn TraceProgramDriverFactory>,
    /// Optional shared prefill permits.
    pub prefill_slots: Option<Rc<SlotPool>>,
    /// The authored playback evidence directory.
    pub playback_output: Option<PathBuf>,
    /// The worker's resolved overflow classification policy.
    pub context_overflow_substrings: Arc<[String]>,
}

/// Retains the exact cache-bust configuration later installed on the worker.
pub struct GraphCacheBustProbe(GraphCacheBust);

impl GraphCacheBustProbe {
    /// Constructs the production configuration from the supplied authored values.
    pub fn new(
        benchmark_id: String,
        target: aiperf_workloads::input::graph_input::CacheBustTarget,
        prefix_hex_digits: usize,
    ) -> Self {
        Self(GraphCacheBust {
            benchmark_id,
            target,
            prefix_hex_digits,
            media_uuids: false,
        })
    }

    /// Derives a marker from the same configuration consumed by native dispatch.
    pub fn marker(&self, trace_id: &str) -> Option<String> {
        self.0.marker(trace_id)
    }
}

/// Publishes through the production graph channel sink without substituting event handling.
pub fn channel_event_sink_for_probe(
    sender: tokio::sync::mpsc::UnboundedSender<GraphExecutionEvent>,
) -> Arc<dyn GraphExecutionEventSink> {
    Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender))
}

/// Observes node admission through the production issue-event emitter.
pub fn node_issue_observer_for_probe(
    events: Arc<dyn GraphExecutionEventSink>,
    worker_id: usize,
) -> Arc<dyn aiperf_workloads::graph::policy::GraphNodeIssueObserver> {
    Arc::new(super::GraphNodeIssueEventEmitter { events, worker_id })
}

/// Retains the actual worker, including its active traces and pending report owners.
#[derive(Clone)]
pub struct GraphWorkerProbe(Rc<GraphWorkerBackend>);

impl GraphWorkerProbe {
    /// Installs supplied owners and initializes only empty worker-local runtime state.
    pub fn new(parts: GraphWorkerProbeParts) -> Self {
        Self(Rc::new(GraphWorkerBackend {
            request_identity_scope: request_identity::worker_scope(0, 0, 0),
            clock: parts.clock,
            endpoint_runtime: parts.endpoint_runtime,
            materializer: parts.materializer,
            segments: parts.segments,
            catalog: None,
            catalog_view: RefCell::new(None),
            replay_run_identity: parts.replay_run_identity,
            observer: parts.observer,
            request_observer: parts.request_observer,
            idle_observer: parts.idle_observer,
            pending_reports: RefCell::new(HashMap::new()),
            phase: parts.phase,
            worker_id: parts.worker_id,
            model: parts.model,
            default_max_tokens: parts.default_max_tokens,
            bind_default_output_tokens: parts.bind_default_output_tokens,
            system_message: None,
            run_origin_ns: parts.run_origin_ns,
            raw_enabled: parts.raw_enabled,
            events: parts.events,
            node_policy: parts.node_policy,
            on_failure: parts.on_failure,
            cache_bust: parts.cache_bust.map(|bust| bust.0),
            ignore_trace_delays: parts.ignore_trace_delays,
            absolute_start_offsets: parts.absolute_start_offsets,
            recorded_schedule: parts.recorded_schedule,
            // The probe carries no source format, like every other hand-built
            // worker; the static-graph supplement is never emitted for it.
            trace_format: String::new(),
            phase_replay_timers: parts.phase_replay_timers,
            trace_idle_gap_cap_seconds: parts.trace_idle_gap_cap_seconds,
            trace_driver: parts.trace_driver,
            prefill_slots: parts.prefill_slots,
            dag_think_rng_root: aiperf_core::rng::RngRoot::new(None),
            next_session: Cell::new(0),
            next_execution: Cell::new(0),
            cancelled: Cell::new(false),
            truncated: Cell::new(false),
            active: RefCell::new(HashMap::new()),
            playback_output: parts.playback_output,
            context_overflow_substrings: parts.context_overflow_substrings,
            selected_outputs: None,
            selected_shards: None,
        }))
    }

    /// Wraps the actual worker in the production report-observing placement owner.
    pub fn observed_placement(
        &self,
        events: Arc<dyn GraphExecutionEventSink>,
        requires_node_records: bool,
        report_sessions: Option<GraphReportSessionSequence>,
    ) -> Rc<dyn TracePlacement> {
        Rc::new(ObservedRunnerGraphPlacement::new(
            self.0.clone(),
            events,
            requires_node_records,
            report_sessions,
        ))
    }

    /// Returns the original worker execution future without polling it.
    pub fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<TraceCancellation>,
    ) -> impl Future<Output = Result<TraceCompletion, TraceError>> + '_ {
        self.0.execute_trace(program, cancellation)
    }

    /// Returns the original worker report-finalization future without polling it.
    pub fn finish_trace_reports<'a>(
        &'a self,
        trace_id: &'a str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> impl Future<Output = TraceFinalization> + 'a {
        self.0.finish_trace_reports(trace_id, execution)
    }

    /// Retains the same active graph sink inspected by native playback producers.
    pub fn active_graph_sink(&self) -> Option<GraphSinkProbe> {
        self.0
            .active
            .borrow()
            .values()
            .find_map(|active| match active {
                super::ActiveGraphTrace::Graph { sink, .. } => Some(GraphSinkProbe(sink.clone())),
                super::ActiveGraphTrace::Driver { .. } => None,
            })
    }

    /// Reads actual worker execution custody.
    pub fn active_trace_count(&self) -> usize {
        self.0.active.borrow().len()
    }

    /// Reads actual trace report custody independently of execution custody.
    pub fn pending_trace_count(&self) -> usize {
        self.0.pending_reports.borrow().len()
    }

    /// Reads a retained trace sink's real pending-report count.
    pub fn pending_report_count(&self, trace_id: &str) -> Option<usize> {
        self.0
            .pending_reports
            .borrow()
            .get(trace_id)
            .map(|pending| pending.sink.reports.backlog().pending_reports)
    }

    /// Records the original worker-scope memory census into the supplied tracker.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        self.0.record_worker_scope_memory(tracker);
    }
}

pub use crate::graph::execution::SelectedShardHandoff;

/// Replace only the original dispatch's transport, retaining all materialization authority.
pub fn replace_dispatch_transport_for_probe(
    dispatch: &mut super::GraphEndpointDispatch,
    transport: Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>,
) {
    dispatch.transport = transport;
}

/// Caller-supplied owners and policy for one original graph sink.
pub struct GraphSinkProbeParts {
    /// Original execution clock and its virtual classification.
    pub clock: Rc<dyn Clock>,
    /// Original prepared endpoint runtime.
    pub endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    /// Original trace identity.
    pub trace_id: String,
    /// Original immutable source arena.
    pub segments: Arc<dyn SegmentStore>,
    /// Actual native record observer.
    pub observer: Rc<NativeMetricsObserver>,
    /// Actual request-observer delegate.
    pub request_observer: Rc<dyn RequestObserver>,
    /// Optional original idle observer.
    pub idle_observer: Option<Rc<dyn RequestObserver>>,
    /// Original metrics phase.
    pub phase: Phase,
    /// Original worker identity.
    pub worker_id: usize,
    /// Original source session ordinal.
    pub session_num: u64,
    /// Original report session ordinal.
    pub report_session_num: u64,
    /// Original effective model.
    pub model: String,
    /// Original output-token fallback.
    pub default_max_tokens: usize,
    /// Original public authored dataset-fallback body binding.
    pub bind_default_output_tokens: bool,
    /// Original transport timeline origin.
    pub run_origin_ns: i64,
    /// Original raw-evidence retention flag.
    pub raw_enabled: bool,
    /// Actual selected-output processor, when authorized.
    pub selected_outputs: Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    /// Original graph event publisher.
    pub events: Arc<dyn GraphExecutionEventSink>,
    /// Original per-trace cache-bust marker.
    pub cache_bust_marker: Option<String>,
    /// Original cache-bust target.
    pub cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget,
    /// Original context-overflow classification inputs.
    pub context_overflow_substrings: Arc<[String]>,
}

/// Retains the original active sink independently of its worker execution future.
pub struct GraphSinkProbe(Rc<super::EngineGraphSink>);

impl GraphSinkProbe {
    /// Bind supplied owners and initialize only empty sink-local runtime state.
    pub fn new(parts: GraphSinkProbeParts) -> Self {
        Self(
            super::EngineGraphSink {
                request_ids: request_identity::NodeRequestIdentities::new(
                    request_identity::worker_scope(0, 0, 0),
                ),
                owner: RefCell::new(std::rc::Weak::new()),
                reports: super::report_tasks::GraphTraceReports::default(),
                idle_observer: parts.idle_observer,
                clock: parts.clock,
                endpoint_runtime: parts.endpoint_runtime,
                trace_id: parts.trace_id,
                request_identity: None,
                nodes: RefCell::new(HashMap::new()),
                reply_tokens: RefCell::new(HashMap::new()),
                prepared_metadata: RefCell::new(HashMap::new()),
                consumed_output_refusals: RefCell::new(HashMap::new()),
                envelope_specs: super::program_envelopes::EnvelopeSpecs::default(),
                prompt_variants: RefCell::new(Vec::new()),
                segments: parts.segments,
                observer: parts.observer,
                request_observer: parts.request_observer,
                phase: parts.phase,
                worker_id: parts.worker_id,
                session_num: parts.session_num,
                report_session_num: parts.report_session_num,
                model: parts.model,
                default_max_tokens: parts.default_max_tokens,
                bind_default_output_tokens: parts.bind_default_output_tokens,
                system_message: None,
                run_origin_ns: parts.run_origin_ns,
                raw_enabled: parts.raw_enabled,
                selected_outputs: parts.selected_outputs,
                terminal_nodes: RefCell::new(std::collections::HashSet::new()),
                failed_nodes: RefCell::new(std::collections::HashSet::new()),
                branch_roster: HashMap::new(),
                branch_outcomes: RefCell::new(HashMap::new()),
                branch_activated_nodes: RefCell::new(std::collections::HashSet::new()),
                branch_dispatched_nodes: RefCell::new(std::collections::HashSet::new()),
                suspended_joins: RefCell::new(std::collections::HashSet::new()),
                parents_suspended: Cell::new(0),
                parents_resumed: Cell::new(0),
                graphs_admitted: Cell::new(0),
                graphs_completed_to_end: Cell::new(0),
                events: parts.events,
                cache_bust_marker: parts.cache_bust_marker,
                cache_bust_target: parts.cache_bust_target,
                cache_bust_media_uuids: false,
                arrivals: Cell::new(0),
                terminal_records: Cell::new(0),
                profiling_records: Cell::new(0),
                tool_dispatcher: RefCell::new(None),
                replay_calls: Rc::new(RefCell::new(Vec::new())),
                replay_tools: Rc::new(RefCell::new(Vec::new())),
                replay_warmup: RefCell::new(None),
                replay_warmup_ordinal: Cell::new(None),
                prefix_cache_blocks: RefCell::new(
                    aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator::new(),
                ),
                playback_capture: RefCell::new(None),
                playback_capture_failure: Cell::new(None),
                context_overflow_substrings: parts.context_overflow_substrings,
            }
            .into_owned(),
        )
    }

    /// Clone the original immutable source arena handle.
    pub fn segments(&self) -> Arc<dyn SegmentStore> {
        self.0.segments.clone()
    }

    /// Return the actual sink at its production graph-executor boundary.
    pub fn sink(
        &self,
    ) -> Rc<
        dyn aiperf_workloads::graph::sink::GraphSink<
                aiperf_core::model::exchange::wire::OpenAiChatMessage,
            >,
    > {
        self.0.clone()
    }

    /// Install the supplied stage on the original sink.
    pub fn configure_stage(
        &self,
        plan: &aiperf_core::model::graph::model::GraphTracePlan,
        dispatcher: Option<Rc<dyn aiperf_workloads::graph::tools::ToolDispatcher>>,
    ) {
        self.0.configure_stage(plan, dispatcher);
    }

    /// Attach the original playback producer using the supplied budget.
    pub fn attach_playback_capture(
        &self,
        budget: aiperf_results::playback::capture::CaptureBudget,
    ) -> anyhow::Result<()> {
        *self.0.playback_capture.borrow_mut() = Some(
            super::playback_capture::RecordedReplayPlaybackCapture::attach_and_start(
                self.0.clock.clone(),
                budget,
            )?,
        );
        Ok(())
    }

    /// Read the original optional playback-artifact failure latch.
    pub fn playback_capture_failure(
        &self,
    ) -> Option<aiperf_results::playback::bundle::PlaybackArtifactFailure> {
        self.0.playback_capture_failure.get()
    }

    /// Join the original sink's accepted operation tasks.
    pub async fn finish_operations(&self) {
        self.0.reports.finish_operations().await;
    }

    /// Seal the original sink's physical report owner.
    pub async fn seal_reports(
        &self,
    ) -> Result<(), aiperf_core::request_execution::dispatch::RequestReportError> {
        self.0.reports.seal_reports().await
    }

    /// Borrows the actual playback producer without copying its reservation state.
    pub fn playback_capture(&self) -> Option<GraphPlaybackCaptureProbe<'_>> {
        Ref::filter_map(self.0.playback_capture.borrow(), |capture| capture.as_ref())
            .ok()
            .map(GraphPlaybackCaptureProbe)
    }
}

/// Holds the original producer's immutable borrow while its cursor is observed.
pub struct GraphPlaybackCaptureProbe<'a>(
    Ref<'a, super::playback_capture::RecordedReplayPlaybackCapture>,
);

impl GraphPlaybackCaptureProbe<'_> {
    /// Reads the actual reserved model ordinal and causal parent identifier.
    pub fn model_terminal_cursor(&self) -> (u64, &str) {
        self.0.model_terminal_cursor()
    }
}
