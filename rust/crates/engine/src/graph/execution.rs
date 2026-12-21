// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runner-owned HTTP execution for complete graph traces.
//!
//! Each worker owns its clock, transport, materializer, observer, and node policies.

mod current_media;
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;
pub mod memory;
mod node_task;
pub mod operation;
mod playback_capture;
mod program_envelopes;
pub mod report_tasks;
mod terminal_capture;

/// Assistant-text selection for one endpoint's graph successor replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphReplayTextPolicy {
    /// Preserve the endpoint's original flat projection, including reasoning
    /// and tool-call text in arrival order, unless a Responses terminal event
    /// explicitly selects the oracle's plain-text fallback.
    Flat,
    /// OpenAI chat completions: answer across the whole reply, then reasoning
    /// only when the whole reply has no answer.
    AnswerElseReasoning,
}

/// Project a completed turn into the assistant text inherited by graph successors.
///
/// OpenAI chat uses the normalized whole-reply split so a non-empty answer
/// suppresses reasoning regardless of chunk arrival order. Every other dialect
/// retains its original flat projection (including Anthropic thinking and
/// tool-call text), except a Responses stream-end failure event that explicitly
/// selects the same plain-text fallback. Missing normalized splits retain flat text.
pub(crate) fn completed_graph_reply(
    outcome: aiperf_core::model::exchange::measure::TurnDispatchOutcome,
    policy: GraphReplayTextPolicy,
) -> GraphReply<OpenAiChatMessage> {
    let aiperf_core::model::exchange::measure::TurnDispatchOutcome {
        response_text,
        model_response,
        ..
    } = outcome;
    let replay_text = if policy == GraphReplayTextPolicy::AnswerElseReasoning
        || model_response.responses_plain_text_fallback
    {
        match model_response.content {
            Some(answer) if !answer.is_empty() => answer,
            _ => match model_response.reasoning {
                Some(reasoning) if !reasoning.is_empty() => reasoning,
                _ => response_text,
            },
        }
    } else {
        response_text
    };
    GraphReply::from_text(replay_text)
}

use aiperf_core::endpoints::models::Turn;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use crate::graph::phase_runtime::run_graph_phases;
use crate::request::http_execution::HTTP_GRAPH_TRANSPORT_LABEL;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::config::model::workload_kind::format_honours_absolute_start_offsets;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
#[cfg(test)]
use aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata;
use aiperf_workloads::adaptive::SlotPool;
use aiperf_workloads::graph::cache_bust::GraphCacheBust;
#[cfg(any(test, feature = "streaming"))]
use aiperf_workloads::graph::cache_bust::prepend_cache_bust_marker;
#[cfg(test)]
use aiperf_workloads::graph::events::{
    ChannelRunnerGraphExecutionEventSink, GraphReportSessionSequence, ObservedRunnerGraphPlacement,
};
use aiperf_workloads::graph::events::{
    GraphExecutionEvent, GraphExecutionEventSink, GraphNodeFinished, GraphNodeIssueAssociation,
};
use aiperf_workloads::graph::request_identity;
use aiperf_workloads::graph::tstar::TStarWindow;
use {
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
    aiperf_results::metrics::observer::NativeMetricsObserver,
};

use crate::graph::placement::threads::ThreadPerCoreTracePlacement;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::input::{
    GraphInputBundle, INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA, LIVE_REPLIES_REQUIRED_METADATA,
};
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_core::segment_store::catalog::SegmentCatalog;
use aiperf_results::playback::bundle::PlaybackArtifactFailure;
use aiperf_workloads::graph::executor::{ExecutorFlags, RecordedSchedule};
use aiperf_workloads::graph::reducers::ChanVal;
use aiperf_workloads::graph::workload::GraphWorkloadReport;
use aiperf_workloads::timing::PhaseStats;
use anyhow::{Context, Result, anyhow, ensure};
use async_trait::async_trait;
use bytes::Bytes;
use futures::FutureExt;
use futures::future::{AbortHandle, Abortable};
use serde::Deserialize;
use serde_json::{Map, Value};
#[cfg(test)]
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use {
    aiperf_core::endpoints::EndpointDescriptor, aiperf_core::endpoints::EndpointRegistry,
    aiperf_core::endpoints::Modality, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::PreparedRequest, aiperf_core::endpoints::RawCapturePolicy,
};
use {
    aiperf_core::endpoints::registry::GraphInputConsumption,
    aiperf_core::endpoints::registry::MessageProgramPolicy,
};
use {
    aiperf_core::model::distributed::ModuloWorkerGroupPartition,
    aiperf_core::model::distributed::WorkerGroupPartition,
};
use {
    aiperf_core::model::graph::model::AGENT_DEPENDENCIES_METADATA_KEY,
    aiperf_core::model::graph::model::AGENT_RECORD_METADATA_KEY,
    aiperf_core::model::graph::model::GraphRecord,
    aiperf_core::model::graph::model::GraphTracePlan,
    aiperf_core::model::graph::model::GraphTraceProgram, aiperf_core::model::graph::model::LlmNode,
    aiperf_core::model::graph::model::TOKEN_IDS_HANDLE_METADATA_KEY,
};
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::ModelEndpoint,
    aiperf_core::model::metrics::Phase,
};
use {
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::PreparedEndpointBinding,
    aiperf_core::request_execution::dispatch::PreparedGrpcDispatch,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::Request,
};
use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
    aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
    aiperf_core::request_execution::dispatch::ReportDemand,
    aiperf_core::request_execution::dispatch::RequestReportError,
    aiperf_core::request_execution::dispatch::RequestTokenCounts,
};
use {
    aiperf_core::request_execution::measure::complete_request_report,
    aiperf_core::request_execution::measure::freeze_request_report,
    aiperf_core::request_execution::measure::reconcile_failed_request_report,
};
use {aiperf_core::rng::RngRoot, aiperf_core::rng::namespace};
use {
    aiperf_core::segment_store::layered::LayeredSegmentBuilder,
    aiperf_core::segment_store::layered::LayeredSegmentStore,
};
use {
    aiperf_core::segment_store::segment::ContentMetadata,
    aiperf_core::segment_store::segment::SegmentStore,
};
use {
    aiperf_workloads::graph::driver::TraceAgentInvocationContext,
    aiperf_workloads::graph::driver::TraceDriverContext,
    aiperf_workloads::graph::driver::TraceDriverError,
    aiperf_workloads::graph::driver::TraceIdentity,
    aiperf_workloads::graph::driver::TraceStageDirective,
    aiperf_workloads::graph::driver::TraceStageResult,
    aiperf_workloads::graph::driver::WorkerIdentity,
};
use {
    aiperf_workloads::graph::errors::ToolEnvironmentStage,
    aiperf_workloads::graph::errors::TraceError,
};
use {
    aiperf_workloads::graph::execution::LocalGraphTraceExecutionBackend,
    aiperf_workloads::graph::execution::TraceCompletion,
    aiperf_workloads::graph::execution::TracePlacement,
};
use {
    aiperf_workloads::graph::materialize::CurrentTurnBodyKey,
    aiperf_workloads::graph::materialize::CurrentTurnMediaKey,
    aiperf_workloads::graph::materialize::CurrentTurnMessages,
    aiperf_workloads::graph::materialize::GraphPrompt,
    aiperf_workloads::graph::materialize::GraphPromptVariant,
    aiperf_workloads::graph::materialize::PreparedCurrentBody,
    aiperf_workloads::graph::materialize::SegmentItemsMaterializer,
    aiperf_workloads::graph::materialize::SystemInjection,
};
use {
    aiperf_workloads::graph::placement::GraphPlacementError,
    aiperf_workloads::graph::placement::LocalTracePlacement,
    aiperf_workloads::graph::placement::TracePlacementFactory,
};
use {
    aiperf_workloads::graph::policy::AbortTraceNodeFailurePolicy,
    aiperf_workloads::graph::policy::CompositeNodeDispatchPolicy,
    aiperf_workloads::graph::policy::DagChildStopConfig,
    aiperf_workloads::graph::policy::GraphCancellationConfig,
    aiperf_workloads::graph::policy::GraphNodeIssueObserver,
    aiperf_workloads::graph::policy::GraphPolicyError,
    aiperf_workloads::graph::policy::NodeDispatchInfo,
    aiperf_workloads::graph::policy::NodeDispatchPolicy,
    aiperf_workloads::graph::policy::NodeFailurePolicy,
    aiperf_workloads::graph::policy::NodePolicyChain,
    aiperf_workloads::graph::policy::NodePolicyChainInputs,
    aiperf_workloads::graph::policy::PrefillConcurrencyValidation,
    aiperf_workloads::graph::policy::ResilientNodeFailurePolicy,
    aiperf_workloads::graph::policy::build_node_policy_chain,
};
use {
    aiperf_workloads::graph::sink::GraphDispatchContext,
    aiperf_workloads::graph::sink::GraphDispatchOptions,
    aiperf_workloads::graph::sink::GraphNodeIssueObservation,
    aiperf_workloads::graph::sink::GraphReply, aiperf_workloads::graph::sink::GraphReplyStatus,
    aiperf_workloads::graph::sink::GraphSink, aiperf_workloads::graph::sink::TraceInstanceId,
    aiperf_workloads::graph::sink::TraceSubphase,
};
use {
    aiperf_workloads::graph::supplement::GraphPhaseSupplement,
    aiperf_workloads::graph::supplement::PlannedReplayTraceInstance,
    aiperf_workloads::graph::supplement::TraceTerminalSupplement,
};
use {
    aiperf_workloads::graph::supplement::TraceCallMeasurement,
    aiperf_workloads::graph::supplement::TraceToolMeasurement,
};
use {
    aiperf_workloads::graph::tools::RecordedToolEvidence,
    aiperf_workloads::graph::tools::ToolDispatcher,
    aiperf_workloads::graph::tools::execute_tool_node,
};
use {
    aiperf_workloads::graph::tools::TraceProgramDriver,
    aiperf_workloads::graph::tools::TraceProgramDriverFactory,
};

use crate::request::native_transport::NativeTransportExecution;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::model::graph::driver::TraceDriverSpec;
use aiperf_workloads::graph::driver::TraceDriverCapabilities;
use aiperf_workloads::graph::native_graph_evidence::GENERATION_METADATA_KEY;
use aiperf_workloads::graph::native_graph_plan::validate_native_graph_trace_plan;
use aiperf_workloads::scheduling::endpoint_plan::DEFAULT_ENDPOINT_PROFILE_ID;
use aiperf_workloads::scheduling::transactional::TransactionalRegistry;
use {
    aiperf_core::model::metrics::captured::CapturedHttpExchange,
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
};
use {
    aiperf_workloads::graph::tools::RecordedReplayTraceProgramDriverFactory,
    aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory,
};

/// Runtime-owned evidence retained after executing a pre-lowered graph bundle.
///
/// Records and replay supplements originate exclusively in the graph worker and
/// phase controller; this value does not reconstruct evidence from source input.
pub struct PreparedGraphBundleExecutionEvidence {
    /// Completed profiling model records in controller-defined record order.
    pub records: Vec<CapturedRecord>,
    record_trace_ids: BTreeMap<Uuid, String>,
    /// Phase accounting returned by the shared graph phase runtime.
    pub phases: Vec<PhaseStats>,
    /// Root-trace workload accounting returned by the shared graph phase runtime.
    pub workload: GraphWorkloadReport,
    /// Successful profiling model and tool timing evidence folded by the controller.
    pub supplement: GraphPhaseSupplement,
}

impl PreparedGraphBundleExecutionEvidence {
    /// Returns the graph trace that emitted a captured profiling record.
    pub fn trace_id_for_record(&self, record: &CapturedRecord) -> Option<&str> {
        self.record_trace_ids.get(&record.uuid).map(String::as_str)
    }
}

/// Resolved runtime bindings for executing an immutable, pre-lowered graph bundle.
///
/// This boundary accepts transport and placement owners rather than a native run plan.
/// The supplied [`GraphInputBundle`] remains authoritative for segment materialization;
/// callers cannot replace its retained source arena with a fresh empty store.
pub struct PreparedGraphBundleExecutionConfig {
    /// Scheduled phases that admit roots from `input`.
    pub phases: Vec<aiperf_core::protocol::protocol_dto::PhaseSpec>,
    /// Stable benchmark identity used by phase accounting and cache isolation.
    pub benchmark_id: String,
    /// Existing artifact root used by the shared phase scheduler.
    pub artifact_dir: PathBuf,
    /// Fully lowered roots plus the immutable source segment arena.
    pub input: Arc<GraphInputBundle>,
    /// Injected clock for scheduler-level timing and deterministic tests.
    pub clock: Rc<dyn Clock>,
    /// Anchor used when a native placement creates worker-local real clocks.
    pub real_clock_anchor: RealClockAnchor,
    /// Common run origin for worker-local endpoint timing.
    pub run_origin_ns: i64,
    /// Root random namespace for scheduling and cache isolation.
    pub rng_root: RngRoot,
    /// Whether admission may recycle a finite prepared corpus.
    pub allow_dataset_wrap: bool,
    /// Selected first-turn cache isolation policy.
    pub cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget,
    /// Whether recorded chat media UUIDs receive the trace digest.
    pub cache_bust_media_uuids: bool,
    /// Fixed hexadecimal width for per-trace cache isolation markers.
    pub cache_bust_prefix_hex_digits: usize,
    /// Trajectory-start window applied by the shared phase runtime.
    pub t_star_window: TStarWindow,
    /// Whole-trace placement owner.
    pub placement: Arc<dyn GraphPlacementFactory>,
    /// Graph driver factory retained by the runtime worker.
    pub trace_driver: Arc<dyn TraceProgramDriverFactory>,
    /// Worker-local endpoint materialization owner.
    pub endpoint_runtime_factory: Arc<dyn GraphEndpointRuntimeFactory>,
    /// Number of graph workers requested from the placement.
    pub worker_count: usize,
    /// Model used when a lowered node has no model override.
    pub model: String,
    /// Fallback output-token bound for a lowered node without one.
    pub default_max_tokens: usize,
    /// Verbatim conversation system prompt carried into every graph request.
    pub system_message: Option<Arc<str>>,
    /// Recorded-replay cache identity, when the bundle requires one.
    pub replay_run_identity: Option<aiperf_workloads::graph::replay::ReplayRunIdentity>,
    /// Runtime metrics configuration for every worker-local sink.
    pub metrics: MetricsConfig,
    /// Whether raw HTTP exchange artifacts are retained by the endpoint runtime.
    pub raw_enabled: bool,
    /// Failure behavior shared by workers and phase accounting.
    pub on_failure: OnFailure,
    /// Whether recorded inter-node delays are ignored.
    pub ignore_trace_delays: bool,
    /// Optional cap for system idle gaps in recorded traces.
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Runtime per-tree profiling idle cap, without dataset time rewriting.
    pub trace_idle_gap_cap_seconds: Option<f64>,
    /// Optional run-scoped cancellation authority.
    pub cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Opt-in Playback Bundle v1 output directory for recorded-agent
    /// replay. `None` leaves execution behavior and timing unchanged.
    pub playback_output: Option<PathBuf>,
}

/// Inputs that the runtime resolves into the standard graph execution shape.
///
/// This accepts already-prepared runtime owners only. In particular, it has no
/// endpoint URL, credential, Docker authority, or source-path fields.
pub struct PreparedGraphBundleExecutionRequest {
    /// Stable benchmark identity used by accounting and cache isolation.
    pub benchmark_id: String,
    /// Existing artifact root used by the shared phase scheduler.
    pub artifact_dir: PathBuf,
    /// Fully lowered roots plus their immutable source segment arena.
    pub input: Arc<GraphInputBundle>,
    /// Root random namespace for scheduling and cache isolation.
    pub rng_root: RngRoot,
    /// Selected first-turn cache isolation policy.
    pub cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget,
    /// Whether recorded chat media UUIDs receive the trace digest.
    pub cache_bust_media_uuids: bool,
    /// Fixed hexadecimal width for per-trace cache isolation markers.
    pub cache_bust_prefix_hex_digits: usize,
    /// Whole-trace placement owner.
    pub placement: Arc<dyn GraphPlacementFactory>,
    /// Graph driver factory retained by the runtime worker.
    pub trace_driver: Arc<dyn TraceProgramDriverFactory>,
    /// Worker-local endpoint materialization owner.
    pub endpoint_runtime_factory: Arc<dyn GraphEndpointRuntimeFactory>,
    /// Number of graph workers requested from the placement.
    pub worker_count: usize,
    /// Maximum number of roots admitted concurrently.
    pub concurrency: usize,
    /// Model used when a lowered node has no model override.
    pub model: String,
    /// Fallback output-token bound for a lowered node without one.
    pub default_max_tokens: usize,
    /// Verbatim conversation system prompt carried into every graph request.
    pub system_message: Option<String>,
    /// Whether raw HTTP exchange artifacts are retained by the endpoint runtime.
    pub raw_enabled: bool,
}

/// Resolves runtime-private scheduler and clock state for a prepared graph bundle.
///
/// The resulting configuration always runs exactly one profiling pass over the
/// supplied bundle, aborts on a trace failure, and uses the shared runtime phase
/// scheduler. It does not introduce a caller-controlled scheduler or executor.
pub fn prepare_graph_bundle_execution(
    request: PreparedGraphBundleExecutionRequest,
) -> Result<PreparedGraphBundleExecutionConfig> {
    ensure!(
        !request.benchmark_id.trim().is_empty(),
        "prepared graph execution requires a non-empty benchmark identity"
    );
    ensure!(
        !request.input.programs.is_empty(),
        "prepared graph execution requires at least one lowered graph program"
    );
    ensure!(
        request.worker_count > 0,
        "prepared graph execution worker count must be positive"
    );
    ensure!(
        request.concurrency > 0,
        "prepared graph execution concurrency must be positive"
    );
    ensure!(
        !request.model.trim().is_empty(),
        "prepared graph execution requires a non-empty model"
    );
    ensure!(
        request.default_max_tokens > 0,
        "prepared graph execution default max tokens must be positive"
    );
    ensure!(
        (1..=64).contains(&request.cache_bust_prefix_hex_digits),
        "prepared graph execution cache marker width must be between one and 64 hexadecimal digits"
    );

    let replay_run_identity = replay_run_identity_for_bundle(
        request.input.as_ref(),
        &request.rng_root,
        &request.benchmark_id,
    );
    let real_clock_anchor = RealClockAnchor::now();
    let run_origin_ns = real_clock_anchor.now_ns();
    let clock: Rc<dyn Clock> = RealClock::from_anchor(real_clock_anchor);
    Ok(PreparedGraphBundleExecutionConfig {
        phases: vec![standard_prepared_graph_phase(request.concurrency)?],
        benchmark_id: request.benchmark_id,
        artifact_dir: request.artifact_dir,
        input: request.input,
        clock,
        real_clock_anchor,
        run_origin_ns,
        rng_root: request.rng_root,
        allow_dataset_wrap: false,
        cache_bust_target: request.cache_bust_target,
        cache_bust_media_uuids: request.cache_bust_media_uuids,
        cache_bust_prefix_hex_digits: request.cache_bust_prefix_hex_digits,
        t_star_window: TStarWindow::default(),
        placement: request.placement,
        trace_driver: request.trace_driver,
        endpoint_runtime_factory: request.endpoint_runtime_factory,
        worker_count: request.worker_count,
        model: request.model,
        default_max_tokens: request.default_max_tokens,
        system_message: request.system_message.map(Arc::from),
        replay_run_identity,
        metrics: MetricsConfig::default(),
        raw_enabled: request.raw_enabled,
        on_failure: OnFailure::Abort,
        ignore_trace_delays: false,
        system_idle_gap_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        cancellation: None,
        // Open Lab replay composition is out of this producer's current scope;
        // it never requests an playback bundle through this seam.
        playback_output: None,
    })
}

fn replay_run_identity_for_bundle(
    input: &GraphInputBundle,
    rng_root: &RngRoot,
    benchmark_id: &str,
) -> Option<aiperf_workloads::graph::replay::ReplayRunIdentity> {
    input
        .programs
        .iter()
        .any(|program| program.driver.kind == "recorded_replay")
        .then(|| aiperf_workloads::graph::replay::ReplayRunIdentity::mint(*rng_root, benchmark_id))
}

fn standard_prepared_graph_phase(
    concurrency: usize,
) -> Result<aiperf_core::protocol::protocol_dto::PhaseSpec> {
    ensure!(
        concurrency > 0,
        "prepared graph execution concurrency must be positive"
    );
    serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "kind": "profiling",
        "exclude_from_results": false,
        "concurrency": concurrency,
    }))
    .context("building standard prepared graph profiling phase")
}

#[cfg(test)]
#[test]
fn standard_prepared_graph_phase_is_one_pass_profiling() {
    let phase = standard_prepared_graph_phase(3).expect("positive concurrency builds a phase");

    assert_eq!(phase.concurrency(), Some(3));
    let common = phase.common();
    assert_eq!(common.name, "profiling");
    assert!(!common.exclude_from_results);
    assert_eq!(common.requests, None);
    assert_eq!(common.sessions, None);
    assert_eq!(common.duration, None);
}

/// Executes a prepared graph bundle through AIPerf's shared phase scheduler.
///
/// The function owns no alternate scheduler, endpoint client, or tool dispatcher. It
/// binds the existing online graph backend to the bundle's original segment store and
/// returns only runtime-originated records and replay supplements.
pub async fn execute_prepared_graph_bundle(
    config: PreparedGraphBundleExecutionConfig,
) -> Result<PreparedGraphBundleExecutionEvidence> {
    // Defence in depth for callers that bypass the runtime admission check:
    // the same gate refuses every fixed schedule (warmup included) on a format
    // that cannot honour recorded starts, a dag_jsonl warmup fixed schedule,
    // and a dag_jsonl corpus its profiling fixed schedule cannot replay, before
    // any placement is built. The recorded schedule itself is derived per
    // phase (`phase_recorded_schedule`).
    aiperf_workloads::graph::phase_runtime::admit_graph_fixed_schedule(
        &config.input,
        &config.phases,
    )?;
    let cache_bust = config
        .cache_bust_target
        .is_enabled()
        .then(|| GraphCacheBust {
            benchmark_id: config.benchmark_id.clone(),
            target: config.cache_bust_target,
            prefix_hex_digits: config.cache_bust_prefix_hex_digits,
            media_uuids: config.cache_bust_media_uuids,
        });
    let backends = crate::graph::execute::graph_backend::OnlineGraphPhaseBackendFactory {
        placement: config.placement.as_ref(),
        trace_driver: config.trace_driver,
        worker_count: config.worker_count,
        clock: config.clock.clone(),
        real_clock_anchor: config.real_clock_anchor,
        run_origin_ns: config.run_origin_ns,
        model: config.model,
        default_max_tokens: config.default_max_tokens,
        // This prepared-bundle seam (Open Lab replay) never carries a resolved
        // public authored dataset fallback; its callers keep the prior body
        // behavior.
        bind_default_output_tokens: false,
        system_message: config.system_message,
        endpoint_runtime_factory: config.endpoint_runtime_factory,
        segments: config.input.segments.clone(),
        catalog: None,
        lazy_source: None,
        replay_run_identity: config.replay_run_identity,
        metrics: config.metrics,
        raw_enabled: config.raw_enabled,
        on_failure: config.on_failure,
        cache_bust,
        ignore_trace_delays: config.ignore_trace_delays,
        absolute_start_offsets: format_honours_absolute_start_offsets(
            &config.input.metadata.format,
        ),
        trace_format: config.input.metadata.format.clone(),
        system_idle_gap_cap_seconds: config.system_idle_gap_cap_seconds,
        trace_idle_gap_cap_seconds: config.trace_idle_gap_cap_seconds,
        playback_output: config.playback_output,
        // The prepared-bundle seam (Open Lab replay) has no selected-output
        // authority; only the production profile entrypoint supplies it.
        selected_outputs: None,
        // The prepared-bundle seam replays authored phases; it has no loop
        // scenario.
        loop_plan: None,
        authored_phase_indices: Vec::new(),
    };
    let phase_count = config.phases.len();
    let phased = run_graph_phases(
        &config.phases,
        &config.benchmark_id,
        &config.artifact_dir,
        config.input.as_ref(),
        config.clock,
        None,
        config.rng_root,
        config.allow_dataset_wrap,
        config.cache_bust_target.is_enabled(),
        config.t_star_window,
        vec![Vec::new(); phase_count],
        &backends,
        config.on_failure,
        None,
        None,
        Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
        config.cancellation,
        None,
        // The prepared-bundle seam runs without a live event channel: no
        // memory inventory publication.
        None,
    )
    .await?;
    if config.on_failure.is_abort() {
        // Trial-local tool-environment failures are the recorded
        // containment outcome: the phase completes with both denominators.
        // A run whose every measured trace failed trial-locally already
        // failed at the containment boundary in `run_graph_phases`, so what
        // arrives here is partial containment. Anything else must still have
        // tripped the failure latch.
        let unexpected = phased
            .workload
            .traces
            .iter()
            .filter_map(|trace| trace.result.as_ref().err())
            .any(TraceError::is_run_unexpected);
        ensure!(
            !unexpected,
            "graph phase runtime returned failed traces without failing execution"
        );
    }
    Ok(PreparedGraphBundleExecutionEvidence {
        records: phased.captured,
        record_trace_ids: phased.record_trace_ids,
        phases: phased.phases,
        workload: phased.workload,
        supplement: phased.supplement,
    })
}

/// Placement and actual width returned only after successful backend preparation.
pub struct PreparedGraphPlacement {
    /// Ready placement handle.
    pub placement: Rc<dyn TracePlacement>,
    /// Width of this phase placement, not a requested count.
    pub allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation,
}

/// Composition seam for whole-trace graph execution placement.
///
/// The coordinator owns admission policy; this factory owns trace placement.
pub trait GraphPlacementFactory: Send + Sync {
    /// Build one placement backend from a worker-local execution factory.
    fn build(
        &self,
        worker_count: usize,
        worker_factory: Arc<dyn TracePlacementFactory>,
        clock: Rc<dyn Clock>,
    ) -> Result<PreparedGraphPlacement, GraphPlacementError>;

    /// Whether successful traces must emit one native record per static node.
    ///
    /// Product placements return `true`. Lightweight injected placements used
    /// for coordinator tests may return no transport records and retain the
    /// default aggregate progress fallback.
    fn requires_node_records(&self) -> bool {
        false
    }
}

/// Refuse a clock whose progress depends on a single virtual reactor.
///
/// Thread-per-core workers reconstruct real clocks, and their bounded control
/// acknowledgements use monotonic wall time. Neither is valid under a follower
/// clock, even if the requested placement width is one.
fn validate_thread_per_core_clock(clock: &dyn Clock) -> Result<(), GraphPlacementError> {
    if clock.is_virtual() {
        return Err(GraphPlacementError(
            "virtual clock requires inline graph placement; thread-per-core placement uses real worker clocks and wall-clock control budgets".into(),
        ));
    }
    Ok(())
}

/// Stock thread-per-core whole-trace placement.
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeRunnerGraphPlacementFactory;

impl GraphPlacementFactory for NativeRunnerGraphPlacementFactory {
    fn build(
        &self,
        worker_count: usize,
        worker_factory: Arc<dyn TracePlacementFactory>,
        clock: Rc<dyn Clock>,
    ) -> Result<PreparedGraphPlacement, GraphPlacementError> {
        validate_thread_per_core_clock(clock.as_ref())?;
        // Thread-per-core workers each reconstruct a `RealClock` bound to their own
        // reactor (a `!Send` clock cannot cross the thread boundary); the injected
        // clock is only meaningful to the single-reactor inline placement.
        let placement = ThreadPerCoreTracePlacement::new(worker_count, worker_factory)?;
        let allocation = aiperf_workloads::graph::placement::PreparedGraphAllocation::new(
            placement.worker_count(),
        )
        .map_err(|error| GraphPlacementError(error.to_string()))?;
        Ok(PreparedGraphPlacement {
            placement: Rc::new(placement),
            allocation,
        })
    }

    fn requires_node_records(&self) -> bool {
        true
    }
}

/// Single-reactor whole-trace placement factory: builds a [`LocalTracePlacement`]
/// that runs every trace inline on the caller's reactor with no worker threads.
///
/// This is the placement the virtual-clock (`dry_run` sim) path requires: a
/// `SimClock` driven by `drive_sim` can only advance the one reactor it pumps, so
/// the thread-per-core default — whose workers each own a private reactor — stalls
/// the replay after the root node under sim. `worker_count` is ignored (a single
/// reactor hosts every concurrently-`spawn_local`ed trace); node-record capture is
/// identical to the thread-per-core placement.
#[derive(Clone, Copy, Debug, Default)]
pub struct InlineGraphPlacementFactory;

impl GraphPlacementFactory for InlineGraphPlacementFactory {
    fn build(
        &self,
        _worker_count: usize,
        worker_factory: Arc<dyn TracePlacementFactory>,
        clock: Rc<dyn Clock>,
    ) -> Result<PreparedGraphPlacement, GraphPlacementError> {
        let placement = LocalTracePlacement::new(worker_factory, clock)?;
        let allocation = aiperf_workloads::graph::placement::PreparedGraphAllocation::new(1)
            .map_err(|error| GraphPlacementError(error.to_string()))?;
        Ok(PreparedGraphPlacement {
            placement: Rc::new(placement),
            allocation,
        })
    }

    fn requires_node_records(&self) -> bool {
        true
    }
}

/// Startup seam that prepares one endpoint dispatcher per graph worker.
///
/// Prepares worker-local dispatchers and endpoint bindings.
pub trait GraphEndpointRuntimeFactory: Send + Sync {
    /// Prepare one worker-local dispatcher before any trace is admitted.
    fn prepare_worker(
        &self,
        clock: Rc<dyn Clock>,
        run_origin_ns: i64,
        model: &str,
    ) -> Result<Rc<dyn GraphEndpointRuntime>>;
}

/// Declared facts of the endpoint one graph node selection resolves to.
///
/// The per-stage consumed-output guard reads these without materializing a
/// request: the descriptor's declared `output_modalities` discriminate the
/// producer side (never `produces_tokens`, never endpoint names), and the
/// endpoint-owned behavior declarations discriminate the consumer side.
#[derive(Debug, Clone, Copy)]
pub struct SelectedGraphEndpointFacts {
    /// Canonical descriptor of the resolved prepared binding.
    pub descriptor: &'static EndpointDescriptor,
    /// Endpoint-owned current-media and text-authority policy. Required
    /// consumers ignore inherited text; additive consumers can still consume
    /// logical history, conditionally on the current image scope for NIM.
    pub graph_input_consumption: Option<GraphInputConsumption>,
    /// Whether the selected dialect renders its message array by splicing
    /// each turn's pre-lowered wire bytes.
    pub splices_lowered_wires: bool,
    /// Whether formatting consumes the full prompt's plain logical text.
    pub needs_graph_logical_text: bool,
}

/// Worker-local seam that lowers one graph node onto a prepared endpoint.
pub trait GraphEndpointRuntime {
    /// Prepare immutable program metadata before admission without issuing a request.
    /// Injected runtimes without compiled envelopes have no preparation work.
    fn prepare_program(
        &self,
        _input: GraphEndpointRequest,
    ) -> Result<Option<MessageProgramPolicy>> {
        Ok(None)
    }

    /// Prepare demanded current media before readiness publication, without
    /// changing admission of unreachable nodes. The carrier retains refusals.
    fn prepare_current_input(&self, _input: &GraphEndpointRequest) -> Result<()> {
        Ok(())
    }

    /// Resolve the endpoint this request would select and return its declared
    /// graph-consumption facts without materializing anything.
    ///
    /// `None` means the selection cannot be established here (unknown
    /// profile, unsupported mode, or an injected runtime without a prepared
    /// endpoint table); callers must treat `None` as unknown, never as proof
    /// of any consumption fact.
    fn selected_endpoint_facts(
        &self,
        _input: &GraphEndpointRequest,
    ) -> Option<SelectedGraphEndpointFacts> {
        None
    }

    /// Materialize one node's turn into a dispatchable request over its profile.
    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch>;

    /// Whether the default selected endpoint's dialect filters replay-unsafe
    /// output items out of recorded raw wires (Responses policy). Streaming
    /// graph dispatch applies that endpoint-owned selection at turn
    /// construction because raw prompts travel without the program the
    /// materializer would re-filter through. Default false: the dialect
    /// renders retained items verbatim.
    fn filters_replay_unsafe_output_items(&self) -> bool {
        false
    }

    /// Human-readable transport label the worker-local dispatchers were built
    /// over (for tracing/diagnostics), without downcasting the erased
    /// `Rc<dyn Dispatcher>`.
    fn transport_label(&self) -> &'static str;
}

/// One graph node's authored dispatch inputs, before endpoint materialization.
///
/// Fields stay private so the shape can change without breaking the out-of-module
/// callers the [`GraphEndpointRuntime`] seam now serves; build one through
/// [`GraphEndpointRequest::new`] and the `with_*` refinements.
pub struct GraphEndpointRequest {
    /// Minted by the issuing worker before endpoint or transport preparation.
    uuid: Uuid,
    selector: Option<String>,
    model: String,
    /// Verbatim conversation system prompt carried into the prepared request.
    system_message: Option<Arc<str>>,
    turn: Turn,
    prompt: Option<GraphPrompt>,
    current_turn_messages: Option<CurrentTurnMessages>,
    raw_program: bool,
    streaming_source: bool,
    metadata: Option<Rc<PreparedNodeMetadata>>,
    streaming: bool,
    authored_input_tokens: Option<u64>,
    max_output_tokens: usize,
    /// The node's authored extra headers, shared with the cached prepared
    /// metadata. `None` means no extra headers at all; a per-instance suffix
    /// that must be appended replaces it with an owned copy.
    extra_headers: Option<Rc<BTreeMap<String, String>>>,
    parameters: aiperf_core::model::exchange::query::QueryParams,
    trace_id: String,
    is_final_turn: bool,
    cancel_after_ns: Option<i64>,
    session_num: u64,
    phase: Phase,
    /// Exact wire image count established by the node's authored shape, or `None`
    /// to let dispatch derive it by parsing the serialized body.
    known_image_count: Option<u32>,
    /// RID digest to append to raw and typed media UUIDs, when enabled.
    media_uuid_digest: Option<String>,
}

impl GraphEndpointRequest {
    fn formatter_turn(
        &self,
        media_key: Option<&CurrentTurnMediaKey>,
        replay_filter: bool,
        needs_logical_text: bool,
    ) -> Result<Turn> {
        let mut turn = self.turn.clone();
        if let Some(prepared) = self.metadata.as_ref() {
            turn.raw_tools = prepared.envelopes.raw_tools.clone();
            turn.raw_system = prepared.envelopes.raw_system.clone();
            turn.extra_body = prepared.envelopes.extra_body.clone();
            if let Some(token_ids) = prepared.token_ids.as_ref() {
                turn.raw_token_ids = Some(token_ids.ids.clone());
                turn.raw_token_ids_wire = Some(token_ids.wire.clone());
            }
        }
        let mut uses_prompt = true;
        if let Some(key) = media_key {
            let current = self.current_turn_messages.as_ref().ok_or_else(|| {
                anyhow!(
                    "graph current media provenance is unavailable for the selected typed consumer"
                )
            })?;
            let media = current.prepared_media(key)?;
            uses_prompt = match key.consumption {
                GraphInputConsumption::AllImagesLogicalText => true,
                GraphInputConsumption::AllImagesCurrentTexts => !current_media::has_images(&media),
                _ => false,
            };
            if !uses_prompt {
                // Image-bearing NIM input owns even an empty current text list:
                // never fill an image-only batch with inherited logical text.
                turn.texts = media.texts;
            }
            turn.images = media.images;
            turn.audios = media.audios;
        }
        if uses_prompt && let Some(prompt) = self.prompt.as_ref() {
            if self.raw_program {
                // Recorded-raw prompts carry exact compiled wires (the
                // admitted variant, including any cache-bust marker, is
                // already applied at publication): render retained wires
                // verbatim through the lowered turn slot. Only a declared
                // plain-text consumer additionally decodes a text projection.
                // When the selected dialect filters replay-unsafe
                // output items (Responses), that endpoint-owned selection
                // runs first; retained items keep their original bytes.
                turn.raw_messages = None;
                let wires = prompt.message_wires()?;
                if needs_logical_text && turn.texts.is_empty() {
                    turn.texts.extend(
                        aiperf_workloads::graph::materialize::logical_text::from_wires(&wires)
                            .context("graph logical-text projection failed")?,
                    );
                }
                turn.lowered = Some(
                    if replay_filter {
                        retain_replay_safe_wires(wires)
                    } else {
                        wires
                    }
                    .into_iter()
                    .collect(),
                );
            } else {
                let messages =
                    serde_json::from_slice::<Vec<serde_json::Value>>(&prompt.message_array()?)?;
                if needs_logical_text && turn.texts.is_empty() {
                    turn.texts.extend(
                        aiperf_workloads::graph::materialize::logical_text::from_messages(
                            &messages,
                        ),
                    );
                }
                turn.raw_messages = Some(messages);
            }
        }
        if let Some(digest) = self.media_uuid_digest.as_deref() {
            aiperf_workloads::dataset::request::cache_bust::suffix_media_uuids(
                std::slice::from_mut(&mut turn),
                digest,
            )?;
        }
        Ok(turn)
    }

    /// Preserve authored turn provenance for Responses instead of presenting
    /// the graph's flattened history as one current turn to the endpoint.
    fn formatter_turns(
        &self,
        endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
        media_key: Option<&CurrentTurnMediaKey>,
    ) -> Result<Vec<Turn>> {
        let mut turn = self.formatter_turn(
            media_key,
            endpoint.filters_replay_unsafe_output_items(),
            endpoint.needs_graph_logical_text(),
        )?;
        if endpoint.message_program_policy() != Some(MessageProgramPolicy::Responses) {
            return Ok(vec![turn]);
        }
        let Some(current) = &self.current_turn_messages else {
            return Ok(vec![turn]);
        };
        // Only the history messages belong to this synthetic prior turn; do
        // not clone the whole prompt or duplicate current media and extras.
        let mut prior = Turn {
            max_tokens: turn.max_tokens,
            ..Turn::default()
        };
        if let Some(wires) = &mut turn.lowered {
            // Apply the same endpoint replay filter as formatter_turn before
            // counting: filtered reasoning items are not part of the wire tail.
            let count = retain_replay_safe_wires(current.wires().to_vec()).len();
            ensure!(
                count <= wires.len(),
                "graph current input exceeds rendered prompt"
            );
            let start = wires.len() - count;
            prior.lowered = Some(wires.drain(..start).collect());
            if prior.lowered.as_ref().is_some_and(|wires| wires.is_empty()) {
                return Ok(vec![turn]);
            }
        } else if let Some(messages) = &mut turn.raw_messages {
            // Count through the same replay filter as the lowered branch: the
            // Responses renderer drops replay-unsafe output items, so counting
            // them here would leave `count - rendered_current` extra leading
            // items in the tail and leak inherited history back into a
            // continuation.
            let count = retain_replay_safe_wires(current.wires().to_vec()).len();
            ensure!(
                count <= messages.len(),
                "graph current input exceeds rendered prompt"
            );
            let tail = messages.split_off(messages.len() - count);
            prior.raw_messages = Some(std::mem::replace(messages, tail));
            if prior.raw_messages.as_ref().is_some_and(Vec::is_empty) {
                return Ok(vec![turn]);
            }
        } else {
            return Ok(vec![turn]);
        }
        Ok(vec![prior, turn])
    }

    /// Bind a program instead of embedding message fragments in the metadata turn.
    pub fn with_program_prompt(mut self, prompt: Option<GraphPrompt>) -> Self {
        self.prompt = prompt;
        self
    }

    /// Carry a source-proven current delta without inferring it from a program.
    pub fn with_current_turn_messages(mut self, current: Option<CurrentTurnMessages>) -> Self {
        self.current_turn_messages = current;
        self
    }

    /// Mark a streaming source: required consumers refuse and additive consumers
    /// retain ordinary formatting without current-media conversion. A later
    /// window can extend this conversation, so a node cannot release its binding.
    #[cfg(any(feature = "streaming", test))]
    pub fn with_streaming_source(mut self) -> Self {
        self.streaming_source = true;
        self.is_final_turn = false;
        self
    }

    /// Build one dispatch request over the default endpoint profile.
    ///
    /// `uuid` is claimed by the issuing worker's coordinate mint. Endpoint
    /// materialization preserves it, including typed gRPC operations. Preparation
    /// probes may use a nil id but must never dispatch that probe.
    ///
    /// Defaults cover the narrow case a sink with no per-node endpoint selector,
    /// authored header/parameter bag, or terminal-node knowledge needs: no
    /// selector, zero authored input tokens, empty headers and parameters, a
    /// final turn (eager connection release), session ordinal `0`, no post-send
    /// cancellation, and a derived image count.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        uuid: Uuid,
        model: String,
        turn: Turn,
        streaming: bool,
        max_output_tokens: usize,
        trace_id: String,
        phase: Phase,
    ) -> Self {
        Self {
            uuid,
            selector: None,
            model,
            system_message: None,
            turn,
            prompt: None,
            current_turn_messages: None,
            raw_program: false,
            streaming_source: false,
            metadata: None,
            streaming,
            authored_input_tokens: None,
            max_output_tokens,
            extra_headers: None,
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            trace_id,
            is_final_turn: true,
            cancel_after_ns: None,
            session_num: 0,
            phase,
            known_image_count: None,
            media_uuid_digest: None,
        }
    }

    /// Carry the node's authored input-token count into measurement.
    pub fn with_authored_input_tokens(mut self, authored_input_tokens: Option<u64>) -> Self {
        self.authored_input_tokens = authored_input_tokens;
        self
    }

    /// Apply a policy-produced post-send cancellation delay.
    pub fn with_cancel_after_ns(mut self, cancel_after_ns: Option<i64>) -> Self {
        self.cancel_after_ns = cancel_after_ns;
        self
    }

    /// Apply the resolved trace digest to media UUIDs during materialization.
    pub fn with_media_uuid_digest(mut self, digest: Option<String>) -> Self {
        self.media_uuid_digest = digest;
        self
    }
}

/// One materialized request bound to the transport and endpoint that will run it.
pub struct GraphEndpointDispatch {
    transport: Rc<dyn Dispatcher>,
    request: Request,
    endpoint: PreparedEndpointBinding,
    // Serialization semantics of the actual phase-selected prepared endpoint.
    message_program_policy: Option<MessageProgramPolicy>,
    // Scalar from the actual selected compiled body, never the prefilter source.
    retained_audio_duration_s: Option<f64>,
    input_tokens: Option<u64>,
    use_server_token_count: Option<bool>,
    grpc_operation: Option<aiperf_core::endpoints::PreparedGrpcOperation>,
}

impl GraphEndpointDispatch {
    /// Construct one fully materialized request from an injected endpoint runtime.
    pub fn new(
        transport: Rc<dyn Dispatcher>,
        request: Request,
        endpoint: PreparedEndpointBinding,
        input_tokens: Option<u64>,
    ) -> Self {
        Self {
            transport,
            request,
            endpoint,
            message_program_policy: None,
            retained_audio_duration_s: None,
            input_tokens,
            use_server_token_count: None,
            grpc_operation: None,
        }
    }

    /// Borrow the worker-local dispatcher this request is bound to.
    pub fn transport(&self) -> &Rc<dyn Dispatcher> {
        &self.transport
    }

    /// Borrow the materialized request.
    pub fn request(&self) -> &Request {
        &self.request
    }

    /// Borrow the prepared endpoint binding.
    pub fn endpoint(&self) -> &PreparedEndpointBinding {
        &self.endpoint
    }

    /// Return the authored input length carried into `Request.input_length`.
    pub fn input_tokens(&self) -> Option<u64> {
        self.input_tokens
    }

    /// Consume the dispatch without dropping endpoint-owned gRPC authority.
    pub fn into_parts(
        self,
    ) -> (
        Rc<dyn Dispatcher>,
        Request,
        PreparedEndpointBinding,
        Option<u64>,
        Option<aiperf_core::endpoints::PreparedGrpcOperation>,
    ) {
        (
            self.transport,
            self.request,
            self.endpoint,
            self.input_tokens,
            self.grpc_operation,
        )
    }
}

/// The run's per-record capture switches shared by every profile a factory
/// binds: whether raw HTTP-exchange artifacts are retained, and whether the
/// rich `trace_data` records projection is exported (`--export-http-trace`). Bundled so the factory constructors stay within the project's
/// argument-count lint and every call site names both switches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphCaptureSwitches {
    /// Whether raw HTTP-exchange artifacts are retained this run; threaded into
    /// each transport's `build_graph_dispatcher` so the gRPC sink skips building
    /// the discarded compatibility record when raw capture is off.
    pub raw_enabled: bool,
    /// Whether the run exports the rich `trace_data` records projection;
    /// threaded into each HTTP profile's transport policy. Eval/Open Lab
    /// replay surfaces have no trace-export flag and pass `false`.
    pub trace_export: bool,
}

/// Protocol-v2 factory that prepares open endpoint profiles directly through
/// the frozen endpoint registry on every graph worker.
pub struct PreparedRunnerGraphEndpointRuntimeFactory {
    registry: EndpointRegistry,
    profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
    /// Per-profile post-response token accounting. A graph node carries only
    /// its authored input length; its client ISL is counted from the sent
    /// body after the response by the profile's dispatcher.
    ///
    /// `None` for a profile whose endpoint reports its own token counts — see
    /// [`profile_accounting`] — so the sink skips the parse and the tokenizer
    /// pass for a value the observer would never read.
    token_accounting: BTreeMap<String, Option<RecordTokenAccounting>>,
    /// Selected bindings own profile-local dispatcher construction. This keeps
    /// imported NativeGraph selectors authoritative without a transport kind
    /// switch in the shared graph runtime.
    transports: BTreeMap<String, Arc<dyn NativeTransportExecution>>,
    default_profile_id: Option<String>,
    /// Content-server origin for media-URL tagging at dispatch; `None` disables.
    content_server_base: Option<Arc<str>>,
    /// The run's per-record capture switches (raw retention + rich trace
    /// export), threaded into every bound transport's policy.
    capture: GraphCaptureSwitches,
}

/// Reject graph HTTP bindings whose dialect cannot fall back from WebSocket.
/// Shared by pre-readiness admission and worker-profile binding.
pub fn validate_graph_http_endpoint_binding(
    profile_id: &str,
    factory: &dyn aiperf_core::endpoints::EndpointFactory,
    transport_label: &str,
) -> Result<()> {
    if transport_label == HTTP_GRAPH_TRANSPORT_LABEL
        && let Some(capabilities) = factory.websocket_capabilities()
    {
        ensure!(
            capabilities.supports_http_sse_fallback,
            "graph endpoint profile {:?} selects {:?}, a WebSocket-bound endpoint \
             with no HTTP/SSE fallback; select an HTTP-capable endpoint for this \
             graph HTTP binding",
            profile_id,
            factory.descriptor().id
        );
    }
    Ok(())
}

struct PreparedEndpointProfileBindings {
    token_accounting: BTreeMap<String, Option<RecordTokenAccounting>>,
    transports: BTreeMap<String, Arc<dyn NativeTransportExecution>>,
    default_profile_id: Option<String>,
}

/// The token accounting each profile actually receives.
///
/// A profile whose endpoint reports its own token counts gets `None`: the
/// observer always prefers server usage over client-tokenized input counts in
/// that mode, so an installed accounting would spend a body parse and a
/// tokenizer pass per request for a value nothing reads. Profiles are
/// independently configurable and the observer honours a per-profile override
/// in both directions, so this decision is per profile, not per run — a run
/// whose default profile reports server counts still lets a named profile keep
/// its client counts.
fn profile_accounting(
    profiles: &[ValidatedEndpointProfileV2],
    token_accounting: Option<RecordTokenAccounting>,
) -> BTreeMap<String, Option<RecordTokenAccounting>> {
    profiles
        .iter()
        .map(|profile| {
            let resolved = if profile.config.use_server_token_count {
                None
            } else {
                token_accounting.clone()
            };
            (profile.profile_id.clone(), resolved)
        })
        .collect()
}

impl PreparedRunnerGraphEndpointRuntimeFactory {
    /// Bind one normalized profile plan to the process's frozen registry over
    /// the run's resolved transport and token accounting.
    ///
    /// `token_accounting` is withheld per profile, not per run: a profile whose
    /// endpoint reports its own token counts makes the client-tokenized input
    /// counts dead weight (the observer always prefers server usage), so
    /// installing one there would spend a body parse and a tokenizer pass per
    /// request for a value nothing reads. Profiles are independently
    /// configurable, so the decision is theirs — a run whose default profile
    /// sets `useServerTokenCount` can still carry a named profile that does
    /// not, and that profile keeps its client counts.
    pub fn new(
        registry: EndpointRegistry,
        profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
        token_accounting: Option<RecordTokenAccounting>,
        transport: Arc<dyn NativeTransportExecution>,
        content_server_base: Option<Arc<str>>,
        capture: GraphCaptureSwitches,
    ) -> Result<Self> {
        let accounting = profile_accounting(&profiles, token_accounting);
        let transports = profiles
            .iter()
            .map(|profile| (profile.profile_id.clone(), transport.clone()))
            .collect();
        Self::from_profile_bindings(
            registry,
            profiles,
            PreparedEndpointProfileBindings {
                token_accounting: accounting,
                transports,
                default_profile_id: Some(DEFAULT_ENDPOINT_PROFILE_ID.into()),
            },
            content_server_base,
            capture,
        )
    }

    fn from_profile_bindings(
        registry: EndpointRegistry,
        profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
        bindings: PreparedEndpointProfileBindings,
        content_server_base: Option<Arc<str>>,
        capture: GraphCaptureSwitches,
    ) -> Result<Self> {
        let PreparedEndpointProfileBindings {
            token_accounting,
            transports,
            default_profile_id,
        } = bindings;
        for profile in profiles.iter() {
            let factory = registry.resolve_factory(&profile.endpoint_id)?;
            if let Some(transport) = transports.get(&profile.profile_id) {
                validate_graph_http_endpoint_binding(
                    &profile.profile_id,
                    factory.as_ref(),
                    transport.graph_transport_label(),
                )?;
            }
            ensure!(
                token_accounting.contains_key(&profile.profile_id),
                "graph endpoint profile {:?} has no resolved token accounting",
                profile.profile_id
            );
            ensure!(
                transports.contains_key(&profile.profile_id),
                "graph endpoint profile {:?} has no resolved native transport",
                profile.profile_id
            );
        }
        if let Some(profile_id) = default_profile_id.as_deref() {
            ensure!(
                profiles
                    .iter()
                    .any(|profile| profile.profile_id == profile_id),
                "default endpoint profile {profile_id:?} was not prepared"
            );
        }
        Ok(Self {
            registry,
            profiles,
            token_accounting,
            transports,
            default_profile_id,
            content_server_base,
            capture,
        })
    }
}

impl GraphEndpointRuntimeFactory for PreparedRunnerGraphEndpointRuntimeFactory {
    fn prepare_worker(
        &self,
        clock: Rc<dyn Clock>,
        run_origin_ns: i64,
        model: &str,
    ) -> Result<Rc<dyn GraphEndpointRuntime>> {
        let mut table = PreparedEndpointTable::new();
        let mut staged = Vec::with_capacity(self.profiles.len());
        for profile in self.profiles.iter() {
            let token_accounting = self
                .token_accounting
                .get(&profile.profile_id)
                .cloned()
                .ok_or_else(|| {
                    anyhow!(
                        "graph endpoint profile {:?} has no resolved token accounting",
                        profile.profile_id
                    )
                })?;
            let transport = self
                .transports
                .get(&profile.profile_id)
                .cloned()
                .ok_or_else(|| {
                    anyhow!(
                        "graph endpoint profile {:?} has no resolved native transport",
                        profile.profile_id
                    )
                })?;
            let grpc_capture = transport.graph_grpc_capture_policy(self.capture.raw_enabled);
            let prepared = self
                .registry
                .prepare(&profile.endpoint_id, profile.config.clone())
                .with_context(|| format!("preparing endpoint profile {:?}", profile.profile_id))?;
            if grpc_capture.is_some() {
                ensure!(
                    prepared.supports_grpc_operation(),
                    "gRPC endpoint profile {:?} selects {:?}, which does not own a byte-native gRPC operation; \
                     use transport `http`, or a gRPC-capable endpoint (see docs/rust/tutorials/grpc-transport.md)",
                    profile.profile_id,
                    prepared.descriptor().id
                );
            }
            let grpc_streaming_modes = grpc_capture.is_some().then(|| {
                [
                    prepared.supports_grpc_streaming(false),
                    prepared.supports_grpc_streaming(true),
                ]
            });
            let supports_http_streaming = prepared.descriptor().supports_streaming;
            let prepared_streaming = prepared.config().streaming();
            let mut prepared = Some(prepared);
            let mut keys = [None; 2];
            for streaming in [false, true] {
                if grpc_streaming_modes.is_some_and(|modes| !modes[usize::from(streaming)]) {
                    continue;
                }
                if grpc_capture.is_none() && streaming && !supports_http_streaming {
                    // This slot is speculative. Reuse the normalized unary
                    // binding without inventing a streaming request or warning.
                    // An actual streaming node warns when it selects this slot.
                    keys[1] = keys[0];
                    continue;
                }
                let mut config = profile.config.clone();
                config.streaming = streaming;
                let endpoint = if streaming == prepared_streaming {
                    prepared
                        .take()
                        .ok_or_else(|| {
                            anyhow!(
                                "graph endpoint profile {:?} was consumed before its normalized {} mode could be prepared",
                                profile.profile_id,
                                if streaming { "streaming" } else { "unary" }
                            )
                        })?
                } else {
                    self.registry
                        .prepare(&profile.endpoint_id, config)
                        .with_context(|| {
                            format!("preparing endpoint profile {:?}", profile.profile_id)
                        })?
                };
                keys[usize::from(streaming)] = Some(table.push(endpoint)?);
            }
            staged.push(StagedGraphProfile {
                profile_id: profile.profile_id.clone(),
                endpoint_id: profile.endpoint_id.clone(),
                keys,
                urls: profile.config.urls.clone(),
                http_client: profile.client.clone(),
                transport_policy: crate::request::turn_execution::ExecutionTransportPolicy {
                    total_timeout_ns: profile.client.total_timeout_ns,
                    ssl_verify: profile.client.ssl_verify,
                    max_connect_retries: profile.client.max_connect_retries,
                    connect_retry_backoff_ns: profile.client.connect_retry_backoff_ns,
                    uds_path: profile.client.uds_path.clone(),
                    proxy: profile.client.proxy.clone(),
                    connection_reuse: profile.connection_reuse,
                    session_header: profile.session_header.clone(),
                    session_affinity_default: true,
                    raw_capture: self.capture.raw_enabled,
                    trace_export: self.capture.trace_export,
                },
                url_count: profile.config.urls.len(),
                token_accounting,
                transport: transport.clone(),
                grpc_capture,
            });
        }
        let table = Rc::new(table);
        // The injected dispatcher factory owns all transport-specific
        // construction (including any gRPC binding table); the graph runtime
        // stays transport-blind — no `match` on a transport kind here.
        let profiles = staged
            .into_iter()
            .map(|profile| {
                let transport = profile.transport.build_graph_dispatcher_with_http_client(
                    clock.clone(),
                    run_origin_ns,
                    &profile.urls,
                    model,
                    profile.token_accounting,
                    profile.transport_policy,
                    profile.http_client,
                    self.content_server_base.clone(),
                    table.clone(),
                )?;
                Ok((
                    profile.profile_id,
                    PreparedGraphProfileRuntime {
                        endpoint_id: profile.endpoint_id,
                        keys: profile.keys,
                        transport,
                        url_count: profile.url_count,
                        grpc_capture: profile.grpc_capture,
                        streaming_fallback_warned: Cell::new(false),
                    },
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let all_same = self
            .transports
            .values()
            .map(|transport| transport.graph_transport_label())
            .all(|label| {
                label
                    == self
                        .transports
                        .values()
                        .next()
                        .map_or("unknown", |transport| transport.graph_transport_label())
            });
        let transport_label = if all_same {
            self.transports
                .values()
                .next()
                .map_or("unknown", |transport| transport.graph_transport_label())
        } else {
            "native_graph"
        };
        Ok(Rc::new(PreparedRunnerGraphEndpointRuntime {
            table,
            profiles,
            default_profile_id: self.default_profile_id.clone(),
            transport_label,
        }))
    }
}

/// Profile inputs retained until the shared endpoint table is finalized.
struct StagedGraphProfile {
    profile_id: String,
    endpoint_id: EndpointId,
    keys: [Option<EndpointKey>; 2],
    urls: Vec<String>,
    http_client: aiperf_core::transport_http_wire::config::ClientConfig,
    transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
    url_count: usize,
    token_accounting: Option<RecordTokenAccounting>,
    transport: Arc<dyn NativeTransportExecution>,
    grpc_capture: Option<RawCapturePolicy>,
}

struct PreparedGraphProfileRuntime {
    endpoint_id: EndpointId,
    keys: [Option<EndpointKey>; 2],
    transport: Rc<dyn Dispatcher>,
    url_count: usize,
    grpc_capture: Option<RawCapturePolicy>,
    // Avoid revisiting the process-wide warning latch on repeated node probes.
    streaming_fallback_warned: Cell<bool>,
}

struct PreparedRunnerGraphEndpointRuntime {
    table: Rc<PreparedEndpointTable>,
    profiles: BTreeMap<String, PreparedGraphProfileRuntime>,
    default_profile_id: Option<String>,
    transport_label: &'static str,
}

impl PreparedRunnerGraphEndpointRuntime {
    fn current_media_key(
        &self,
        input: &GraphEndpointRequest,
        endpoint: EndpointKey,
    ) -> Result<Option<CurrentTurnMediaKey>> {
        if input.prompt.is_none() && !input.raw_program && input.current_turn_messages.is_none() {
            return Ok(None);
        }
        let Some(consumption) = self.table.get(endpoint)?.graph_input_consumption() else {
            return Ok(None);
        };
        // Additive image enrollment must not turn recorded/streaming sources
        // into new provenance or cache-miss refusals; their existing formatting is unchanged.
        if !consumption.requires_current_input()
            && (input.current_turn_messages.is_none() || input.streaming_source)
        {
            return Ok(None);
        }
        Ok(Some(CurrentTurnMediaKey {
            table: self.table.clone(),
            endpoint,
            consumption,
            phase: credit_phase(input.phase),
            model: input.model.clone(),
        }))
    }

    fn resolve_profile(
        &self,
        input: &GraphEndpointRequest,
    ) -> Result<(&PreparedGraphProfileRuntime, EndpointKey)> {
        let profile_id = input.selector.as_deref().or(self.default_profile_id.as_deref()).ok_or_else(|| {
            anyhow!("graph node has no endpoint profile selector and this graph runtime has no default endpoint profile")
        })?;
        let profile = self.profiles.get(profile_id).ok_or_else(|| {
            anyhow!(
                "graph node selects unknown endpoint profile {profile_id:?}; prepared profiles: {}",
                self.profiles
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        let key = profile.keys[usize::from(input.streaming)].ok_or_else(|| {
            anyhow!(
                "graph node requests {} gRPC mode for endpoint profile {profile_id:?}, but endpoint {:?} does not support that byte-native operation",
                if input.streaming { "streaming" } else { "unary" },
                profile.endpoint_id
            )
        })?;
        let endpoint = self.table.get(key)?;
        ensure!(
            endpoint.descriptor().id == profile.endpoint_id.as_str(),
            "prepared endpoint key {} resolved to {:?}, expected {:?}",
            key.index(),
            endpoint.descriptor().id,
            profile.endpoint_id.as_str()
        );
        if input.streaming
            && profile.grpc_capture.is_none()
            && !endpoint.descriptor().supports_streaming
            && !profile.streaming_fallback_warned.replace(true)
        {
            aiperf_core::endpoints::warn_streaming_unsupported_once(endpoint.descriptor().id);
        }
        Ok((profile, key))
    }

    fn program_envelope(
        &self,
        input: &GraphEndpointRequest,
        key: EndpointKey,
    ) -> Result<Option<Rc<aiperf_core::segment_store::body_plan::BodyPlan>>> {
        let endpoint = self.table.get(key)?;
        // Raw replay is already Chat wire syntax. Other dialects still need
        // their structure-consuming conversion (including Responses filters).
        if input.raw_program && endpoint.descriptor().id != "chat" {
            return Ok(None);
        }
        let has_host_system = input
            .system_message
            .as_deref()
            .is_some_and(|value| !value.is_empty());
        let prompt_leads_with_system = input
            .prompt
            .as_ref()
            .is_some_and(|prompt| prompt.leads_with_role("system").unwrap_or(false));
        let hoists_system = prompt_leads_with_system
            && endpoint.message_program_policy().is_some_and(|policy| {
                policy.hoists_leading_system_messages()
                    || (policy == MessageProgramPolicy::Responses && has_host_system)
            });
        // A dialect that moves a leading system message into its own system
        // field, or merges the host prompt into it, cannot splice the compiled
        // prompt into a reusable envelope: the message array would still open
        // with it, or the envelope's own system field would race the merge.
        // Such a node formats through the dialect's whole-body formatter, which
        // owns that placement.
        //
        // This decision belongs before the cache lookup, not inside the compile
        // closure: admission compiles an envelope while the program prompt is
        // still unknown (non-static programs have none yet), and a cache hit at
        // request time would otherwise return that envelope to a node that must
        // hoist.
        if hoists_system {
            return Ok(None);
        }
        // Whether the compiled envelope carries the host prompt in its own
        // system field (`Messages` `system`, `Responses` `instructions`). The
        // host prompt is constant for a run, so this does not vary in
        // production; it stays in the key so an envelope compiled without the
        // prompt can never be returned where the prompt belongs.
        let carries_host_system = has_host_system
            && endpoint
                .message_program_policy()
                .is_some_and(|policy| !policy.folds_host_system());
        let compile_envelope = || {
            let mut metadata_turn = input.turn.clone();
            if let Some(prepared) = input.metadata.as_ref() {
                metadata_turn.raw_tools = prepared.envelopes.raw_tools.clone();
                metadata_turn.raw_system = prepared.envelopes.raw_system.clone();
                metadata_turn.extra_body = prepared.envelopes.extra_body.clone();
            }
            let metadata_turns = [metadata_turn];
            let metadata = PreparedRequest::new(
                &input.model,
                &metadata_turns,
                input.system_message.clone(),
                None,
                credit_phase(input.phase),
                None,
                Some(&input.trace_id),
                Some(&input.trace_id),
            );
            endpoint
                .format_program_envelope(&metadata)
                .map_err(Into::into)
        };
        if let Some(prepared) = input.metadata.as_ref() {
            prepared.envelopes.get_or_compile(
                program_envelopes::EnvelopeKey {
                    endpoint: key,
                    is_warmup: input.phase == Phase::Warmup,
                    carries_host_system,
                },
                &input.model,
                input.turn.max_tokens.is_some(),
                compile_envelope,
            )
        } else {
            Ok(compile_envelope()?.map(Rc::new))
        }
    }
}

impl GraphEndpointRuntime for PreparedRunnerGraphEndpointRuntime {
    fn transport_label(&self) -> &'static str {
        self.transport_label
    }

    fn prepare_current_input(&self, input: &GraphEndpointRequest) -> Result<()> {
        let (_, key) = self.resolve_profile(input)?;
        if let (Some(current), Some(media_key)) = (
            input.current_turn_messages.as_ref(),
            self.current_media_key(input, key)?,
        ) {
            let consumption = media_key.consumption;
            current.prepare_media(media_key.clone(), |wires| {
                current_media::project(wires, consumption)
            });
            // Cold compiled-body receipt: only the admission path carries
            // prepared node metadata (and with it the frozen envelope identity
            // the final body depends on); publication-time preparation without
            // metadata only primes the media projection above. A declined
            // opt-in, an observation failure, or a formatting error caches
            // "unavailable" on the carrier — ordinary dispatch formatting (and
            // its own existing diagnostics) is preserved, never a new refusal,
            // and the outcome is never re-observed on refire.
            if let Some(metadata) = input.metadata.as_ref() {
                let endpoint = self.table.get(key)?;
                let body_key = CurrentTurnBodyKey {
                    media: media_key.clone(),
                    streaming: input.streaming,
                    envelopes: Some(metadata.envelopes.identity.clone()),
                };
                current.prepare_current_body(body_key, || {
                    let turn = input
                        .formatter_turn(
                            Some(&media_key),
                            endpoint.filters_replay_unsafe_output_items(),
                            endpoint.needs_graph_logical_text(),
                        )
                        .ok()?;
                    let turns = [turn];
                    let request = PreparedRequest::new(
                        &input.model,
                        &turns,
                        input.system_message.clone(),
                        None,
                        credit_phase(input.phase),
                        None,
                        Some(&input.trace_id),
                        Some(&input.trace_id),
                    );
                    let compiled = endpoint.compile_current_input_body(&request).ok()??;
                    let audio_duration_s = match &compiled.audio {
                        aiperf_core::endpoints::registry::RetainedInputAudio::Single(encoded) => {
                            held_wav_duration(encoded)
                        }
                        _ => None,
                    };
                    Some(PreparedCurrentBody {
                        body: Rc::new(compiled.body),
                        audio_duration_s,
                    })
                });
            }
        }
        Ok(())
    }

    fn selected_endpoint_facts(
        &self,
        input: &GraphEndpointRequest,
    ) -> Option<SelectedGraphEndpointFacts> {
        // Abstain on any resolution failure: the guard cannot establish
        // consumption for an unresolvable selection, which is not proof of no
        // consumption. The same resolution remains authoritative at the
        // node's own dispatch, where it fails under the existing rules.
        let (_, key) = self
            .resolve_profile(input)
            .inspect_err(|error| {
                tracing::debug!(
                    %error,
                    "graph consumed-output guard abstains: endpoint selection unresolved"
                );
            })
            .ok()?;
        let endpoint = self
            .table
            .get(key)
            .inspect_err(|error| {
                tracing::debug!(
                    %error,
                    "graph consumed-output guard abstains: selected endpoint missing"
                );
            })
            .ok()?;
        Some(SelectedGraphEndpointFacts {
            descriptor: endpoint.descriptor(),
            graph_input_consumption: endpoint.graph_input_consumption(),
            splices_lowered_wires: endpoint.splices_lowered_wires(),
            needs_graph_logical_text: endpoint.needs_graph_logical_text(),
        })
    }

    fn filters_replay_unsafe_output_items(&self) -> bool {
        self.default_profile_id
            .as_deref()
            .and_then(|id| self.profiles.get(id))
            .and_then(|profile| profile.keys.iter().find_map(|key| *key))
            .and_then(|key| self.table.get(key).ok())
            .is_some_and(|endpoint| endpoint.filters_replay_unsafe_output_items())
    }

    fn prepare_program(&self, input: GraphEndpointRequest) -> Result<Option<MessageProgramPolicy>> {
        self.prepare_current_input(&input)?;
        let (_, key) = self.resolve_profile(&input)?;
        let endpoint = self.table.get(key)?;
        // A token-native endpoint cannot send a node whose source planned no IDs.
        ensure_node_token_ids(endpoint, &input)?;
        self.program_envelope(&input, key)?;
        let policy = endpoint.message_program_policy();
        // Policy selects the owning compiler, never substitutes for retention.
        // The non-chat raw-program guard above stays unchanged; this compiler
        // invokes the actual structure-consuming formatter before retaining wires.
        //
        // Chat and Messages keep their shared-prefix program path
        // (`program_envelope` + `GraphPrompt::render`): compiling them here would
        // re-serialize each node's whole cumulative prompt into its own retained
        // body. Every other dialect retains what the shared endpoint compiler
        // returns for a static prompt, exactly as the dataset path does. Typed
        // current-media consumers keep their own receipt path, which projects
        // media this ordinary turn does not carry.
        if matches!(
            policy,
            Some(MessageProgramPolicy::Chat | MessageProgramPolicy::Messages)
        ) || endpoint.graph_input_consumption().is_some()
        {
            return Ok(policy);
        }
        let (Some(prompt), Some(metadata)) = (&input.prompt, &input.metadata) else {
            return Ok(policy);
        };
        if !prompt.is_static()? {
            return Ok(policy);
        }
        if metadata
            .compiled_inputs
            .borrow()
            .iter()
            .any(|entry| entry.matches(key, &input))
        {
            return Ok(policy);
        }
        let turns = input.formatter_turns(endpoint, None)?;
        let request = PreparedRequest::new(
            &input.model,
            &turns,
            input.system_message.clone(),
            None,
            credit_phase(input.phase),
            None,
            Some(&input.trace_id),
            Some(&input.trace_id),
        );
        let (mut envelope, field, wires, audio, current_turn_boundary) = match endpoint
            .compile_body_program(&request)?
        {
            aiperf_core::endpoints::registry::PreparedBodyCompilation::Messages {
                envelope,
                field,
                wires,
                audio,
                current_turn_boundary,
                ..
            } => (envelope, field, wires, audio, current_turn_boundary),
            aiperf_core::endpoints::registry::PreparedBodyCompilation::Envelope {
                body, ..
            } => {
                // The endpoint formatted the whole body (no reserved prompt
                // field), token IDs included; dispatch clones it and splices
                // nothing. Its generation cap is baked in, so the entry serves
                // only a dispatch with the same cap.
                metadata
                    .compiled_inputs
                    .borrow_mut()
                    .push(Rc::new(PreparedStaticInput {
                        endpoint: key,
                        model: input.model.clone(),
                        streaming: input.streaming,
                        phase: input.phase,
                        has_output_limit: input.turn.max_tokens.is_some(),
                        prompt: prompt.clone(),
                        body: Rc::new(body),
                        audio_duration_s: None,
                        baked_output_limit: Some(input.turn.max_tokens),
                    }));
                return Ok(policy);
            }
            aiperf_core::endpoints::registry::PreparedBodyCompilation::Dispatch => {
                return Ok(policy);
            }
        };
        let audio_duration_s = match audio {
            aiperf_core::endpoints::registry::RetainedInputAudio::Single(encoded) => {
                held_wav_duration(&encoded)
            }
            _ => None,
        };
        let aiperf_core::segment_store::body_plan::BodyPlan::Fields(fields) = &envelope else {
            return Ok(policy);
        };
        let Some((name, _)) = fields.fields().get(field) else {
            return Ok(policy);
        };
        let name = name.to_string();
        // The SAME reserved wires observed by the endpoint receipt now fill the
        // cached body that materialize dispatches. No second formatter/filter.
        envelope.fill_reserved(&name, wires)?;
        // The cached body carries the current-turn boundary so the graph
        // runtime's Responses continuation rewrite keeps the authored turn.
        if let Some(current_turn_boundary) = current_turn_boundary {
            envelope.set_current_turn_boundary(current_turn_boundary);
        }
        // Keep the ordinary output-limit slot unbound. Generation-cap changes
        // bind only that scalar at dispatch, never compile or observe media again.
        metadata
            .compiled_inputs
            .borrow_mut()
            .push(Rc::new(PreparedStaticInput {
                endpoint: key,
                model: input.model.clone(),
                streaming: input.streaming,
                phase: input.phase,
                has_output_limit: input.turn.max_tokens.is_some(),
                prompt: prompt.clone(),
                body: Rc::new(envelope),
                audio_duration_s,
                baked_output_limit: None,
            }));
        Ok(policy)
    }

    fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
        let (profile, key) = self.resolve_profile(&input)?;
        let endpoint = self.table.get(key)?;
        ensure!(
            !input.streaming_source
                || !endpoint
                    .graph_input_consumption()
                    .is_some_and(GraphInputConsumption::requires_current_input),
            "selected graph endpoint {:?} requires typed current input; streaming graph sources do not support current-media conversion; use an ordinary graph run",
            endpoint.descriptor().id,
        );
        ensure_node_token_ids(endpoint, &input)?;
        let envelope = if input.prompt.is_some() {
            self.program_envelope(&input, key)?
        } else {
            None
        };
        let compiled = input.metadata.as_ref().and_then(|metadata| {
            metadata
                .compiled_inputs
                .borrow()
                .iter()
                .find(|entry| entry.matches(key, &input))
                .cloned()
        });
        let media_key = self.current_media_key(&input, key)?;
        let turns = if compiled.is_none() && envelope.is_none() {
            input.formatter_turns(endpoint, media_key.as_ref())?
        } else {
            vec![input.turn.clone()]
        };
        let request_info = PreparedRequest::new(
            &input.model,
            &turns,
            input.system_message.clone(),
            None,
            credit_phase(input.phase),
            None,
            Some(&input.trace_id),
            Some(&input.trace_id),
        );
        // The published carrier's compiled current-body receipt applies only on
        // the exact ordinary-formatting arm it was compiled for, under the same
        // effective identity; every other arm is unchanged, and a miss keeps
        // ordinary formatting with absent metrics.
        let current_receipt = if compiled.is_none() && envelope.is_none() {
            match (input.current_turn_messages.as_ref(), media_key.as_ref()) {
                (Some(current), Some(media_key)) => {
                    current.prepared_current_body(&CurrentTurnBodyKey {
                        media: media_key.clone(),
                        streaming: input.streaming,
                        envelopes: input
                            .metadata
                            .as_ref()
                            .map(|metadata| metadata.envelopes.identity.clone()),
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        let retained_audio_duration_s = compiled
            .as_ref()
            .and_then(|entry| entry.audio_duration_s)
            .or_else(|| {
                current_receipt
                    .as_ref()
                    .and_then(|receipt| receipt.audio_duration_s)
            });
        let needs_media_suffix = compiled.is_some() || envelope.is_some();
        let (body, mut payload) = if let Some(compiled) = compiled {
            // The retained reserved wires remain unchanged; only the independent
            // generation-limit slot is filled for this firing. No JSON/media walk.
            let mut body = compiled.body.as_ref().clone();
            body.bind_request(&aiperf_core::segment_store::body_plan::RequestBindings {
                output_token_limit: turns[0].max_tokens,
            })?;
            let body = Rc::new(body);
            let payload = RequestBody::wire(body.materialize_standalone()?);
            (body, payload)
        } else {
            match envelope {
                Some(body) => {
                    let prompt = input
                        .prompt
                        .as_ref()
                        .ok_or_else(|| anyhow!("program envelope has no prompt"))?;
                    let injection = program_system_injection(endpoint, &input, prompt)?;
                    let payload = prompt.render_with_system(
                        &body,
                        &aiperf_core::segment_store::body_plan::RequestBindings {
                            output_token_limit: turns[0].max_tokens,
                        },
                        injection.as_ref(),
                    )?;
                    (body, payload)
                }
                None => {
                    if let Some(receipt) = current_receipt {
                        // The receipt body IS the ordinary body for this exact
                        // identity, compiled cold together with its observation.
                        let payload = RequestBody::wire(receipt.body.materialize_standalone()?);
                        (receipt.body, payload)
                    } else {
                        let body = endpoint.format_payload(&request_info)?;
                        let payload = RequestBody::wire(body.materialize_standalone()?);
                        (Rc::new(body), payload)
                    }
                }
            }
        };
        if needs_media_suffix
            && !matches!(
                body.as_ref(),
                aiperf_core::segment_store::body_plan::BodyPlan::Raw(_)
            )
            && let Some(digest) = input.media_uuid_digest.as_deref()
        {
            let bytes = payload.to_wire()?;
            let mut content: serde_json::Value = serde_json::from_slice(&bytes)?;
            if aiperf_workloads::dataset::request::cache_bust::suffix_json_body_media_uuids(
                &mut content,
                digest,
            ) {
                payload = aiperf_core::segment_store::body_plan::RequestBody::wire(
                    serde_json::to_vec(&content)?.into(),
                );
            }
        }
        let mut headers = endpoint.headers().clone();
        // URL-embedded credentials + an authored Authorization header refuse
        // at build — the oracle's request-construction conflict — never a
        // silent override.
        let extra_headers: aiperf_core::model::exchange::headers::HeaderList = input
            .extra_headers
            .iter()
            .flat_map(|headers| headers.iter())
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        aiperf_core::endpoints::url_auth::refuse_authored_authorization_over_url_credentials(
            &extra_headers,
            &endpoint.config().as_raw().urls,
        )?;
        headers.extend(extra_headers);
        let endpoint_path = endpoint.config().as_raw().path.clone().or_else(|| {
            if endpoint.config().streaming() {
                endpoint.descriptor().streaming_path
            } else {
                None
            }
            .or(endpoint.descriptor().endpoint_path)
            .map(str::to_owned)
        });
        let request = Request {
            uuid: input.uuid,
            // Only the authored node length is known before sending; the
            // dispatcher counts the sent body's client ISL after the response.
            input_length: input
                .authored_input_tokens
                .map(|count| usize::try_from(count).unwrap_or(usize::MAX))
                .unwrap_or_default(),
            max_output_tokens: input.max_output_tokens,
            prompt_text: None,
            body: Some(payload),
            headers,
            parameters: input.parameters,
            endpoint_path,
            streaming: endpoint.config().streaming(),
            x_correlation_id: Some(input.trace_id.clone()),
            is_final_turn: input.is_final_turn,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::TextOnly,
            cancel_after_ns: input.cancel_after_ns,
            url_index: Some(session_url_index(input.session_num, profile.url_count)),
            // Keep the existing first-policy count/skip-parse behavior when
            // typed evidence abstains. New all-image consumers must never borrow
            // a whole-program count containing ignored history. Riva owns exact
            // zero image evidence, independently of its reused FirstAudio policy.
            image_count: match media_key.as_ref().map(|key| key.consumption) {
                Some(
                    GraphInputConsumption::FirstAudio | GraphInputConsumption::FirstImageAndText,
                ) => endpoint
                    .prepared_image_count(&request_info)
                    .or(input.known_image_count),
                Some(_) => endpoint.prepared_image_count(&request_info),
                None => input.known_image_count,
            },
            // `n` is fixed by the compiled envelope, not by this dispatch, so
            // read it from the plan instead of re-decoding the serialized body.
            num_choices: body.num_choices(),
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            // The graph runtime chains Responses requests, so the cached body's
            // recorded boundary must reach the continuation rewrite.
            current_turn_boundary: body.current_turn_boundary().cloned(),
            asks_for_one_token: false,
        };
        let grpc_operation = profile
            .grpc_capture
            .map(|capture| {
                endpoint.prepare_grpc_operation(
                    &request_info,
                    &body,
                    &LayeredSegmentStore::default(),
                    &Overrides::new(),
                    request.uuid,
                    capture,
                )
            })
            .transpose()?;
        Ok(GraphEndpointDispatch {
            transport: profile.transport.clone(),
            request,
            endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
                key,
                endpoint_id: profile.endpoint_id.clone(),
            }),
            message_program_policy: endpoint.message_program_policy(),
            retained_audio_duration_s,
            input_tokens: input.authored_input_tokens,
            use_server_token_count: Some(endpoint.config().as_raw().use_server_token_count),
            grpc_operation,
        })
    }
}

/// A token-native endpoint formats the node's exact IDs; a node whose source
/// planned none cannot be sent. The refusal names both sides instead of letting
/// the dialect fail on an empty typed field.
fn ensure_node_token_ids(
    endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
    input: &GraphEndpointRequest,
) -> Result<()> {
    ensure!(
        !endpoint.descriptor().requires_raw_token_ids
            || input
                .metadata
                .as_ref()
                .is_some_and(|metadata| metadata.token_ids.is_some()),
        "graph node of trace {:?} carries no token IDs, but the selected endpoint {:?} requires raw token IDs; use a source that plans token IDs per node",
        input.trace_id,
        endpoint.descriptor().id,
    );
    Ok(())
}

/// The conversation-level system prompt placement for a spliced message array.
///
/// Only a dialect that folds the host system prompt into its message array
/// (`MessageProgramPolicy::folds_host_system`, i.e. Chat) receives an injection
/// here. `Messages` keeps the prompt in its envelope `system` field and
/// `Responses` in `instructions`, both already set by
/// `format_program_envelope`; a leading authored system message in either
/// dialect is handled by the whole-body formatter instead.
fn program_system_injection(
    endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
    input: &GraphEndpointRequest,
    prompt: &GraphPrompt,
) -> Result<Option<SystemInjection>> {
    let Some(system) = input
        .system_message
        .as_deref()
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    if !endpoint
        .message_program_policy()
        .is_some_and(MessageProgramPolicy::folds_host_system)
    {
        return Ok(None);
    }
    if prompt.leads_with_role("system")? {
        // The oracle's `_prepend_system_text` merges in every phase.
        Ok(Some(SystemInjection::MergeIntoLeading {
            system: system.to_owned(),
            list_separator: endpoint.config().as_raw().system_prompt_list_separator,
        }))
    } else {
        Ok(Some(SystemInjection::Prepend(Bytes::from(
            serde_json::to_vec(&serde_json::json!({
                "role": "system",
                "content": system,
            }))?,
        ))))
    }
}

fn session_url_index(session_num: u64, url_count: usize) -> u32 {
    debug_assert!(url_count > 0);
    u32::try_from(session_num % url_count as u64).unwrap_or(0)
}

/// The source-assigned instance slot in the rightmost `"::instance-{ordinal}"`.
/// Fresh autonomous instances use a phase-local sequence, strided across worker
/// groups (`start = worker_group_id`, `step = worker_group_count`). Controller
/// sources carry their phase-credit ordinal. Explicit warmup resumes keep the earlier
/// source identity verbatim for cache/routing continuity. This is not report
/// admission numbering, which remains a separate phase-local sequence.
/// `None` when the id carries no instance suffix (programs constructed outside
/// the trace-source contract, e.g. unit tests).
fn graph_trace_session_num(trace_id: &str) -> Option<u64> {
    let (_template, ordinal) = trace_id.rsplit_once("::instance-")?;
    if ordinal.is_empty() || !ordinal.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    ordinal.parse::<u64>().ok()
}

fn credit_phase(phase: Phase) -> CreditPhase {
    match phase {
        Phase::Warmup => CreditPhase::Warmup,
        Phase::Profiling => CreditPhase::Profiling,
    }
}

/// Immutable inputs shared by every worker-local graph backend.
pub struct GraphBackendFactoryConfig {
    /// Effective run seed; seedless request identity uses zero.
    pub run_seed: u64,
    /// Original optional run root, retained for Python-compatible sampling.
    pub rng_root: RngRoot,
    /// Authored phase index, not the profiling-only ordinal or metric phase.
    pub phase_index: usize,
    /// Stable worker-group namespace; physical worker assignment is not identity.
    pub identity_partition: Option<ModuloWorkerGroupPartition>,
    pub real_clock_anchor: RealClockAnchor,
    pub run_origin_ns: i64,
    pub model: String,
    pub default_max_tokens: usize,
    /// Bind the resolved dataset output fallback to the body's generation slot
    /// for a node that authored no per-node limit. Set only when the route
    /// lowers an authored graph, the dataset is `public`, and it authors `osl`;
    /// a recorded public dataset shares the `public` discriminator but keeps its
    /// previous body behavior.
    pub bind_default_output_tokens: bool,
    /// Verbatim conversation system prompt carried into every graph request.
    pub system_message: Option<Arc<str>>,
    pub endpoint_runtime_factory: Arc<dyn GraphEndpointRuntimeFactory>,
    pub segments: Arc<dyn SegmentStore>,
    /// A growable catalog a lazy source adds and removes per-tree layers in.
    /// When present it is authoritative: each worker re-snapshots it at trace
    /// start whenever its generation advanced, and `segments` is only the
    /// view a worker starts from.
    pub catalog: Option<SegmentCatalog>,
    pub replay_run_identity: Option<aiperf_workloads::graph::replay::ReplayRunIdentity>,
    pub metrics: MetricsConfig,
    pub phase: Phase,
    pub prefill_concurrency: Option<usize>,
    pub cancellation: Option<GraphCancellationConfig>,
    pub raw_enabled: bool,
    pub events: Arc<dyn GraphExecutionEventSink>,
    /// Config-selected per-node failure discipline. `Abort` aborts the trace on
    /// the first node failure (default); `Continue` treats a failed node as
    /// empty and drains the DAG.
    pub on_failure: OnFailure,
    /// Scenario-locked cache-bust marker configuration. `None` when the run has
    /// no `cache_bust_target`; `Some` prepends the target's marker to the first
    /// message of the selected role in every request (a per-conversation nonce
    /// on the first user message for `FirstTurnPrefix`).
    pub cache_bust: Option<GraphCacheBust>,
    /// Ignore recorded trace inter-message/inter-request delays: fire every node
    /// as soon as its inputs are ready via `ExecutorFlags::ignore_edge_delays`.
    pub ignore_trace_delays: bool,
    /// Recorded WEKA handoff node offsets anchor at the trace's profiling origin.
    pub absolute_start_offsets: bool,
    /// The recorded fixed schedule this phase replays, already scoped to the
    /// phase (never a warmup): recorded timestamps are the arrival plan, so
    /// `--ignore-trace-delays` is inert and recorded joins release at their
    /// absolute recorded instant.
    pub recorded_schedule: RecordedSchedule,
    /// The source format this run resolved (`input.metadata.format`). The
    /// static-graph terminal supplement is emitted only for the formats that
    /// accept it; see
    /// `emits_static_graph_terminal_supplement`.
    pub trace_format: String,
    /// One request-idle domain shared by every worker in this phase.
    pub phase_idle: Option<Arc<aiperf_workloads::timing::replay_idle::PhaseIdleWatchdog>>,
    /// Runtime per-tree profiling idle cap, without dataset time rewriting.
    pub trace_idle_gap_cap_seconds: Option<f64>,
    /// Frozen driver registry used for preflight before any trace-local sink exists.
    pub trace_driver: Arc<dyn TraceProgramDriverFactory>,
    /// Phase stop conditions re-evaluated at every reactive DAG child dispatch,
    /// with the coordinator-written run-state mirror they read. `None` leaves
    /// child dispatch ungated (offline/eval paths with no phase coordinator).
    pub dag_child_stop: Option<DagChildStopConfig>,
    /// Opt-in Playback Bundle v1 output directory for recorded-agent
    /// replay. `None` leaves execution behavior and timing unchanged.
    pub playback_output: Option<PathBuf>,
    /// Rooted selected-output preparation facts, present only when the run's
    /// authorized selected capture exists. Each actual worker validates scratch
    /// and binds a local producer synchronously after entering its thread;
    /// the output owner receives the validated spool before any terminal row.
    pub selected_outputs: Option<crate::kernel::selected_outputs::SelectedOutputsWorkerInput>,
    /// Bounded shard-return channel for this phase: each worker delivers its
    /// one pending output drain — or the failure that prevented a clean close —
    /// exactly once when its backend drops at placement teardown. Capacity is
    /// the requested worker width, which bounds the admitted roster. A full
    /// channel violates that one-handoff-per-worker contract.
    pub selected_shards: Option<std::sync::mpsc::SyncSender<SelectedShardHandoff>>,
}

/// One worker's terminal selected-output handoff: its owned pending drain, or
/// the failure that prevented a clean close. Failures travel on the channel so
/// the coordinator intake fails closed instead of silently publishing a run
/// that is missing a worker's rows.
pub type SelectedShardHandoff = Result<crate::kernel::output_worker::PendingOutputDrain, String>;

/// Retained-wires selection for replay-filtering dialects: each message is
/// decoded ONLY to classify its `type` (the endpoint-owned predicate,
/// `aiperf_core::endpoints::is_replay_unsafe_output_item`); retained items keep
/// their original wire bytes. A wire that fails to parse as an object is
/// retained — identical to the renderer's `is_some_and` keep-semantics.
/// Ungated: `formatter_turn` calls it on the default build's dispatch path.
fn retain_replay_safe_wires(wires: Vec<Bytes>) -> Vec<Bytes> {
    wires
        .into_iter()
        .filter(|wire| match serde_json::from_slice::<Value>(wire) {
            Ok(value) => !value
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(aiperf_core::endpoints::is_replay_unsafe_output_item),
            Err(_) => true,
        })
        .collect()
}

#[cfg(any(test, feature = "streaming"))]
pub fn materialized_graph_messages_turn(
    node_id: &str,
    prompt: &GraphPrompt,
    raw_program: bool,
    replay_filter: bool,
    cache_bust_marker: Option<&str>,
    cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget,
) -> Result<Turn> {
    if raw_program {
        // Recorded-raw prompts render verbatim from their exact compiled
        // wires (the admitted variant already carries any cache-bust marker,
        // so none is applied here); no Value decode, no double marking. When
        // the selected dialect filters replay-unsafe output items
        // (Responses), that endpoint-owned selection runs first and retained
        // items keep their original bytes.
        let wires = prompt
            .message_wires()
            .with_context(|| format!("emitting graph prompt wires for node {node_id:?}"))?;
        return Ok(Turn {
            lowered: Some(
                if replay_filter {
                    retain_replay_safe_wires(wires)
                } else {
                    wires
                }
                .into_iter()
                .collect(),
            ),
            ..Turn::default()
        });
    }
    let mut raw_messages: Vec<Value> = serde_json::from_slice(&prompt.message_array()?)
        .with_context(|| format!("decoding graph prompt for node {node_id:?}"))?;
    // Idempotent injection keeps accumulated requests on one cache-bust prefix.
    if let Some(marker) = cache_bust_marker {
        let _ = prepend_cache_bust_marker(&mut raw_messages, marker, cache_bust_target);
    }
    Ok(Turn {
        raw_messages: Some(raw_messages),
        ..Turn::default()
    })
}

// Issuance cannot ride on Record: first-token facts may precede terminals,
// and cancelled or failed nodes can finish without a native terminal record.
// The ordered event and the dispatch permit carry the same observation.
struct GraphNodeIssueEventEmitter {
    events: Arc<dyn GraphExecutionEventSink>,
    worker_id: usize,
}

impl GraphNodeIssueObserver for GraphNodeIssueEventEmitter {
    fn on_issue(
        &self,
        info: &NodeDispatchInfo,
        observation: GraphNodeIssueObservation,
    ) -> Result<(), GraphPolicyError> {
        self.events
            .emit(GraphExecutionEvent::NodeIssued {
                trace_id: info.trace_id.clone(),
                node_id: info.node_id.clone(),
                issue: Some(GraphNodeIssueAssociation {
                    worker_id: self.worker_id,
                    observation,
                }),
            })
            .map_err(|error| GraphPolicyError::Other(error.to_string()))
    }
}

/// Build the live driver's node-policy chain for one placement worker.
///
/// Each worker draws cancellation from its own indexed split of the phase root
/// so adding a worker cannot perturb another worker's decisions, refuses a zero
/// prefill pool, and reports wire issuance through the ordered event sink.
pub fn worker_node_policy_chain(
    prefill_concurrency: Option<usize>,
    cancellation: Option<GraphCancellationConfig>,
    dag_child_stop: Option<DagChildStopConfig>,
    events: &Arc<dyn GraphExecutionEventSink>,
    worker_id: usize,
    clock: Rc<dyn Clock>,
) -> Result<NodePolicyChain, GraphPlacementError> {
    let cancellation = cancellation
        .map(|cancellation| {
            let worker_index = u64::try_from(worker_id)
                .map_err(|_| GraphPlacementError("graph worker index exceeds u64".to_string()))?;
            Ok::<_, GraphPlacementError>(GraphCancellationConfig {
                rng_root: cancellation
                    .rng_root
                    .derive_indexed_root(namespace::GRAPH_NODE_CANCELLATION_WORKER, worker_index),
                ..cancellation
            })
        })
        .transpose()?;
    build_node_policy_chain(NodePolicyChainInputs {
        prefill_concurrency,
        prefill_validation: PrefillConcurrencyValidation::RejectZero,
        cancellation,
        dag_child_stop,
        // Installed for every graph phase, not only a request-capped one: the
        // coordinator counts sends on dispatch, so without this event an
        // uncapped phase's `expected_nodes` never leaves zero and every node
        // terminal is rejected as an excess.
        issue_observer: Some(Arc::new(GraphNodeIssueEventEmitter {
            events: events.clone(),
            worker_id,
        }) as Arc<dyn GraphNodeIssueObserver>),
        clock,
    })
    .map_err(|error| GraphPlacementError(error.to_string()))
}

/// Native runner factory installed into whole-trace placement.
pub struct GraphBackendFactory {
    config: GraphBackendFactoryConfig,
}

impl GraphBackendFactory {
    pub fn new(config: GraphBackendFactoryConfig) -> Self {
        Self { config }
    }
}

impl TracePlacementFactory for GraphBackendFactory {
    fn create_backend(
        &self,
        worker_id: usize,
        clock: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, GraphPlacementError> {
        // A thread-per-core worker gets `None` and reconstructs a `RealClock`
        // bound to its own reactor; the single-reactor inline placement injects
        // the run's clock (the `SimClock` under a virtual run) so node sleeps are
        // virtual-time events, not real timerfd sleeps.
        let clock: Rc<dyn Clock> =
            clock.unwrap_or_else(|| RealClock::from_anchor(self.config.real_clock_anchor));
        let endpoint_runtime = self
            .config
            .endpoint_runtime_factory
            .prepare_worker(clock.clone(), self.config.run_origin_ns, &self.config.model)
            .map_err(|error| GraphPlacementError(error.to_string()))?;
        tracing::debug!(
            worker_id,
            transport = endpoint_runtime.transport_label(),
            "prepared graph worker endpoint runtime"
        );

        let (policies, prefill_slots) = worker_node_policy_chain(
            self.config.prefill_concurrency,
            self.config.cancellation,
            self.config.dag_child_stop.clone(),
            &self.config.events,
            worker_id,
            clock.clone(),
        )?
        .into_parts();
        let node_policy = (!policies.is_empty())
            .then(|| Rc::new(CompositeNodeDispatchPolicy::new(policies)) as Rc<_>);

        let observer = Rc::new(NativeMetricsObserver::new(
            clock.clone(),
            self.config.run_origin_ns,
            self.config.metrics.clone(),
        ));
        let phase_replay_timers = self
            .config
            .phase_idle
            .as_ref()
            .map(|phase| {
                phase.worker(worker_id).ok_or_else(|| {
                    GraphPlacementError("graph worker is outside the phase idle roster".to_owned())
                })
            })
            .transpose()?;
        let idle_observer = self.config.phase_idle.as_ref().map(|phase| {
            Rc::new(
                aiperf_workloads::timing::replay_idle::PhaseIdleRequestObserver::new(
                    phase.clone(),
                    clock.clone(),
                    self.config.run_origin_ns,
                ),
            ) as Rc<dyn RequestObserver>
        });
        let request_observer: Rc<dyn RequestObserver> = match &idle_observer {
            Some(idle) => Rc::new(aiperf_core::dispatch::observer::ObserverTee::new(vec![
                observer.clone(),
                idle.clone(),
            ])),
            None => observer.clone(),
        };
        let context_overflow_substrings: Arc<[String]> =
            aiperf_workloads::agentx::scenario::context_overflow_substrings_from_environment()
                .into();
        // Each worker builds its own local three-handle selected-output
        // processor from the sendable preparation facts AFTER entering its
        // thread (this runs on the worker's reactor for thread-per-core
        // placements). No processor, spool, lock, or payload is shared.
        let selected_outputs = self
            .config
            .selected_outputs
            .as_ref()
            .map(|input| input.prepare_processor())
            .transpose()
            .map_err(|error| {
                GraphPlacementError(format!("preparing selected outputs processor: {error}"))
            })?;
        // Least-loaded routing assigns physical workers by response timing.
        // Only the stable partition belongs in logical request coordinates.
        let request_identity_scope = request_identity::source_scope(
            self.config.run_seed,
            self.config.phase_index,
            self.config.identity_partition,
        );
        Ok(Rc::new(GraphWorkerBackend {
            request_identity_scope,
            clock,
            endpoint_runtime,
            materializer: Rc::new(SegmentItemsMaterializer::new(self.config.segments.clone())),
            segments: self.config.segments.clone(),
            catalog: self.config.catalog.clone(),
            catalog_view: RefCell::new(None),
            replay_run_identity: self.config.replay_run_identity.clone(),
            observer,
            request_observer,
            idle_observer,
            pending_reports: RefCell::new(HashMap::new()),
            phase: self.config.phase,
            worker_id,
            model: self.config.model.clone(),
            default_max_tokens: self.config.default_max_tokens,
            bind_default_output_tokens: self.config.bind_default_output_tokens,
            system_message: self.config.system_message.clone(),
            run_origin_ns: self.config.run_origin_ns,
            raw_enabled: self.config.raw_enabled,
            events: self.config.events.clone(),
            node_policy,
            on_failure: self.config.on_failure,
            cache_bust: self.config.cache_bust.clone(),
            ignore_trace_delays: self.config.ignore_trace_delays,
            absolute_start_offsets: self.config.absolute_start_offsets,
            recorded_schedule: self.config.recorded_schedule,
            trace_format: self.config.trace_format.clone(),
            phase_replay_timers,
            trace_idle_gap_cap_seconds: self.config.trace_idle_gap_cap_seconds,
            trace_driver: self.config.trace_driver.clone(),
            prefill_slots,
            dag_think_rng_root: self.config.rng_root,
            next_session: Cell::new(0),
            next_execution: Cell::new(0),
            cancelled: Cell::new(false),
            truncated: Cell::new(false),
            active: RefCell::new(HashMap::new()),
            playback_output: self.config.playback_output.clone(),
            context_overflow_substrings,
            selected_outputs,
            selected_shards: self.config.selected_shards.clone(),
        }))
    }
}

pub struct GraphWorkerBackend {
    request_identity_scope: aiperf_core::dispatch::identity::IdentityScope,
    clock: Rc<dyn Clock>,
    endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    materializer: Rc<SegmentItemsMaterializer>,
    segments: Arc<dyn SegmentStore>,
    /// The phase's growable segment catalog, when a lazy source owns one.
    /// See [`GraphWorkerBackend::trace_segments`].
    catalog: Option<SegmentCatalog>,
    /// This worker's latest snapshot of `catalog`, and its generation.
    catalog_view: RefCell<Option<CatalogView>>,
    replay_run_identity: Option<aiperf_workloads::graph::replay::ReplayRunIdentity>,
    /// One measurement observer for the worker's whole run, shared by every
    /// trace's sink. Records are uuid-keyed and drained on terminal, so concurrent
    /// traces stay isolated. This avoids constructing a fresh `MetricsAccumulator`
    /// and `ColumnStore` (and cloning `MetricsConfig`) per trace, which dominated
    /// per-trace allocation on the graph hot path. It mirrors the scheduled path's
    /// per-worker `WorkerMeasurement`.
    observer: Rc<NativeMetricsObserver>,
    request_observer: Rc<dyn RequestObserver>,
    idle_observer: Option<Rc<dyn RequestObserver>>,
    pending_reports: RefCell<HashMap<String, GraphPendingTraceReports>>,
    phase: Phase,
    worker_id: usize,
    model: String,
    default_max_tokens: usize,
    /// Bind the resolved dataset output fallback to the body's generation slot
    /// for a node that authored no per-node limit. Set only when the route
    /// lowers an authored graph, the dataset is `public`, and it authors `osl`;
    /// the file route and recorded routes keep their previous body behavior.
    bind_default_output_tokens: bool,
    /// Verbatim conversation system prompt carried into every graph request.
    system_message: Option<Arc<str>>,
    run_origin_ns: i64,
    raw_enabled: bool,
    events: Arc<dyn GraphExecutionEventSink>,
    node_policy: Option<Rc<dyn NodeDispatchPolicy>>,
    on_failure: OnFailure,
    cache_bust: Option<GraphCacheBust>,
    ignore_trace_delays: bool,
    absolute_start_offsets: bool,
    recorded_schedule: RecordedSchedule,
    /// The source format this run resolved. Gates the static-graph terminal
    /// supplement; see `emits_static_graph_terminal_supplement`.
    trace_format: String,
    phase_replay_timers: Option<Rc<aiperf_workloads::timing::replay_idle::PhaseReplayTimers>>,
    /// Runtime per-tree profiling idle cap, without dataset time rewriting.
    trace_idle_gap_cap_seconds: Option<f64>,
    trace_driver: Arc<dyn TraceProgramDriverFactory>,
    prefill_slots: Option<Rc<SlotPool>>,
    dag_think_rng_root: RngRoot,
    next_session: Cell<u64>,
    next_execution: Cell<u64>,
    cancelled: Cell<bool>,
    /// Sticky sending-cutoff latch for this worker. A trace admitted from the
    /// queue after the cutoff has no per-trace backend yet, so the latch lives
    /// here and is applied when that backend is created.
    truncated: Cell<bool>,
    active: RefCell<HashMap<u64, ActiveGraphTrace>>,
    /// Opt-in Playback Bundle v1 output directory for recorded-agent
    /// replay. `None` leaves execution behavior and timing unchanged.
    playback_output: Option<PathBuf>,
    /// Context-overflow classification allowlist, resolved from
    /// `AIPERF_AGENTX_CONTEXT_OVERFLOW_SUBSTRINGS` once per worker (the same
    /// construction-cadence resolution `RunCapture::new` uses). Consulted only
    /// on failed WARMUP-phase node terminals.
    context_overflow_substrings: Arc<[String]>,
    /// This worker's local selected-output processor, built from sendable
    /// preparation facts when the worker thread started. It consumes the
    /// original flat response text at each trace's terminal join — before any
    /// native record retention, event fanout, or reply move can clone or lose
    /// it. Only closed drain custody leaves at worker teardown (see `Drop`).
    selected_outputs: Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    /// Bounded return channel for this worker's one terminal handoff.
    selected_shards: Option<std::sync::mpsc::SyncSender<SelectedShardHandoff>>,
}

impl Drop for GraphWorkerBackend {
    /// A placement tears its workers down only after every admitted trace has
    /// reached a terminal state, so backend teardown is the worker's
    /// recording-complete boundary: close the local producer and transfer its
    /// pending drain (or the failure that prevented a clean close) to the
    /// coordinator intake. A disconnected intake has already failed; a full
    /// intake violates the one-handoff-per-worker bound. Log either without
    /// retrying; the join-side census rejects a missing handoff.
    fn drop(&mut self) {
        let Some(shards) = &self.selected_shards else {
            return;
        };
        let Some(selected) = &self.selected_outputs else {
            return;
        };
        let handoff = selected
            .close_shard()
            .map_err(|error| format!("closing selected outputs worker producer: {error}"));
        if let Err(error) = shards.try_send(handoff) {
            tracing::error!(
                worker_id = self.worker_id,
                "selected outputs shard intake unavailable at worker teardown: {error}"
            );
        }
    }
}

struct GraphPendingTraceReports {
    sink: Rc<EngineGraphSink>,
    finalization: Option<GraphTraceReportFinalization>,
}

struct GraphTraceReportFinalization {
    opened_driver: Option<Box<dyn TraceProgramDriver>>,
    is_recorded_program: bool,
    profiling_trace_id: String,
    profiling_trajectory_id: String,
    profile_started_ns: Option<i64>,
    profile_ended_ns: Option<i64>,
    staged_supplement: Option<TraceTerminalSupplement>,
    execution: Result<TraceCompletion, TraceError>,
    /// Whether a stop condition truncated this trace. Distinguishes a cutoff
    /// from an abort, a cancellation, or a normal drain for the branch tally.
    truncated: bool,
}

#[derive(Clone)]
enum ActiveGraphTrace {
    Driver {
        abort: AbortHandle,
        /// The trace's executor backend, so the sending-cutoff latch reaches a
        /// staged driver's fresh per-stage contexts. `None` while the driver is
        /// being opened, before the backend exists.
        backend: Option<Rc<LocalGraphTraceExecutionBackend<OpenAiChatMessage>>>,
    },
    Graph {
        backend: Rc<LocalGraphTraceExecutionBackend<OpenAiChatMessage>>,
        sink: Rc<EngineGraphSink>,
    },
}

struct ActiveGraphTraceLifecycle<'a> {
    active: &'a RefCell<HashMap<u64, ActiveGraphTrace>>,
    lifecycle_id: u64,
}

impl Drop for ActiveGraphTraceLifecycle<'_> {
    fn drop(&mut self) {
        let entry = self.active.borrow_mut().remove(&self.lifecycle_id);
        if let Some(ActiveGraphTrace::Graph { backend, .. }) = entry {
            let _ = backend.cancel_inflight();
        }
    }
}

/// Whether a static-graph program's terminal supplement is emitted for a run
/// whose resolved source `format` is this one.
///
/// The supplement carries only loader-stamped prefix-cache block totals.
/// `generated_agent` and `weka_trace` are accepted to report them: the pinned
/// oracle emits `theoretical_prefix_cache_hit` for WEKA replays, and
/// both formats lower to the same static-graph program and stamp the same
/// loader metadata. The remaining recorded-trace formats (Dynamo,
/// AIPerf-trace, AgentX replay) still do not emit this supplement; widening it
/// to them is a separate product decision that needs its own design and
/// coverage.
fn emits_static_graph_terminal_supplement(format: &str) -> bool {
    matches!(format, "generated_agent" | "weka_trace")
}

#[async_trait(?Send)]
impl TracePlacement for GraphWorkerBackend {
    /// Worker-scope census entry used by the placement control channel:
    /// shared, root-owned structures are labelled, not re-walked.
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.record_worker_scope_memory(tracker);
    }

    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if self.cancelled.get()
            || cancellation
                .as_ref()
                .is_some_and(aiperf_workloads::graph::execution::TraceCancellation::is_cancelled)
        {
            return Err(TraceError::Cancelled(
                "graph trace was cancelled before opening its driver".into(),
            ));
        }
        // Driver capability preflight precedes per-trace sink construction. Future
        // environment provisioning uses this same frozen registry before any
        // workspace or sandbox exists.
        self.trace_driver
            .capabilities(&program.driver)
            .map_err(|error| TraceError::Other(error.to_string()))?;
        let execution_id = self.next_execution.get();
        let lifecycle_id = execution_id | (1_u64 << 63);
        self.next_execution.set(execution_id.saturating_add(1));
        // Resolved once per trace: the trace keeps this store and materializer
        // to its end, so a layer removed from the catalog meanwhile stays
        // readable for it (see `trace_segments`).
        let (segments, materializer) = self.trace_segments()?;
        let trace_warmup = (!program.is_static_graph_program())
            .then(|| program.warmup.clone())
            .flatten();
        let is_recorded_program = program.driver.kind == "recorded_replay";
        let mut opened_driver = None;
        let mut open_error: Option<TraceError> = None;
        let mut is_staged_driver = false;
        let mut driver_trace = None;
        let mut driver_invocation = None;
        let is_static_graph = program.is_static_graph_program();
        let program = if is_static_graph {
            program
        } else {
            driver_trace = Some(TraceIdentity {
                run_id: self.run_origin_ns.to_string(),
                trajectory_id: format!("{}::trajectory", program.profiling.trace.id),
                trace_id: program.profiling.trace.id.clone(),
            });
            let trace = driver_trace.as_ref().ok_or_else(|| {
                TraceError::Other("graph trace lost its driver identity before open".into())
            })?;
            driver_invocation = self.replay_run_identity.as_ref().map(|run_identity| {
                TraceAgentInvocationContext::from_replay_label(
                    run_identity.label(),
                    trace,
                    execution_id,
                )
            });
            let mut driver = self
                .trace_driver
                .create(
                    WorkerIdentity {
                        worker_id: self.worker_id,
                    },
                    trace,
                    &program.driver,
                )
                .map_err(|error| TraceError::Other(error.to_string()))?;
            is_staged_driver = driver.stage_bound().is_some();
            let (abort, registration) = AbortHandle::new_pair();
            self.active.borrow_mut().insert(
                lifecycle_id,
                ActiveGraphTrace::Driver {
                    abort: abort.clone(),
                    backend: None,
                },
            );
            let driver_open_lifecycle = ActiveGraphTraceLifecycle {
                active: &self.active,
                lifecycle_id,
            };
            let driver_context = driver_invocation.as_ref().map_or_else(
                || TraceDriverContext::metadata_only(trace),
                |invocation| {
                    TraceDriverContext::for_execution(
                        trace,
                        &self.clock,
                        segments.as_ref(),
                        invocation,
                    )
                },
            );
            let opened = std::panic::AssertUnwindSafe(run_driver_operation(
                Abortable::new(driver.open(&program, &driver_context), registration),
                abort,
                cancellation.as_ref(),
            ))
            .catch_unwind()
            .await
            .unwrap_or_else(|_| {
                Ok(Err(TraceDriverError::new(
                    "graph trace driver panicked during open",
                )))
            });
            match opened {
                Ok(Ok(())) => {
                    drop(driver_open_lifecycle);
                    opened_driver = Some(driver);
                }
                Ok(Err(error)) => {
                    let cleanup = std::panic::AssertUnwindSafe(driver.abort_open())
                        .catch_unwind()
                        .await
                        .unwrap_or_else(|_| {
                            Err(TraceDriverError::new("graph driver open rollback panicked"))
                        });
                    let message = match cleanup {
                        Ok(()) => error.to_string(),
                        Err(cleanup) => {
                            format!("{error}; graph driver open rollback also failed: {cleanup}")
                        }
                    };
                    // Keep the actual opening cause while retaining rollback
                    // failure independently of provider/report classification.
                    open_error = Some(if error.is_tool_environment() {
                        TraceError::ToolEnvironment {
                            stage: ToolEnvironmentStage::Start,
                            message,
                        }
                    } else {
                        TraceError::Other(message)
                    });
                }
                Err(_) => {
                    let cleanup = std::panic::AssertUnwindSafe(driver.abort_open())
                        .catch_unwind()
                        .await
                        .unwrap_or_else(|_| {
                            Err(TraceDriverError::new("graph driver open rollback panicked"))
                        });
                    let message = match cleanup {
                        Ok(()) => "graph trace driver was cancelled during open".into(),
                        Err(error) => format!(
                            "graph trace driver was cancelled during open; rollback failed: {error}"
                        ),
                    };
                    return Err(TraceError::Cancelled(message));
                }
            }
            let mut static_program = GraphTraceProgram::static_graph(program.profiling.clone());
            static_program.report_session_num = program.report_session_num;
            static_program.request_identity = program.request_identity.clone();
            static_program
        };
        let plan = &program.profiling;
        let profiling_trace_id = plan.trace.id.clone();
        let profiling_trajectory_id = format!("{}::trajectory", profiling_trace_id);
        // A continued session keeps its wire identity (correlation id, cache-bust
        // marker, routing ordinal) while this trace keeps a unique bookkeeping id.
        let wire_identity = program.wire_identity();
        let tool_dispatcher = opened_driver
            .as_ref()
            .and_then(|driver| driver.tool_dispatcher());
        if self.cancelled.get()
            || cancellation
                .as_ref()
                .is_some_and(aiperf_workloads::graph::execution::TraceCancellation::is_cancelled)
        {
            let mut message = format!(
                "graph trace {:?} was rejected after worker cancellation",
                plan.trace.id
            );
            if let Some(mut driver) = opened_driver {
                let cleanup = std::panic::AssertUnwindSafe(self.close_driver(driver.as_mut()))
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| {
                        Err(TraceError::Other(
                            "graph trace driver cleanup panicked".into(),
                        ))
                    });
                if let Err(cleanup) = cleanup {
                    message.push_str(&format!("; driver cleanup also failed: {cleanup}"));
                }
            }
            return Err(TraceError::Cancelled(message));
        }
        // Source identity continues to select routing and execution-instance
        // state. Its packed fallback is only for programs constructed outside
        // the trace-source identity contract, not the run's report numbering.
        let session_num = graph_trace_session_num(wire_identity).unwrap_or_else(|| {
            let local_session = self.next_session.get();
            self.next_session.set(local_session.saturating_add(1));
            (self.worker_id as u64)
                .checked_shl(48)
                .unwrap_or(0)
                .saturating_add(local_session)
        });
        let report_session_num = program.report_session_num.unwrap_or(session_num);
        let terminal_nodes = terminal_graph_nodes(plan);
        // Mint the per-conversation cache-bust marker once for this trace
        // instance; every node dispatched for it shares the marker, so the
        // injected prefix is byte-stable across the conversation's turns. The
        // warmup-isolation targets only apply inside the warmup phase.
        let cache_bust_marker = self
            .cache_bust
            .as_ref()
            .filter(|cache_bust| {
                !matches!(
                    cache_bust.target,
                    aiperf_workloads::input::graph_input::CacheBustTarget::WarmupIsolationSystem
                        | aiperf_workloads::input::graph_input::CacheBustTarget::WarmupIsolationFirstTurn
                ) || self.phase == Phase::Warmup
            })
            .and_then(|cache_bust| cache_bust.marker(wire_identity));
        let observer = self.observer.clone();
        let branch_roster = build_branch_roster(&plan.graph);
        let mut branch_outcomes: HashMap<String, BranchSessionOutcome> = HashMap::new();
        for entry in branch_roster.values() {
            let outcome = branch_outcomes
                .entry(entry.session.clone())
                .or_insert_with(|| BranchSessionOutcome {
                    depth: entry.depth,
                    ..BranchSessionOutcome::default()
                });
            // Session-level flags OR across the session's nodes: `delayed` is
            // stamped on the session's first turn, so no single node necessarily
            // carries it.
            outcome.delayed |= entry.delayed;
        }
        let (playback_capture, playback_capture_failure) =
            if is_recorded_program && self.playback_output.is_some() {
                match playback_capture::RecordedReplayPlaybackCapture::attach_and_start(
                    self.clock.clone(),
                    aiperf_results::playback::capture::CaptureBudget::default(),
                ) {
                    Ok(capture) => (Some(capture), None),
                    Err(_) => (None, Some(PlaybackArtifactFailure::CaptureFailed)),
                }
            } else {
                (None, None)
            };
        let sink = EngineGraphSink::into_owned(EngineGraphSink {
            request_ids: request_identity::NodeRequestIdentities::new(
                self.request_identity_scope.clone(),
            ),
            owner: RefCell::new(std::rc::Weak::new()),
            reports: report_tasks::GraphTraceReports::default(),
            idle_observer: self.idle_observer.clone(),
            clock: self.clock.clone(),
            endpoint_runtime: self.endpoint_runtime.clone(),
            trace_id: plan.trace.id.clone(),
            request_identity: program.request_identity.clone(),
            nodes: RefCell::new(
                trace_warmup
                    .iter()
                    .map(|warmup| &warmup.graph)
                    .chain(std::iter::once(&plan.graph))
                    .flat_map(|graph| {
                        graph.nodes.iter().filter_map(move |(node_id, node)| {
                            node.as_llm()
                                .map(|node| (node_id.clone(), BoundGraphNode::bind(graph, node)))
                        })
                    })
                    .collect(),
            ),
            reply_tokens: RefCell::new(HashMap::new()),
            prepared_metadata: RefCell::new(HashMap::new()),
            consumed_output_refusals: RefCell::new(HashMap::new()),
            envelope_specs: program_envelopes::EnvelopeSpecs::default(),
            prompt_variants: RefCell::new(Vec::new()),
            segments: segments.clone(),
            observer,
            request_observer: self.request_observer.clone(),
            phase: self.phase,
            worker_id: self.worker_id,
            session_num,
            report_session_num,
            model: self.model.clone(),
            default_max_tokens: self.default_max_tokens,
            bind_default_output_tokens: self.bind_default_output_tokens,
            system_message: self.system_message.clone(),
            run_origin_ns: self.run_origin_ns,
            raw_enabled: self.raw_enabled,
            selected_outputs: self.selected_outputs.clone(),
            terminal_nodes: RefCell::new(terminal_nodes),
            branch_roster,
            branch_outcomes: RefCell::new(branch_outcomes),
            branch_activated_nodes: RefCell::new(HashSet::new()),
            branch_dispatched_nodes: RefCell::new(HashSet::new()),
            suspended_joins: RefCell::new(HashSet::new()),
            parents_suspended: Cell::new(0),
            parents_resumed: Cell::new(0),
            graphs_admitted: Cell::new(0),
            graphs_completed_to_end: Cell::new(0),
            failed_nodes: RefCell::new(HashSet::new()),
            events: self.events.clone(),
            cache_bust_marker,
            cache_bust_target: self
                .cache_bust
                .as_ref()
                .map(|cache_bust| cache_bust.target)
                .unwrap_or(aiperf_workloads::input::graph_input::CacheBustTarget::FirstTurnPrefix),
            cache_bust_media_uuids: self
                .cache_bust
                .as_ref()
                .is_some_and(|cache_bust| cache_bust.media_uuids),
            tool_dispatcher: RefCell::new(tool_dispatcher),
            arrivals: Cell::new(0),
            terminal_records: Cell::new(0),
            profiling_records: Cell::new(0),
            replay_calls: Rc::new(RefCell::new(Vec::new())),
            replay_tools: Rc::new(RefCell::new(Vec::new())),
            replay_warmup: RefCell::new(None),
            replay_warmup_ordinal: Cell::new(None),
            prefix_cache_blocks: RefCell::new(
                aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator::new(),
            ),
            context_overflow_substrings: self.context_overflow_substrings.clone(),
            playback_capture: RefCell::new(playback_capture),
            playback_capture_failure: Cell::new(playback_capture_failure),
        });
        for (graph, phase) in trace_warmup
            .iter()
            .map(|warmup| (&warmup.graph, Phase::Warmup))
            .chain(std::iter::once((&plan.graph, self.phase)))
        {
            sink.prepare_prompt_variant(graph, phase);
        }
        for graph in trace_warmup
            .iter()
            .map(|warmup| &warmup.graph)
            .chain(std::iter::once(&plan.graph))
        {
            sink.prepare_static_requests(graph);
        }
        // Static graph programs never pass through the staged driver's
        // configure_stage; form the consumed-output verdicts here for exactly
        // the graph this trace will dispatch (a static program has no
        // trace-local warmup, so the verdicts can only cover the dispatching
        // graph). Non-static programs — a staged driver's trace, or a
        // recorded replay whose warmup runs before any stage install — keep
        // per-stage formation in configure_stage or abstain: the accepted
        // under-refusal residual, never a profiling-graph verdict applied to
        // a warmup dispatch.
        if is_static_graph {
            sink.prepare_consumed_output_refusals(&plan.graph);
        }
        let mut local =
            LocalGraphTraceExecutionBackend::new(self.clock.clone(), materializer, sink.clone())
                .with_dag_think_rng_root(self.dag_think_rng_root);
        local = local.with_executor_flags(ExecutorFlags {
            // A recorded fixed schedule is driven by timestamps, so the
            // ignore-delays opt-out is inert under it (oracle
            // `_ignore_trace_delays_effective`). Both the recorded-timeline
            // floor and that inert opt-out are profiling-only: the phase's
            // recorded schedule is `Off` for a warmup phase, which keeps its
            // own edge timing.
            ignore_edge_delays: self.ignore_trace_delays
                && !self.recorded_schedule.is_fixed_schedule(),
            absolute_start_offsets: self.absolute_start_offsets,
            recorded_schedule: self.recorded_schedule,
            trace_idle_gap_cap_ms: self.trace_idle_gap_cap_seconds.map(|s| s * 1000.0),
            ..Default::default()
        });
        if let Some(timers) = &self.phase_replay_timers {
            local = local.with_phase_replay_timers(timers.clone());
        }
        if let Some(limit) = program.driver.request_limit() {
            let mut policies: Vec<Rc<dyn NodeDispatchPolicy>> = vec![Rc::new(
                aiperf_workloads::graph::policy::RequestLimitNodePolicy::new(limit),
            )];
            policies.extend(self.node_policy.iter().cloned());
            local = local.with_node_policy(Rc::new(CompositeNodeDispatchPolicy::new(policies)));
        } else if let Some(policy) = &self.node_policy {
            local = local.with_node_policy(policy.clone());
        }
        // `Continue` treats a failed node as empty so the DAG can drain.
        let node_failure: Rc<dyn NodeFailurePolicy> = match self.on_failure {
            OnFailure::Abort => Rc::new(AbortTraceNodeFailurePolicy),
            OnFailure::Continue => Rc::new(ResilientNodeFailurePolicy),
        };
        local = local.with_node_failure(node_failure);
        let local = Rc::new(local);
        // A cutoff latched before this trace's backend existed — a queued trace
        // admitted after the control arm ran, or one still opening its driver —
        // must reach the contexts this trace builds next.
        if self.truncated.get() {
            local.truncate_inflight()?;
        }
        self.active.borrow_mut().insert(
            execution_id,
            ActiveGraphTrace::Graph {
                backend: local.clone(),
                sink: sink.clone(),
            },
        );
        let execution_lifecycle = ActiveGraphTraceLifecycle {
            active: &self.active,
            lifecycle_id: execution_id,
        };
        let profile_started_ns = Cell::new(None);
        let profile_ended_ns = Cell::new(None);
        let mut staged_supplement = None;
        let result = match open_error {
            Some(error) => Err(error),
            None => {
                std::panic::AssertUnwindSafe(async {
                    if let Some(warmup) = trace_warmup {
                        local
                            .execute_static_trace(
                                warmup,
                                Phase::Warmup,
                                TraceSubphase::Warmup,
                                cancellation.clone(),
                            )
                            .await?;
                    }
                    profile_started_ns.set(Some(self.clock.now_ns()));
                    let result = if is_staged_driver {
                        let driver = opened_driver.as_mut().ok_or_else(|| {
                            TraceError::Other("staged graph trace lost its opened driver".into())
                        })?;
                        let trace = driver_trace.as_ref().ok_or_else(|| {
                            TraceError::Other("staged graph trace lost its driver identity".into())
                        })?;
                        let context = driver_invocation.as_ref().map_or_else(
                            || TraceDriverContext::metadata_only(trace),
                            |invocation| {
                                TraceDriverContext::for_execution(
                                    trace,
                                    &self.clock,
                                    segments.as_ref(),
                                    invocation,
                                )
                            },
                        );
                        let (supplement, completion) = self
                            .execute_staged_driver(
                                &local,
                                sink.as_ref(),
                                driver.as_mut(),
                                context,
                                lifecycle_id,
                                cancellation.as_ref(),
                            )
                            .await?;
                        staged_supplement = Some(supplement);
                        Ok(completion)
                    } else {
                        // The phase's own graph is `program.profiling` even when
                        // the phase is warmup: `program.warmup` is the trace-local
                        // warmup that ran above, not this phase's traffic. The
                        // subphase stays `Profiling` whatever the phase, because
                        // it is the trace's record partition, not the run phase:
                        // the terminal capture emits records and replay calls, the
                        // node task emits first tokens and the executor keeps its
                        // flat fast path only for `Profiling`. Naming `Warmup` here
                        // for a warmup phase would drop every record that phase
                        // produces. The run phase travels separately as `phase`,
                        // and the prefix-cache accumulator keys on it, so a warmup
                        // phase's terminal blocks still land under `warmup`.
                        let static_result = local
                            .execute_static_trace(
                                program.profiling,
                                self.phase,
                                TraceSubphase::Profiling,
                                cancellation.clone(),
                            )
                            .await;
                        // A static-graph program (for example `generated_agent`)
                        // opens no driver, so without this its terminal facts
                        // never reach the phase fold. The only fact it carries is
                        // the loader-stamped prefix-cache block totals its nodes
                        // accumulated, which the report's theoretical prefix-cache
                        // accumulator reads from this supplement. Emitting only
                        // when blocks exist keeps a static graph whose nodes carry
                        // no loader metadata inert. The kind names the program
                        // truthfully: the replay-artifact and replay-fold
                        // consumers select `recorded_replay` traces, never this.
                        // `is_static_graph` is load-bearing here, not defensive.
                        // This `else` branch is also where a non-staged driver
                        // runs: `stage_bound` defaults to `None` and only test
                        // drivers override it, so a recorded-replay program
                        // reaches this branch too. The supplement below is chosen
                        // by `.or(replay_supplement)`, which keeps the first
                        // `Some` and discards the second, so emitting here for a
                        // recorded-replay program would silently drop its replay
                        // measurements and relabel the trace `static_graph`.
                        // Guarding on the program shape rather than on "the blocks
                        // happen to be empty" makes that unreachable instead of
                        // merely unlikely.
                        //
                        // The format gate is separate from the program-shape gate:
                        // every recorded-trace format lowers to this same
                        // static-graph program and stamps the same loader metadata,
                        // but their owning metrics record accepts emission for
                        // `generated_agent` and `weka_trace` only. See
                        // `emits_static_graph_terminal_supplement`.
                        if is_static_graph
                            && emits_static_graph_terminal_supplement(&self.trace_format)
                            && let Ok(completion) = static_result
                            && let Some(blocks) =
                                prefix_cache_blocks_snapshot(&sink.prefix_cache_blocks.borrow())
                        {
                            staged_supplement = Some(
                                TraceTerminalSupplement::new(
                                    self.run_origin_ns.to_string(),
                                    profiling_trajectory_id.clone(),
                                    profiling_trace_id.clone(),
                                    self.worker_id,
                                    "static_graph",
                                )
                                .with_completion(completion)
                                .with_prefix_cache_blocks(blocks),
                            );
                        }
                        static_result
                    };
                    // The agent-run clock stops when profiling execution completes:
                    // record finalization, playback/artifact I/O, supplement
                    // construction, and environment cleanup all run outside it.
                    profile_ended_ns.set(Some(self.clock.now_ns()));
                    result
                })
                .catch_unwind()
                .await
                .unwrap_or_else(|_| {
                    Err(TraceError::Other("native graph execution panicked".into()))
                })
            }
        };
        let profile_ended_ns = profile_ended_ns
            .get()
            .or_else(|| profile_started_ns.get().map(|_| self.clock.now_ns()));
        // The graph can no longer admit nodes. Await original operation cleanup,
        // not ordinary client counts or records, before releasing its root slot.
        sink.reports.finish_operations().await;
        // Cancellation latched while the trace still held its execution slot is
        // the terminal classification even when the graph already drained to
        // budget exhaustion: the executor answers a cancelled dispatch by
        // draining its DAG, which surfaces as Exhausted, while cancel_inflight
        // retires every still-active execute_trace with Cancelled. A
        // cancellation landing after the slot's release is late and leaves the
        // sealed completion standing.
        let result = match result {
            Ok(_)
                if self.cancelled.get()
                    || cancellation.as_ref().is_some_and(
                        aiperf_workloads::graph::execution::TraceCancellation::is_cancelled,
                    ) =>
            {
                Err(TraceError::Cancelled(format!(
                    "graph trace {profiling_trace_id:?} was cancelled during execution"
                )))
            }
            result => result,
        };
        if let Some(capture) = sink.playback_capture.borrow_mut().as_mut() {
            capture.freeze_trace_terminal();
        }
        self.active.borrow_mut().remove(&execution_id);
        drop(execution_lifecycle);
        self.pending_reports.borrow_mut().insert(
            sink.trace_id.clone(),
            GraphPendingTraceReports {
                sink,
                finalization: Some(GraphTraceReportFinalization {
                    opened_driver,
                    is_recorded_program,
                    profiling_trace_id,
                    profiling_trajectory_id,
                    profile_started_ns: profile_started_ns.get(),
                    profile_ended_ns,
                    staged_supplement,
                    execution: result.clone(),
                    truncated: local.was_truncated(),
                }),
            },
        );
        result
    }

    async fn finish_trace_reports(
        &self,
        trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        let pending = {
            let mut reports = self.pending_reports.borrow_mut();
            reports
                .get_mut(trace_id)
                .map(|pending| (pending.sink.clone(), pending.finalization.take()))
        };
        let Some((
            sink,
            Some(GraphTraceReportFinalization {
                mut opened_driver,
                is_recorded_program,
                profiling_trace_id,
                profiling_trajectory_id,
                profile_started_ns,
                profile_ended_ns,
                staged_supplement,
                execution: result,
                truncated,
            }),
        )) = pending
        else {
            // A trace cancelled before admission never owned a report slot; its
            // pre-admission exit already retired any driver state, so there is
            // nothing to report or retire — not an unacknowledged finalization.
            if matches!(execution, Err(TraceError::Cancelled(_))) {
                return aiperf_workloads::graph::execution::TraceFinalization::reportless(
                    execution,
                );
            }
            return aiperf_workloads::graph::execution::TraceFinalization::unacknowledged(
                execution,
                TraceError::Other("native graph completed without a report owner".into()),
            );
        };
        let profile_started_ns = Cell::new(profile_started_ns);
        let profile_ended_ns = Cell::new(profile_ended_ns);
        let reports = sink.reports.finish_reports().await;
        // Closing a driver may itself produce report work. Do not seal the
        // registration cohort or skip cleanup on a failed ordinary report.
        let close = match opened_driver.as_mut() {
            Some(driver) => std::panic::AssertUnwindSafe(driver.close())
                .catch_unwind()
                .await
                .map_err(|_| TraceError::Other("graph trace driver cleanup panicked".into()))
                .and_then(|result| result.map_err(|error| TraceError::Other(error.to_string()))),
            None => Ok(()),
        };
        // Cancellation latched while the driver was still tearing down is the
        // terminal classification once teardown completes cleanly: the trace's
        // lifecycle ended because it was cancelled, so a drained graph's
        // budget exhaustion cannot stand as its result. A teardown failure is
        // an independent fact: it keeps the sealed execution and reports
        // itself through reporting and retirement instead.
        let result = if self.cancelled.get() && close.is_ok() && result.is_ok() {
            Err(TraceError::Cancelled(format!(
                "graph trace {trace_id:?} finished driver teardown after cancellation"
            )))
        } else {
            result
        };
        let sealed = sink.reports.seal_reports().await;
        let retirement = TraceError::finalization_failures(
            sink.reports
                .retirement_result()
                .err()
                .map(|error| TraceError::Other(error.to_string()))
                .into_iter()
                .chain(close.as_ref().err().cloned()),
        )
        .map_or(Ok(()), Err);
        let finalized = async {
            let failures = reports
                .err()
                .map(|error| error.to_string())
                .into_iter()
                .chain(
                    close
                        .err()
                        .map(|error| format!("driver cleanup failed: {error}")),
                )
                .chain(sealed.err().map(|error| error.to_string()))
                .collect::<Vec<_>>();
            if !failures.is_empty() {
                return Err(TraceError::Other(failures.join("; ")));
            }
            sink.verify_finalized_records()
                .map_err(|error| TraceError::Other(error.to_string()))?;
            sink.replay_calls
                .borrow_mut()
                .sort_by_key(|call| call.call_index);
            // Oracle `branch_stats`: fold this trace's DAG branch outcomes into a
            // per-trace tally for phase accounting. Emitted on both the success
            // and failure paths so a partially-drained DAG run still reports
            // truthful counters.
            //
            // A closed receiver is an independent report-delivery failure:
            // branch accounting cannot silently disappear. The nested finalizer
            // result retains the original execution classification separately,
            // including when execution and tally publication both failed.
            if self.phase == Phase::Profiling && !sink.branch_roster.is_empty() {
                // Only a stop-condition cutoff truncates or suppresses a
                // branch. Cancellation and an `OnFailure::Abort` node failure
                // end the trace with an error, and the oracle's cleanup path
                // counts nothing for either.
                let mut children_spawned = 0_u64;
                let mut children_completed = 0_u64;
                let mut children_errored = 0_u64;
                let mut children_truncated = 0_u64;
                let mut children_delayed = 0_u64;
                for session in sink.branch_outcomes.borrow().values() {
                    if session.depth == 0 {
                        continue;
                    }
                    if session.dispatched {
                        children_spawned += 1;
                    }
                    if session.errored {
                        children_errored += 1;
                    } else if session.terminal_ok {
                        children_completed += 1;
                    } else if truncated && session.activated {
                        // Spawned but neither drained nor errored: the stop
                        // condition cut its remaining turns off. A child whose
                        // spawn point was never reached is not counted, and
                        // neither is a child cut off by an abort or a
                        // cancellation.
                        children_truncated += 1;
                    }
                    if session.delayed && session.activated {
                        // The oracle counts a delayed dispatch only once it is
                        // actually scheduled, which is the readiness point, not
                        // a static graph fact.
                        children_delayed += 1;
                    }
                }
                // Each join turn released without firing counts once. A session
                // may join more than once, so count nodes, not sessions; a join
                // whose prerequisites never completed was never released and is
                // therefore not suppressed.
                //
                // A join node that reached readiness is released by definition.
                // A join node that was never scheduled can still be released:
                // the oracle's `on_child_stopped` treats a child cut off by the
                // stop condition as done, satisfies the gate, and dispatches the
                // join, which the stop condition then refuses. So a join is also
                // released when every prerequisite session reached a terminal
                // outcome (drained, errored, or spawned-then-truncated).
                let joins_suppressed = if truncated {
                    let activated = sink.branch_activated_nodes.borrow();
                    let dispatched = sink.branch_dispatched_nodes.borrow();
                    let outcomes = sink.branch_outcomes.borrow();
                    sink.branch_roster
                        .iter()
                        .filter(|(node_id, entry)| {
                            join_is_released(
                                entry,
                                node_id,
                                &activated,
                                &dispatched,
                                &outcomes,
                                truncated,
                            )
                        })
                        .count() as u64
                } else {
                    0
                };
                let tally = GraphExecutionEvent::BranchTally {
                    trace_id: sink.trace_id.clone(),
                    children_spawned,
                    children_completed,
                    children_errored,
                    children_truncated,
                    children_delayed,
                    joins_suppressed,
                    parents_suspended: sink.parents_suspended.get(),
                    parents_resumed: sink.parents_resumed.get(),
                    graphs_admitted: sink.graphs_admitted.get(),
                    graphs_completed_to_end: sink.graphs_completed_to_end.get(),
                };
                self.events.emit(tally)?;
            }
            if is_recorded_program
                && self.phase == Phase::Profiling
                && let Some(output_root) = self.playback_output.as_ref()
                && let Some(capture) = sink.playback_capture.borrow_mut().take()
            {
                let (result_state, integrity_state, terminal_reason): (&str, &str, &str) =
                    match result.as_ref() {
                        Ok(TraceCompletion::Exhausted) => ("completed", "valid", "exhausted"),
                        Ok(TraceCompletion::CompletedByNode { .. }) => {
                            ("completed", "valid", "completed_by_node")
                        }
                        Err(_) => ("failed", "invalid_runtime", "failed"),
                    };
                let axes = aiperf_results::playback::bundle::PlaybackOutcomeAxes {
                    result_state: result_state.to_owned(),
                    integrity_state: integrity_state.to_owned(),
                    comparability: result.is_ok(),
                };
                if let Err(failure) = playback_capture::write_playback_bundle(
                    output_root,
                    &profiling_trace_id,
                    axes,
                    terminal_reason,
                    capture,
                ) {
                    sink.playback_capture_failure.set(Some(failure));
                }
            }
            if let Some(failure) = sink.playback_capture_failure.get() {
                let playback_failure = match failure {
                    PlaybackArtifactFailure::CaptureUnavailable => "capture_unavailable",
                    PlaybackArtifactFailure::CaptureFailed => "capture_failed",
                    PlaybackArtifactFailure::PublicationFailed => "publication_failed",
                };
                tracing::warn!(trace_id = %profiling_trace_id, playback_failure, "optional recorded replay playback failed");
            }
            // A trial-local failure (tool-environment start/exec) still emits
            // its terminal supplement with the measured-so-far evidence: partial
            // evidence is retained and the fold reports both denominators.
            let attempt_local_failure = result
                .as_ref()
                .err()
                .is_some_and(TraceError::is_attempt_local);
            let replay_supplement = if should_emit_replay_supplement(
                self.phase,
                is_recorded_program,
                result.is_ok() || attempt_local_failure,
            ) {
                // A trace that failed trial-locally before its profiling start
                // (tool-environment open) retains its bounded cause with zero
                // measured work: the classification and the cause travel even
                // when no interval can honestly be measured. A completed trace
                // always recorded its profiling start.
                let started = profile_started_ns.get();
                if result.is_ok() && started.is_none() {
                    return Err(TraceError::Other(
                        "recorded graph trace completed without profiling start".into(),
                    ));
                }
                let wall_ms = match (started, profile_ended_ns.get()) {
                    (Some(started), Some(ended)) => {
                        ended.saturating_sub(started) as f64 / 1_000_000.0
                    }
                    (Some(started), None) => {
                        self.clock.now_ns().saturating_sub(started) as f64 / 1_000_000.0
                    }
                    (None, _) => 0.0,
                };
                let supplement = TraceTerminalSupplement::new(
                    self.run_origin_ns.to_string(),
                    profiling_trajectory_id.clone(),
                    profiling_trace_id.clone(),
                    self.worker_id,
                    "recorded_replay",
                )
                .with_planned_identity(PlannedReplayTraceInstance::from_distributed_instance(
                    ModuloWorkerGroupPartition::from_env()
                        .map_or(0, |partition| partition.worker_group_id()),
                    profiling_trajectory_id,
                    profiling_trace_id,
                ))
                .with_completion(result.as_ref().copied().unwrap_or_default())
                .with_completed(result.is_ok())
                .with_profiling_measurements(
                    wall_ms,
                    sink.replay_calls.borrow().clone(),
                    sink.replay_tools.borrow().clone(),
                );
                Some(
                    match prefix_cache_blocks_snapshot(&sink.prefix_cache_blocks.borrow()) {
                        Some(blocks) => supplement.with_prefix_cache_blocks(blocks),
                        None => supplement,
                    }
                    .with_warmup(*sink.replay_warmup.borrow())
                    // The typed stage + cause crosses into replay evidence;
                    // string-matched classification has no standing, and
                    // run-fatal kinds carry no trial cause.
                    .with_failure_cause(result.as_ref().err().and_then(TraceError::failure_cause)),
                )
            } else {
                None
            };
            let terminal_supplement = result
                .is_ok()
                .then_some(staged_supplement)
                .flatten()
                .or(replay_supplement);
            let emit_supplement =
                terminal_supplement.is_some() && (result.is_ok() || attempt_local_failure);
            if emit_supplement && let Some(supplement) = terminal_supplement {
                self.events
                    .emit(GraphExecutionEvent::TraceSupplement { supplement })?;
            }
            Ok::<(), TraceError>(())
        }
        .await;
        self.pending_reports.borrow_mut().remove(trace_id);
        aiperf_workloads::graph::execution::TraceFinalization {
            execution: result,
            reporting: finalized,
            retirement,
        }
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.cancelled.set(true);
        let active = self.active.borrow().values().cloned().collect::<Vec<_>>();
        let errors = active
            .iter()
            .filter_map(|trace| match trace {
                ActiveGraphTrace::Driver { abort, .. } => {
                    abort.abort();
                    None
                }
                ActiveGraphTrace::Graph { backend, .. } => backend.cancel_inflight().err(),
            })
            .map(|error| error.to_string())
            .collect::<Vec<_>>();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(TraceError::Other(format!(
                "cancelling worker-local graph traces: {}",
                errors.join("; ")
            )))
        }
    }

    fn truncate_inflight(&self) -> Result<(), TraceError> {
        // Sticky for this worker: a trace still queued behind the control
        // channel has no per-trace backend yet, so it observes the latch when
        // `execute_trace` builds that backend.
        self.truncated.set(true);
        let active = self.active.borrow().values().cloned().collect::<Vec<_>>();
        let errors = active
            .iter()
            .filter_map(|trace| match trace {
                // A staged driver's per-stage contexts are created after the
                // sweep, so the latch must reach its backend, not only the
                // contexts that existed when the cutoff fired.
                ActiveGraphTrace::Driver { backend, .. } => backend
                    .as_ref()
                    .and_then(|backend| backend.truncate_inflight().err()),
                ActiveGraphTrace::Graph { backend, .. } => backend.truncate_inflight().err(),
            })
            .map(|error| error.to_string())
            .collect::<Vec<_>>();
        if errors.is_empty() {
            Ok(())
        } else {
            Err(TraceError::Other(format!(
                "truncating worker-local graph traces: {}",
                errors.join("; ")
            )))
        }
    }

    fn set_prefill_limit(&self, limit: usize) -> Result<(), TraceError> {
        let slots = self.prefill_slots.as_ref().ok_or_else(|| {
            TraceError::Other("graph worker has no configured prefill admission pool".into())
        })?;
        slots.set_limit(limit);
        Ok(())
    }
}

/// Replay terminal facts belong exclusively to successful profiling work. A warmup
/// trace can prime the same driver session but must never affect replay metrics.
/// Whether the terminal supplement ships. `succeeded` here means "completed
/// OR failed trial-locally": partial evidence from a trial-local
/// failure still ships.
fn should_emit_replay_supplement(phase: Phase, is_recorded_program: bool, succeeded: bool) -> bool {
    phase == Phase::Profiling && is_recorded_program && succeeded
}

async fn run_driver_operation<F: std::future::Future>(
    operation: Abortable<F>,
    abort: AbortHandle,
    cancellation: Option<&aiperf_workloads::graph::execution::TraceCancellation>,
) -> Result<F::Output, futures::future::Aborted> {
    tokio::pin!(operation);
    if let Some(cancellation) = cancellation {
        tokio::select! {
            biased;
            () = cancellation.cancelled() => {
                abort.abort();
                operation.await
            }
            result = &mut operation => result,
        }
    } else {
        operation.await
    }
}

struct FrozenStageOutputs {
    handles: BTreeMap<String, Handle>,
    store: Option<Arc<aiperf_core::segment_store::layered::LayeredSegmentStore>>,
}

fn freeze_terminal_outputs(
    channels: &BTreeMap<String, ChanVal>,
    selected: &[String],
    base: &dyn SegmentStore,
) -> Result<FrozenStageOutputs, TraceError> {
    let concrete = selected
        .iter()
        .filter_map(|channel| {
            channels
                .get(channel)
                .and_then(ChanVal::as_value)
                .map(|value| (channel, value))
        })
        .collect::<Vec<_>>();
    if concrete.is_empty() {
        return Ok(FrozenStageOutputs {
            handles: BTreeMap::new(),
            store: None,
        });
    }

    let snapshot = base
        .snapshot()
        .map_err(|error| TraceError::Other(error.to_string()))?;
    let mut pool = LayeredSegmentBuilder::over(Arc::new(snapshot))
        .map_err(|error| TraceError::Other(error.to_string()))?;
    let handles = concrete
        .into_iter()
        .map(|(channel, value)| {
            serde_json::to_vec(value)
                .map_err(|error| {
                    TraceError::Other(format!(
                        "serializing declared terminal output {channel:?}: {error}"
                    ))
                })
                .and_then(|wire| {
                    pool.intern_raw(wire).map_err(|error| {
                        TraceError::Other(format!(
                            "freezing declared terminal output {channel:?}: {error}"
                        ))
                    })
                })
                .map(|handle| (channel.clone(), handle))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    Ok(FrozenStageOutputs {
        handles,
        store: Some(Arc::new(
            pool.freeze()
                .map_err(|error| TraceError::Other(error.to_string()))?,
        )),
    })
}

/// One worker's snapshot of a phase's growable segment catalog.
#[derive(Clone)]
struct CatalogView {
    generation: u64,
    segments: Arc<dyn SegmentStore>,
    materializer: Rc<SegmentItemsMaterializer>,
}

impl GraphWorkerBackend {
    /// The store and materializer one trace runs against.
    ///
    /// Without a catalog this is the phase's one immutable store. With one,
    /// the worker re-snapshots the catalog's published layers when its
    /// generation advanced since the last trace — one atomic load per trace,
    /// never a lock per request. A lazy source publishes a tree's layer before
    /// it emits the tree and removes it only after the tree's trace settles,
    /// so the snapshot taken here always contains this trace's layer. The
    /// trace then holds its snapshot to the end, so a removal racing with it
    /// cannot make its content unreachable; the removed layer's memory is
    /// released when the last trace holding it finishes.
    fn trace_segments(
        &self,
    ) -> Result<(Arc<dyn SegmentStore>, Rc<SegmentItemsMaterializer>), TraceError> {
        let Some(catalog) = &self.catalog else {
            return Ok((self.segments.clone(), self.materializer.clone()));
        };
        let generation = catalog.generation();
        if let Some(view) = self.catalog_view.borrow().as_ref()
            && view.generation == generation
        {
            return Ok((view.segments.clone(), view.materializer.clone()));
        }
        let (generation, snapshot) = catalog
            .published_snapshot()
            .map_err(|error| TraceError::Other(format!("snapshotting segment catalog: {error}")))?;
        let segments: Arc<dyn SegmentStore> = snapshot;
        let materializer = Rc::new(SegmentItemsMaterializer::new(segments.clone()));
        let mut view = self.catalog_view.borrow_mut();
        if let Some(previous) = view.as_ref() {
            previous
                .materializer
                .transfer_fragment_memo_to(&materializer);
        }
        *view = Some(CatalogView {
            generation,
            segments: segments.clone(),
            materializer: materializer.clone(),
        });
        Ok((segments, materializer))
    }

    /// Drive one finite sequence of driver-authored graph stages.
    ///
    /// The driver may choose the next graph only after receiving the immutable
    /// result of its prior stage. Placement independently enforces the driver's
    /// declared bound, so a faulty implementation cannot create an unbounded
    /// worker-local loop.
    async fn execute_staged_driver(
        &self,
        local: &Rc<LocalGraphTraceExecutionBackend<OpenAiChatMessage>>,
        sink: &EngineGraphSink,
        driver: &mut dyn TraceProgramDriver,
        context: TraceDriverContext<'_>,
        lifecycle_id: u64,
        cancellation: Option<&aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<(TraceTerminalSupplement, TraceCompletion), TraceError> {
        let _lifecycle = ActiveGraphTraceLifecycle {
            active: &self.active,
            lifecycle_id,
        };
        let bound = driver.stage_bound().ok_or_else(|| {
            TraceError::Other("staged graph driver omitted its finite stage bound".into())
        })?;
        let mut executed_stages = 0;
        let mut terminal_output_store = None;
        let mut completion = TraceCompletion::Exhausted;
        loop {
            let (abort, registration) = AbortHandle::new_pair();
            self.active.borrow_mut().insert(
                lifecycle_id,
                ActiveGraphTrace::Driver {
                    abort: abort.clone(),
                    backend: Some(local.clone()),
                },
            );
            let directive = run_driver_operation(
                Abortable::new(driver.next_stage(&context), registration),
                abort,
                cancellation,
            )
            .await
            .map_err(|_| {
                TraceError::Cancelled(
                    "graph trace driver was cancelled during stage selection".into(),
                )
            })?
            .map_err(|error| TraceError::Other(error.to_string()))?
            .ok_or_else(|| {
                TraceError::Other("staged graph driver ended without a terminal supplement".into())
            })?;
            match directive {
                TraceStageDirective::Complete(supplement) => {
                    let supplement = match terminal_output_store {
                        Some(store) => supplement.with_terminal_output_store(store),
                        None => supplement,
                    }
                    .with_completion(completion);
                    let supplement =
                        match prefix_cache_blocks_snapshot(&sink.prefix_cache_blocks.borrow()) {
                            Some(blocks) => supplement.with_prefix_cache_blocks(blocks),
                            None => supplement,
                        };
                    return Ok((supplement, completion));
                }
                TraceStageDirective::Execute(plan) => {
                    if completion.is_completed_by_node() {
                        return Err(TraceError::Other(
                            "staged graph driver emitted an execution stage after trace completion"
                                .into(),
                        ));
                    }
                    if executed_stages >= bound.get() {
                        return Err(TraceError::Other(format!(
                            "staged graph driver exceeded its declared {}-stage bound",
                            bound
                        )));
                    }
                    validate_native_graph_trace_plan(&plan)
                        .map_err(|error| TraceError::Other(error.to_string()))?;
                    sink.configure_stage(&plan, driver.tool_dispatcher());
                    let result = local
                        .execute_static_trace_result(
                            plan,
                            self.phase,
                            TraceSubphase::Profiling,
                            cancellation.cloned(),
                        )
                        .await?;
                    if result.completion.is_completed_by_node() {
                        completion = result.completion;
                    }
                    let terminal_status = if result.completion.is_completed_by_node() {
                        GraphReplyStatus::TraceCompleted
                    } else {
                        GraphReplyStatus::Completed
                    };
                    let base = terminal_output_store
                        .as_deref()
                        .map_or(sink.segments.as_ref(), |store| store as &dyn SegmentStore);
                    let frozen_outputs = freeze_terminal_outputs(
                        &result.channels,
                        driver.terminal_output_channels(),
                        base,
                    )?;
                    if let Some(store) = frozen_outputs.store {
                        terminal_output_store = Some(store);
                    }
                    let channels = result
                        .channels
                        .into_iter()
                        .map(|(channel, value)| {
                            serde_json::to_value(value)
                                .map(|value| (channel, value))
                                .map_err(|error| {
                                    TraceError::Other(format!(
                                        "serializing staged graph channel: {error}"
                                    ))
                                })
                        })
                        .collect::<Result<BTreeMap<_, _>, _>>()?;
                    let (abort, registration) = AbortHandle::new_pair();
                    self.active.borrow_mut().insert(
                        lifecycle_id,
                        ActiveGraphTrace::Driver {
                            abort: abort.clone(),
                            backend: Some(local.clone()),
                        },
                    );
                    run_driver_operation(
                        Abortable::new(
                            driver.observe_stage(TraceStageResult {
                                plan_identity: format!(
                                    "{}::stage-{executed_stages}",
                                    context.trace.trace_id
                                ),
                                terminal_status,
                                channels,
                                output_handles: frozen_outputs.handles,
                            }),
                            registration,
                        ),
                        abort,
                        cancellation,
                    )
                    .await
                    .map_err(|_| {
                        TraceError::Cancelled(
                            "graph trace driver was cancelled during stage observation".into(),
                        )
                    })?
                    .map_err(|error| TraceError::Other(error.to_string()))?;
                    executed_stages += 1;
                }
            }
        }
    }

    /// Close an opened driver to completion before returning cancellation.
    ///
    /// A driver open remains cancellable to the caller, while its explicit
    /// `abort_open` rollback releases any partially provisioned state before
    /// placement returns cancellation. Once ownership transfers to placement,
    /// dispatcher and sandbox teardown is asynchronous and owns external resources.
    /// The worker therefore awaits close to completion. Resource-owning drivers
    /// place Clock-driven bounds inside their teardown layers so a generic deadline
    /// cannot drop an in-flight cleanup future.
    async fn close_driver(
        &self,
        driver: &mut dyn aiperf_workloads::graph::tools::TraceProgramDriver,
    ) -> Result<(), TraceError> {
        let close = driver
            .close()
            .await
            .map_err(|error| TraceError::Other(error.to_string()));
        if self.cancelled.get() {
            let message = match close {
                Ok(()) => "graph trace driver finished teardown after cancellation".into(),
                Err(error) => {
                    format!("graph trace driver finished teardown after cancellation: {error}")
                }
            };
            Err(TraceError::Cancelled(message))
        } else {
            close
        }
    }
}

/// Cold receipt coupling retained reserved wires to their actual presentation.
/// The output-limit slot stays independent of those immutable input bytes.
struct PreparedStaticInput {
    endpoint: EndpointKey,
    model: String,
    streaming: bool,
    phase: Phase,
    has_output_limit: bool,
    prompt: GraphPrompt,
    // Filled from the SAME compiled reserved wires used for audio evidence.
    body: Rc<aiperf_core::segment_store::body_plan::BodyPlan>,
    audio_duration_s: Option<f64>,
    /// The generation cap an endpoint-compiled whole body already carries.
    ///
    /// `None` for a reserved-wire body, whose output-limit slot is bound at
    /// dispatch. `Some(cap)` for a whole body the endpoint formatted (no
    /// reserved prompt field): its cap is part of the retained bytes, so the
    /// entry serves only a dispatch with that same cap.
    baked_output_limit: Option<Option<u32>>,
}

impl PreparedStaticInput {
    fn matches(&self, key: EndpointKey, input: &GraphEndpointRequest) -> bool {
        self.endpoint == key
            && self.model == input.model
            && self.streaming == input.streaming
            && self.phase == input.phase
            && self.has_output_limit == input.turn.max_tokens.is_some()
            && self
                .baked_output_limit
                .is_none_or(|baked| baked == input.turn.max_tokens)
            && input
                .prompt
                .as_ref()
                .is_some_and(|prompt| self.prompt.same_static_presentation(prompt))
    }
}

/// One node's validated input token IDs and their pre-serialized wire.
///
/// The same pair the dataset path resolves into `Turn::raw_token_ids` and
/// `Turn::raw_token_ids_wire`, so a token-native endpoint formats a graph node
/// exactly as it formats a dataset turn.
struct NodeTokenIds {
    ids: Vec<u32>,
    wire: Bytes,
}

/// Authored node dispatch metadata decoded once per node from the immutable
/// segment catalog. Per-node fields pin a shared static metadata/envelope owner;
/// direct program dispatch borrows it instead of re-parsing or cloning JSON.
struct PreparedNodeMetadata {
    extra_headers: Rc<BTreeMap<String, String>>,
    request_tools: Option<Bytes>,
    request_extra_body: Option<Bytes>,
    current_turn_messages: Option<CurrentTurnMessages>,
    compiled_inputs: RefCell<Vec<Rc<PreparedStaticInput>>>,
    envelopes: Rc<program_envelopes::ProgramEnvelopes>,
    /// The node's exact input token IDs, resolved once from its
    /// [`TOKEN_IDS_HANDLE_METADATA_KEY`] segment, for a token-native endpoint.
    token_ids: Option<NodeTokenIds>,
    parameters: aiperf_core::model::exchange::query::QueryParams,
    /// Wire image count this node's body is known to carry, or `None` when it
    /// cannot be established without parsing the serialized body. See
    /// [`node_known_image_count`].
    known_image_count: Option<u32>,
    /// Chat-policy source observation, measured only after actual cold binding.
    audio_duration_s: Cell<Option<f64>>,
}

/// The exact wire image count of a graph node's request body, when the node's
/// authored prompt program makes it knowable without parsing the serialized body.
///
/// Static [`PromptItem::Seg`](aiperf_core::segment_store::program::PromptItem::Seg)
/// programs without raw-rendering provenance are
/// text-only under the current producers, not by a payload-domain guarantee:
///
/// - `Seg` resolves to a `Payload::Message` wire. That payload is explicitly
///   allowed to be multimodal in general (see `dataset::segment`, which folds
///   the wire into the message identity for exactly that reason), so the
///   guarantee here is only that every graph `Seg` handle is interned from a
///   string-content message: `aiperf_workloads::graph::recorded_trace::trie` serializes `MessageWire {
///   role, content: &str }` and `graph::conditional::fold` serializes
///   `OpenAiChatMessage`, whose `content` is a `String`.
///
/// A new graph adapter that mints a `Seg` from a lowered multimodal turn (the
/// shape `dataset::dataset` interns for the scheduled path) would break this and
/// must extend the fallback below. Note that `graph::lowering`'s `MediaKind`
/// rejection does *not* cover it: that guards `turn.content`, while the
/// `turn.messages` loop that emits `Seg` items only checks the payload variant
/// and never inspects the wire.
///
/// Two cases carry authored JSON whose image count is not established here:
///
/// - Compiled authored arrays retain `uses_recorded_raw_messages()` provenance.
///   Object compilation preserves all image parts without classifying them.
///
/// - `Splice`: resolves against channel state, which a trace's authored
///   `initial_state`/`replay_outputs` seeds verbatim
///   (`graph::channel_store::channel_value` builds `EncodedMessages` straight
///   from the authored array). A splice of a *reply* is text-only, but the node
///   program cannot tell a seeded channel from a produced one without the
///   trace's state, which is not available here — so any splice falls back.
///
/// `Some(0)` lets the dispatch path skip a full body reparse whose only consumer
/// is `num_images`; `None` preserves that reparse.
///
/// Endpoint field assembly does not reintroduce images for the dialects a graph
/// node can reach: `extra_body`/`extra` merge into the payload map, but the
/// message-array dialects (chat, responses, anthropic) reserve the content root,
/// so the merged value is discarded and refilled from the rendered wires
/// (`BodyPlan::fill_reserved`). `raw_system` renders to Anthropic's top-level
/// `system` key, which the payload extractor does not walk.
fn node_known_image_count(graph: &GraphRecord, node: &LlmNode) -> Option<u32> {
    if node
        .request
        .as_ref()
        .is_some_and(|request| request.uses_recorded_raw_messages())
        || graph
            .programs
            .splice_keys(node.program)
            .ok()?
            .next()
            .is_some()
    {
        return None;
    }
    Some(graph.programs.node(node.program).ok()?.counts.images)
}

/// Observe a single embedded WAV in a wholly static frozen message program.
///
/// This runs only when binding a trace/stage, never during request dispatch.
/// Dynamic programs, multiple clips and non-WAV sources stay unmeasured rather
/// than guessing an aggregate or acquiring/probing media outside the snapshot.
fn node_measured_audio_duration(
    graph: &GraphRecord,
    node: &LlmNode,
    store: &dyn SegmentStore,
) -> Option<f64> {
    use {
        aiperf_core::segment_store::program::ProgramId,
        aiperf_core::segment_store::program::PromptItem,
    };

    let mut chain = Vec::new();
    let mut next = Some(node.program);
    while let Some(id) = next.filter(|id| *id != ProgramId::EMPTY) {
        chain.push(id);
        next = graph.programs.node(id).ok()?.prefix;
    }
    let mut audio = None;
    for id in chain.into_iter().rev() {
        for item in graph.programs.own_items(id).ok()? {
            let view = match item {
                PromptItem::Seg(view) => *view,
                PromptItem::Patched { wire, holes, .. } if holes.is_empty() => *wire,
                _ => return None,
            };
            let message: Value = serde_json::from_slice(view.bytes(store).ok()?).ok()?;
            let parts = match message.get("content") {
                Some(Value::Array(parts)) => parts,
                Some(Value::String(_) | Value::Null) | None => continue,
                _ => return None,
            };
            for part in parts {
                // Part names are owned by aiperf_core::endpoints::extraction::PartTypes::chat.
                match part.get("type").and_then(Value::as_str) {
                    Some("text" | "image_url") => {}
                    Some("input_audio") => {
                        let encoded = part.get("input_audio")?.get("data")?.as_str()?;
                        if audio.replace(encoded.to_owned()).is_some() {
                            return None;
                        }
                    }
                    // Unknown part kinds may carry additional media. They do
                    // not establish the single-clip observation contract.
                    _ => return None,
                }
            }
        }
    }
    held_wav_duration(audio.as_deref()?)
}

fn held_wav_duration(encoded: &str) -> Option<f64> {
    let raw = aiperf_workloads::dataset::media::decode_embedded_audio(encoded).ok()?;
    // The shared helper delegates non-WAV bytes to ffprobe. Do not let an
    // informational graph metric introduce subprocess/file/network authority.
    if !raw.starts_with(b"RIFF") || raw.get(8..12)? != b"WAVE" {
        return None;
    }
    aiperf_workloads::dataset::synthesis::generator::audio_duration_seconds(&raw)
        .ok()
        .filter(|duration| duration.is_finite() && *duration > 0.0)
}

/// Static per-node DAG branch roster entry, built from the profiling
/// `plan.graph` only (inline trace-warmup nodes are never branches).
struct BranchRosterEntry {
    /// Lineage session this node belongs to (oracle `x_correlation_id` scope).
    session: String,
    /// Oracle `agent_depth` stamped by the lowering (0 = root session).
    depth: u64,
    /// Whether this node is the session's terminal (max `turn_index`) turn.
    terminal: bool,
    /// Whether this is the session's first turn and it carries a positive
    /// recorded start offset (the authored turn-0 `timestamp_ms`), the oracle's
    /// `children_delayed` source. An authored firing delay is not counted.
    delayed: bool,
    /// Whether this node awaits a prerequisite produced by a *descendant*
    /// session, i.e. it is a parent join turn (oracle `joins_suppressed`
    /// scope).
    join: bool,
    /// Lineage sessions this join turn waits on (empty for a non-join node).
    /// The oracle releases a gate when every contributing child reports done,
    /// including a child stopped by a stop condition, so the tally must know
    /// the prerequisite sessions rather than only whether the join node itself
    /// was scheduled.
    prerequisites: Vec<String>,
}

/// Mutable per-session DAG branch outcome tracked across node drains.
#[derive(Debug, Default)]
struct BranchSessionOutcome {
    /// Oracle `agent_depth` of the session (0 = root session).
    depth: u64,
    /// Any node of the session was dispatched in the profiling subphase.
    dispatched: bool,
    /// The session's terminal turn drained with an error. Errors on earlier
    /// turns do not set it: the oracle classifies a child only on its final
    /// turn's return.
    errored: bool,
    /// The session's terminal turn drained successfully.
    terminal_ok: bool,
    /// This session's first turn carries a recorded start offset.
    delayed: bool,
    /// A node of this session reached readiness in the profiling subphase, so
    /// the session was actually spawned. A child whose spawn point was never
    /// reached stays false and is never counted as truncated.
    activated: bool,
}

/// Build the per-trace branch roster from the profiling plan graph: node id →
/// (lineage session, depth, terminal-by-max-`turn_index`). Nodes without
/// lowering-stamped lineage metadata (flat graphs, synthesized warmup) are not
/// branches and are excluded. `BTreeMap` iteration keeps the per-session
/// terminal pick deterministic.
fn build_branch_roster(
    graph: &aiperf_core::model::graph::model::GraphRecord,
) -> HashMap<String, BranchRosterEntry> {
    let mut roster = HashMap::new();
    let mut terminal_by_session: HashMap<&str, (u64, &str)> = HashMap::new();
    let mut first_by_session: HashMap<&str, (u64, &str)> = HashMap::new();
    let mut session_by_node: HashMap<&str, (&str, u64)> = HashMap::new();
    // Completion channel → producing node's lineage session/depth. A node's
    // `inputs` name the channels it waits on, so this maps a fan-in input back
    // to the session that produces it without re-deriving the lowering.
    let mut producer_by_channel: HashMap<&str, (&str, u64)> = HashMap::new();
    let mut incoming_edges: HashMap<&str, Vec<&str>> = HashMap::new();
    for (node_id, node) in graph.nodes.iter() {
        let Some(metadata) = node.metadata() else {
            continue;
        };
        let Some(session) = metadata.get("lineage_session").and_then(Value::as_str) else {
            continue;
        };
        let depth = metadata
            .get("agent_depth")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let turn_index = metadata
            .get("turn_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        roster.insert(
            node_id.clone(),
            BranchRosterEntry {
                session: session.to_owned(),
                depth,
                terminal: false,
                delayed: false,
                join: false,
                prerequisites: Vec::new(),
            },
        );
        session_by_node.insert(node_id.as_str(), (session, depth));
        producer_by_channel.insert(node.output(), (session, depth));
        match terminal_by_session.get(session) {
            Some(&(max_turn, _)) if turn_index <= max_turn => {}
            _ => {
                terminal_by_session.insert(session, (turn_index, node_id));
            }
        }
        match first_by_session.get(session) {
            Some(&(min_turn, _)) if turn_index >= min_turn => {}
            _ => {
                first_by_session.insert(session, (turn_index, node_id));
            }
        }
    }
    for edge in &graph.edges {
        incoming_edges
            .entry(edge.target.as_str())
            .or_default()
            .push(edge.source.as_str());
    }
    for (_, (_, terminal_node)) in terminal_by_session {
        if let Some(entry) = roster.get_mut(terminal_node) {
            entry.terminal = true;
        }
    }
    // A recorded turn-0 start offset is the oracle's `children_delayed` source:
    // the lowering stamps it on the node from the authored `timestamp_ms`. An
    // authored `delay` is a firing delay, not a recorded start offset, and must
    // not count (DAG JSONL never sets timestamps).
    let first_nodes: HashSet<&str> = first_by_session
        .values()
        .map(|(_, node_id)| *node_id)
        .collect();
    for (node_id, entry) in roster.iter_mut() {
        let Some(node) = graph.nodes.get(node_id) else {
            continue;
        };
        if first_nodes.contains(node_id.as_str())
            && node
                .as_llm()
                .is_some_and(|node| node.min_start_delay_us.is_some_and(|delay| delay > 0.0))
        {
            entry.delayed = true;
        }
        // A join turn waits on a session at greater `agent_depth` than its own:
        // the child terminal channel inputs the lowering emits for DAG JSONL,
        // and the cross-session dependency edges the generated-agent lowering
        // turns into the same channel inputs. A spawn edge points the other way
        // (parent depth < child depth) and a same-depth sibling edge is not a
        // parent join, so neither is counted.
        let mut prerequisites = BTreeSet::new();
        for requirement in node.input_requirements() {
            if let Some(&(producer_session, producer_depth)) =
                producer_by_channel.get(requirement.channel.as_str())
                && producer_depth > entry.depth
                && producer_session != entry.session.as_str()
            {
                prerequisites.insert(producer_session.to_owned());
            }
        }
        if let Some(sources) = incoming_edges.get(node_id.as_str()) {
            for source in sources {
                if let Some(&(producer_session, producer_depth)) = session_by_node.get(source)
                    && producer_depth > entry.depth
                    && producer_session != entry.session.as_str()
                {
                    prerequisites.insert(producer_session.to_owned());
                }
            }
        }
        entry.prerequisites = prerequisites.into_iter().collect();
        entry.join = !entry.prerequisites.is_empty();
    }
    roster
}

/// Whether a join turn was released without firing because the cutoff ended
/// the run.
///
/// A join node that reached readiness is released by definition. A join node
/// that was never scheduled can still be released: the oracle's
/// `on_child_stopped` treats a child cut off by the stop condition as done,
/// satisfies the gate, and dispatches the join, which the stop condition then
/// refuses. So a join is also released when every prerequisite session reached
/// a terminal outcome (drained, errored, or spawned-then-truncated). A child
/// whose spawn point was never reached leaves the gate unreleased.
fn join_is_released(
    entry: &BranchRosterEntry,
    node_id: &str,
    activated: &HashSet<String>,
    dispatched: &HashSet<String>,
    outcomes: &HashMap<String, BranchSessionOutcome>,
    truncated: bool,
) -> bool {
    if !entry.join || dispatched.contains(node_id) {
        return false;
    }
    activated.contains(node_id)
        || entry.prerequisites.iter().all(|session| {
            outcomes.get(session).is_some_and(|outcome| {
                outcome.terminal_ok || outcome.errored || (truncated && outcome.activated)
            })
        })
}

#[derive(Clone)]
struct BoundGraphNode {
    /// Shared, immutable authored node. Bound once per trace (or per installed
    /// stage) and cloned per dispatch as an `Rc` pointer, so the node's metadata
    /// map is never deep-cloned on the request hot path.
    node: Rc<LlmNode>,
    known_image_count: Option<u32>,
    /// Output channels whose live replies the node's prompt splices, when its
    /// authored `input_tokens` excludes them
    /// ([`INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA`]); empty otherwise.
    spliced_replies: Rc<[String]>,
}

impl BoundGraphNode {
    fn bind(graph: &GraphRecord, node: &LlmNode) -> Self {
        let spliced_replies = if node
            .metadata
            .get(INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA)
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            node.splice_channels(graph)
                .map(|channels| channels.map(str::to_owned).collect())
                .unwrap_or_default()
        } else {
            Rc::from(Vec::new())
        };
        Self {
            node: Rc::new(node.clone()),
            known_image_count: node_known_image_count(graph, node),
            spliced_replies,
        }
    }
}

/// One producer node's pre-dispatch refusal: its output channel is rendered
/// into another node's message history while its selected endpoint declares
/// non-text-only output, so the splice would receive no payload.
#[derive(Debug)]
struct ConsumedOutputRefusal {
    /// The producer's consumed output channel.
    channel: String,
    /// One node whose rendered message history splices that channel.
    consumer: String,
    /// Canonical id of the producer's selected endpoint.
    endpoint: &'static str,
}

struct EngineGraphSink {
    request_ids: request_identity::NodeRequestIdentities,
    owner: RefCell<std::rc::Weak<EngineGraphSink>>,
    reports: report_tasks::GraphTraceReports,
    idle_observer: Option<Rc<dyn RequestObserver>>,
    clock: Rc<dyn Clock>,
    endpoint_runtime: Rc<dyn GraphEndpointRuntime>,
    trace_id: String,
    /// Wire request identity of the session this trace continues
    /// (`GraphTraceProgram::request_identity`); `None` when it is `trace_id`.
    /// Resolved through `wire_identity()`.
    request_identity: Option<String>,
    nodes: RefCell<HashMap<String, BoundGraphNode>>,
    /// Captured token count of each completed live reply, keyed by its output
    /// channel: the server's completion count, else the client count of the
    /// exact captured text (`TurnDispatchOutcome::captured_reply_tokens`), as
    /// the linear engine counts a captured continuation reply. `None` when
    /// neither is known. Every completed reply is captured, as on the linear
    /// engine; a failed or cancelled one splices nothing and has no entry.
    reply_tokens: RefCell<HashMap<String, Option<u64>>>,
    /// Authored per-node metadata decoded from immutable segment bytes, cached on
    /// first dispatch of each node. These handles (`tools`, raw system, extra
    /// body/headers, request parameters) never change for a node, so bounded and
    /// loop cycling that re-fires the same node reuses the parsed values instead
    /// of re-decoding all five segments from bytes on every dispatch.
    prepared_metadata: RefCell<HashMap<String, Rc<PreparedNodeMetadata>>>,
    /// Per-stage consumed-non-text refusal verdicts keyed by producer node id,
    /// formed at stage install from the admitted graph's splice inventory and
    /// each node's selected endpoint declarations and cleared with
    /// `prepared_metadata` on every stage replacement, so no verdict survives
    /// a stage rewrite. A missing entry is never proof of no consumption:
    /// unknown or unresolvable endpoint selections abstain, and the accepted
    /// failure mode is under-refusal, never over-refusal.
    consumed_output_refusals: RefCell<HashMap<String, ConsumedOutputRefusal>>,
    envelope_specs: program_envelopes::EnvelopeSpecs,
    prompt_variants: RefCell<Vec<GraphPromptVariant>>,
    segments: Arc<dyn SegmentStore>,
    observer: Rc<NativeMetricsObserver>,
    request_observer: Rc<dyn RequestObserver>,
    phase: Phase,
    worker_id: usize,
    /// Source ordinal used for request routing and execution identity.
    session_num: u64,
    /// Run-lifetime admission ordinal used only in per-request report metadata.
    report_session_num: u64,
    model: String,
    default_max_tokens: usize,
    /// Bind the resolved dataset output fallback to the body's generation slot
    /// for a node that authored no per-node limit. See
    /// [`GraphBackendFactoryConfig::bind_default_output_tokens`].
    bind_default_output_tokens: bool,
    /// Verbatim conversation system prompt carried into every graph request.
    system_message: Option<Arc<str>>,
    run_origin_ns: i64,
    raw_enabled: bool,
    /// The worker's selected-output processor, shared with each trace's sink by
    /// `Rc`. The processor — never this sink — owns the spool lifecycle; the
    /// sink only consumes authorized flat text into it at the terminal join.
    selected_outputs: Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>,
    terminal_nodes: RefCell<HashSet<String>>,
    /// DAG branch roster keyed by node id, built from the profiling
    /// `plan.graph` only. Empty for non-DAG plans and gates every
    /// branch-lineage tally for this trace.
    branch_roster: HashMap<String, BranchRosterEntry>,
    /// Per-session branch outcomes keyed by lineage session, seeded from the
    /// roster and updated at node dispatch and drain.
    branch_outcomes: RefCell<HashMap<String, BranchSessionOutcome>>,
    /// Roster nodes whose request reached readiness (the spawn/gate point)
    /// before any firing delay or admission wait. A node here but not in
    /// `branch_dispatched_nodes` was spawned and then cut off.
    branch_activated_nodes: RefCell<HashSet<String>>,
    /// Roster nodes that reached the wire in the profiling subphase.
    branch_dispatched_nodes: RefCell<HashSet<String>>,
    /// Profiling roster joins whose input wait genuinely blocked and that have
    /// not dispatched since. A request-bearing join resumes only from here: one
    /// already satisfied when its parent arrived never suspended.
    suspended_joins: RefCell<HashSet<String>>,
    /// Actual profiling-only join and request-free gate events for this trace.
    parents_suspended: Cell<u64>,
    parents_resumed: Cell<u64>,
    graphs_admitted: Cell<u64>,
    graphs_completed_to_end: Cell<u64>,
    /// Nodes of this trace whose reply failed or was cancelled, or whose
    /// dispatch errored. A planned successor released under the `continue`
    /// failure policy reads it to stamp `predecessor_failed`.
    failed_nodes: RefCell<HashSet<String>>,
    events: Arc<dyn GraphExecutionEventSink>,
    /// Cache-bust marker for this trace, minted once per trace instance. `None`
    /// when cache-bust is disabled, and also `None` for a warmup-isolation
    /// target outside the warmup phase.
    cache_bust_marker: Option<String>,
    cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget,
    /// Whether raw and typed media UUIDs receive the trace digest.
    cache_bust_media_uuids: bool,
    /// Requests this trace registered with the shared observer (one per dispatched
    /// node). Compared against `terminal_records` at finalization; a shared
    /// worker observer makes its global `arrival_count` cumulative, so the
    /// per-trace invariant is tracked on the sink instead.
    arrivals: Cell<u64>,
    terminal_records: Cell<u64>,
    profiling_records: Cell<u64>,
    tool_dispatcher: RefCell<Option<Rc<dyn ToolDispatcher>>>,
    /// Completed profiling-only LLM timing facts, retained until the trace terminal.
    replay_calls: Rc<RefCell<Vec<TraceCallMeasurement>>>,
    /// Attempted profiling-only tool timings, retained without command/output bytes.
    replay_tools: Rc<RefCell<Vec<TraceToolMeasurement>>>,
    /// Timing-only warmup diagnostics for the enclosing trace, retained for
    /// the terminal supplement and excluded from every measured figure.
    replay_warmup: RefCell<Option<aiperf_workloads::graph::supplement::TraceWarmupMeasurement>>,
    replay_warmup_ordinal: Cell<Option<u64>>,
    /// Theoretical prefix-cache block totals over every successful terminal
    /// call, attributed by actual lifecycle subphase. Warmup blocks
    /// must land here because `replay_calls` is profiling-only.
    prefix_cache_blocks:
        RefCell<aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator>,
    /// In-progress Playback Bundle v1 capture. `Some`
    /// only for a recorded-replay trace with an output directory configured; every
    /// dispatch call site checks this before doing any capture work, so a non-
    /// recorded or capture-disabled trace pays no cost beyond the `None` check.
    playback_capture: RefCell<Option<playback_capture::RecordedReplayPlaybackCapture>>,
    /// Latched optional artifact failure, never a trace or measurement failure.
    playback_capture_failure: Cell<Option<PlaybackArtifactFailure>>,
    /// Shared with the worker backend: the context-overflow allowlist consulted
    /// on failed WARMUP-phase node terminals.
    context_overflow_substrings: Arc<[String]>,
}

#[async_trait(?Send)]
impl GraphSink<OpenAiChatMessage> for EngineGraphSink {
    fn record_scheduled_node(&self, node_id: &str, _phase: Phase, subphase: TraceSubphase) {
        // Scheduling, before any firing delay or admission wait: the oracle's
        // spawn/gate point. A roster node that reaches here but never
        // dispatches was spawned and then cut off by a stop condition; one that
        // never reaches here was never spawned and must not be counted.
        if subphase != TraceSubphase::Profiling {
            return;
        }
        if let Some(entry) = self.branch_roster.get(node_id) {
            self.branch_activated_nodes
                .borrow_mut()
                .insert(node_id.to_string());
            if let Some(outcome) = self.branch_outcomes.borrow_mut().get_mut(&entry.session) {
                outcome.activated = true;
            }
        }
    }

    fn record_parent_suspended(&self, node_id: &str, _phase: Phase, subphase: TraceSubphase) {
        if subphase == TraceSubphase::Profiling
            && self
                .branch_roster
                .get(node_id)
                .is_some_and(|entry| entry.join)
        {
            self.parents_suspended.set(self.parents_suspended.get() + 1);
            self.suspended_joins
                .borrow_mut()
                .insert(node_id.to_string());
        }
    }

    fn record_no_request_dispatched(
        &self,
        node_id: &str,
        node: &aiperf_core::model::graph::model::NoRequestNode,
        _phase: Phase,
        subphase: TraceSubphase,
    ) {
        if subphase != TraceSubphase::Profiling {
            return;
        }
        // The oracle counts admission on the entry turn's credit return, which
        // happens after its think-time wait; a cutoff during that wait leaves
        // the graph unadmitted. Dispatch is the matching point here.
        if node.control.is_graph_entry {
            self.graphs_admitted.set(self.graphs_admitted.get() + 1);
        }
        if let Some(entry) = self.branch_roster.get(node_id) {
            self.branch_dispatched_nodes
                .borrow_mut()
                .insert(node_id.to_string());
            // Oracle `_take_satisfied_future`: a request-free gated turn whose
            // children drained first still goes through `_release_blocked_join`,
            // so it resumes whether or not it suspended.
            if entry.join {
                self.suspended_joins.borrow_mut().remove(node_id);
                self.parents_resumed.set(self.parents_resumed.get() + 1);
            }
            if let Some(outcome) = self.branch_outcomes.borrow_mut().get_mut(&entry.session) {
                outcome.dispatched = true;
                outcome.terminal_ok |= node.control.is_graph_terminal;
            }
        }
        if node.control.is_graph_terminal {
            self.graphs_completed_to_end
                .set(self.graphs_completed_to_end.get() + 1);
        }
    }

    fn publish_request(
        &self,
        node_id: &str,
        mut request: aiperf_workloads::graph::materialize::MaterializedGraphRequest,
        context: Option<&GraphDispatchContext>,
    ) -> aiperf_workloads::graph::materialize::MaterializedGraphRequest {
        if request.prompt.is_published() {
            return request;
        }
        if self
            .prepare_current_publication(node_id, &mut request, context)
            .is_err()
        {
            tracing::debug!(
                failure_stage = "admission_metadata",
                "graph current input remains deferred to dispatch"
            );
        }
        let needs_variant = request.uses_raw_messages
            || self.cache_bust_marker.is_some()
            || context.map_or(self.phase, |context| context.phase) == Phase::Warmup;
        if !needs_variant || request.prompt.is_normalized() {
            request.prompt.publish_original();
            return request;
        }
        for variant in self.prompt_variants.borrow().iter() {
            match request.prompt.apply_variant(variant) {
                Ok(true) => return request,
                Ok(false) => {}
                Err(error) => {
                    request.prompt.publish_failure(format!(
                        "graph node {node_id:?} prompt normalization failed: {error}"
                    ));
                    return request;
                }
            }
        }
        request.prompt.publish_failure(format!(
            "graph node {node_id:?} has no admitted prompt normalization catalog"
        ));
        request
    }

    async fn dispatch_tool_node(
        &self,
        node_id: &str,
        node: &aiperf_core::model::graph::model::ToolNode,
        context: &GraphDispatchContext,
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        let dispatcher = self
            .tool_dispatcher
            .borrow()
            .clone()
            .ok_or_else(|| anyhow!("graph tool node {node_id:?} has no trace dispatcher"))?;
        let backend = dispatcher.backend_identity().artifact_label();
        // Disposition evidence is the measurement authority: non-executed
        // control calls (poll/submit/recorded-denied/interrupted) and
        // policy-synthetic observations are visible but never measured CPU
        // work, and divergent outcomes are labelled. Entries land as the
        // node's evidence becomes known — on success from the completed
        // node, on failure from the error's retained prefix — so a node
        // failing mid-sequence keeps the measurements of the commands that
        // already ran.
        let record_evidence = |entries: &[RecordedToolEvidence]| {
            if context.trace_subphase == TraceSubphase::Profiling {
                for entry in entries {
                    let call_index = self.replay_tools.borrow().len();
                    self.replay_tools.borrow_mut().push(
                        TraceToolMeasurement::new(
                            entry.duration_ns.unwrap_or(0) as f64 / 1_000_000_000.0,
                            backend.clone(),
                        )
                        .with_call_index(call_index)
                        .with_disposition(
                            entry.disposition,
                            entry.is_synthetic_observation,
                            entry.diverged,
                        ),
                    );
                }
            }
        };
        let execution = execute_tool_node(dispatcher.as_ref(), node_id, node, &|result| {
            if context.trace_subphase == TraceSubphase::Profiling {
                let status_class = if result.is_timed_out {
                    "timed_out"
                } else if result.exit_code == 0 {
                    "completed"
                } else {
                    "failed"
                };
                self.observe_playback_capture(|capture| {
                    capture.capture_tool_call_terminal(
                        &backend,
                        status_class,
                        Some(result.duration_ns),
                    )
                });
            }
        })
        .await
        // A dispatch-layer error is tool-environment infrastructure (sandbox
        // exec, dead session): trial-local by the whole-system replay
        // record, so it travels typed for the executor's downcast. Policy
        // rejections and nonzero exits are observations, never errors; an
        // integrity failure (corrupt evidence, a violated structural
        // invariant) is run-fatal, never contained. Either way the commands
        // that completed before the failure keep their measured evidence.
        .map_err(|error| {
            record_evidence(error.partial_evidence());
            if error.is_integrity() {
                anyhow::Error::new(TraceError::Other(format!(
                    "tool evidence integrity: {error}"
                )))
            } else {
                anyhow::Error::new(TraceError::ToolEnvironment {
                    stage: ToolEnvironmentStage::Exec,
                    message: error.to_string(),
                })
            }
        })?;
        record_evidence(&execution.evidence);
        let completion_evidence = execution.control.completion_evidence();
        let reply = GraphReply::from_text(execution.output);
        let reply = match completion_evidence {
            Some(evidence) => reply.with_trace_completion(evidence),
            None => reply,
        };
        Ok(reply)
    }
    async fn dispatch(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        self.dispatch_with_options(
            node_id,
            messages,
            max_tokens,
            GraphDispatchOptions::default(),
            on_first_token,
        )
        .await
    }

    async fn dispatch_with_options(
        &self,
        node_id: &str,
        messages: GraphPrompt,
        max_tokens: Option<usize>,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        let context = GraphDispatchContext {
            phase: self.phase,
            trace_subphase: TraceSubphase::Profiling,
            trace_instance: TraceInstanceId::new(self.trace_id.clone()),
        };
        let request = self.publish_request(
            node_id,
            aiperf_workloads::graph::materialize::MaterializedGraphRequest {
                token_ids: None,
                prompt: messages,
                current_turn_messages: None,
                uses_raw_messages: false,
                tools: None,
                model: None,
                additional_body: None,
                max_tokens,
                streaming: true,
            },
            Some(&context),
        );
        self.dispatch_request_with_context(node_id, request, &context, options, on_first_token)
            .await
    }

    async fn dispatch_request_with_context(
        &self,
        node_id: &str,
        request: aiperf_workloads::graph::materialize::MaterializedGraphRequest,
        context: &GraphDispatchContext,
        options: GraphDispatchOptions,
        on_first_token: &dyn Fn(),
    ) -> Result<GraphReply<OpenAiChatMessage>> {
        // A producer classified as history-consumed by the structural guard
        // refuses here if its selected endpoint declares non-text-only output,
        // before materialization or inference. Raw provenance is a proxy, not
        // proof of actual reader behavior. Admission of unreachable nodes stays
        // deferred: the per-stage verdict fires only when the node actually
        // dispatches.
        if let Some(refusal) = self.consumed_output_refusals.borrow().get(node_id) {
            let error = anyhow!(
                "graph node {} output channel {} is consumed as rendered message \
                 history by node {}, but its selected endpoint {} declares no text or \
                 token output; the consumed non-text output cannot be delivered downstream",
                bounded_diagnostic_name(node_id),
                bounded_diagnostic_name(&refusal.channel),
                bounded_diagnostic_name(&refusal.consumer),
                bounded_diagnostic_name(refusal.endpoint),
            );
            tracing::debug!(
                failure_stage = "consumed_nontext_output",
                %error,
                "graph consumed non-text output refused before dispatch"
            );
            return Err(error);
        }
        let aiperf_workloads::graph::materialize::MaterializedGraphRequest {
            token_ids: _,
            prompt,
            current_turn_messages,
            uses_raw_messages,
            tools,
            model: model_override,
            additional_body,
            max_tokens,
            streaming,
        } = request;
        let (node, spliced_replies) = self
            .nodes
            .borrow()
            .get(node_id)
            .map(|bound| (bound.node.clone(), bound.spliced_replies.clone()))
            .ok_or_else(|| anyhow!("graph node {node_id:?} has no execution metadata"))?;
        self.require_live_replies(&node, &spliced_replies)?;
        let authored_input_tokens = self.input_tokens(&node, &spliced_replies);
        let model = model_override
            .or_else(|| metadata_string(&node, "model").map(str::to_string))
            .unwrap_or_else(|| self.model.clone());
        // A node may pin the identity it sends (and reports) to a stable
        // per-call identity: a request-only replay call keeps
        // `request-replay:{trace}:{call}` whatever instance its trace runs as.
        let pinned_identity = metadata_string(
            &node,
            aiperf_core::model::graph::input::RECORD_CORRELATION_ID_METADATA,
        )
        .map(str::to_owned);
        let wire_identity = pinned_identity
            .as_deref()
            .unwrap_or_else(|| self.wire_identity())
            .to_owned();
        // A request-only replay call admitted as a ramp or boundary sample is
        // measured in the warmup metric phase, never in profiling aggregates.
        // A loop priming request belongs to the loop's separate warmup phase
        // and carries a one-token cap; keep its metric role warmup as well.
        let is_loop_primer = node
            .metadata
            .contains_key(aiperf_core::model::graph::input::LOOP_PRIMER_METADATA);
        let metric_phase = if is_loop_primer
            || node
                .metadata
                .contains_key(aiperf_core::model::graph::input::REQUEST_REPLAY_EXCLUSION_METADATA)
        {
            Phase::Warmup
        } else {
            context.phase
        };
        // Readiness already pinned the exact original/canonical presentation,
        // including cached errors. Do not inspect current stage variant caches.
        prompt.validate_publication()?;
        let prepared = self
            .prepared_metadata(
                node_id,
                &node,
                &tools,
                &additional_body,
                &current_turn_messages,
            )
            .inspect_err(|_error| {
                tracing::debug!(
                    failure_stage = "prepared_metadata",
                    "graph request preparation failed"
                );
            })?;
        // The authored map is shared with the cached prepared metadata; only a
        // node that actually carries a dynamo session id pays for a copy.
        let extra_headers = uniquify_dynamo_session_headers(
            (!prepared.extra_headers.is_empty()).then_some(prepared.extra_headers.clone()),
            &wire_identity,
        );
        // A public authored graph that resolves a dataset-level output limit
        // (`dataset.osl`) binds it to the body's generation slot for a node
        // that authored none; the authored per-node value always wins. This is
        // a dispatch fallback, not an authored request target:
        // `requested_output_tokens_authored` below stays keyed on the authored
        // argument, so `RequestedOSLMetric` keeps abstaining exactly as before.
        let body_max_tokens = max_tokens.or_else(|| {
            self.bind_default_output_tokens
                .then_some(self.default_max_tokens)
        });
        let turn = Turn {
            model: Some(model.clone()),
            max_tokens: body_max_tokens
                .map(u32::try_from)
                .transpose()
                .context("graph max_tokens exceeds u32")?,
            ..Turn::default()
        };
        let max_output_tokens = max_tokens.unwrap_or(self.default_max_tokens);
        let dispatch = self
            .endpoint_runtime
            .materialize(GraphEndpointRequest {
                uuid: self
                    .request_ids
                    .mint(&self.trace_id, node_id)
                    .inspect_err(|error| self.reports.record_identity_failure(error))?,
                selector: metadata_string(&node, "endpoint").map(str::to_owned),
                model: model.clone(),
                system_message: self.system_message.clone(),
                turn,
                prompt: Some(prompt),
                current_turn_messages,
                raw_program: uses_raw_messages,
                streaming_source: false,
                metadata: Some(prepared.clone()),
                streaming,
                authored_input_tokens,
                max_output_tokens,
                extra_headers,
                parameters: prepared.parameters.clone(),
                trace_id: wire_identity,
                is_final_turn: self.terminal_nodes.borrow().contains(node_id),
                cancel_after_ns: options.cancel_after_ns,
                session_num: self.session_num,
                phase: metric_phase,
                known_image_count: prepared.known_image_count,
                media_uuid_digest: self.media_uuid_digest().map(str::to_owned),
            })
            .inspect_err(|_error| {
                tracing::debug!(
                    failure_stage = "endpoint_materialize",
                    "graph request preparation failed"
                );
            })?;
        let GraphEndpointDispatch {
            transport,
            request,
            endpoint,
            message_program_policy,
            retained_audio_duration_s,
            input_tokens,
            use_server_token_count,
            grpc_operation,
        } = dispatch;
        // Lower the recorded api_time (and TTFT when present) onto the request so
        // the `dry_run` transport can reproduce the recorded timeline exactly under
        // the `recorded` latency model. Absent on non-recorded graphs → analytic.
        let mut request = request;
        request.asks_for_one_token = is_loop_primer && max_tokens == Some(1);
        request.recorded_api_time_ns =
            metadata_u64(&node, "recorded_api_time_us").map(|us| (us as i64).saturating_mul(1_000));
        request.recorded_ttft_ns =
            metadata_u64(&node, "recorded_ttft_us").map(|us| (us as i64).saturating_mul(1_000));
        let uuid = request.uuid;
        let issue = options.issue.map(|observation| GraphNodeIssueAssociation {
            worker_id: self.worker_id,
            observation,
        });
        let dimensions: ModelEndpoint =
            Dispatcher::inference_dimensions(transport.as_ref(), &request);
        // `register_metadata` discards `worker_id`/`conversation_id` and blanks
        // `correlation_id` unless per-record dimensions are retained, so only pay
        // for these owned strings when the run will actually keep them. Blank
        // `correlation_id` matches the value `register_metadata` would substitute.
        let retain_dimensions = self.observer.retains_record_dimensions();
        // Decoded before any dispatch bookkeeping, so a malformed record fails
        // the node before it is counted as dispatched or registered.
        let agent = self.agent_record(node_id, &node)?;
        // DAG branch tally: dispatching a roster node in the profiling
        // subphase marks its lineage session as spawned. Warmup drains never
        // touch the roster (warmup nodes carry no lineage metadata).
        if context.trace_subphase == TraceSubphase::Profiling
            && let Some(entry) = self.branch_roster.get(node_id)
        {
            if let Some(outcome) = self.branch_outcomes.borrow_mut().get_mut(&entry.session) {
                outcome.dispatched = true;
            }
            self.branch_dispatched_nodes
                .borrow_mut()
                .insert(node_id.to_string());
            // Oracle `_maybe_suspend_parent`: a request-bearing join already
            // satisfied when its parent arrived pops its gate and dispatches
            // through the strategy without suspending, so only a join whose
            // input wait genuinely blocked resumes (`_release_blocked_join`).
            if entry.join && self.suspended_joins.borrow_mut().remove(node_id) {
                self.parents_resumed.set(self.parents_resumed.get() + 1);
            }
        }
        let lineage_session = metadata_string(&node, "lineage_session");
        // Responses contributes only the scalar belonging to its actual cached
        // compiled wires. Chat-policy source evidence keeps its existing gate.
        let audio_duration_s = retained_audio_duration_s.or_else(|| {
            prepared
                .audio_duration_s
                .get()
                .filter(|_| message_program_policy == Some(MessageProgramPolicy::Chat))
        });
        let owner = self
            .owner
            .borrow()
            .upgrade()
            .ok_or_else(|| anyhow!("graph node dispatch requires its native trace owner"))?;
        let registration = self.reports.register(uuid)?;
        let pending = PendingRequestReport::new(
            uuid,
            ReportDemand {
                ingest: IngestDemand::Consume,
                raw_exchange: self.raw_enabled,
                response_capture: true,
            },
            OperationControlPolicy {
                context_overflow_substrings: self.context_overflow_substrings.clone(),
                classify_context_overflow:
                    aiperf_workloads::agentx::scenario::is_context_overflow_response,
            },
        );
        self.arrivals.set(self.arrivals.get().saturating_add(1));
        self.observer.register_metadata(
            uuid,
            RequestMetricMetadata {
                phase: metric_phase,
                client_input_tokens: Some(input_tokens),
                use_server_token_count,
                session_num: Some(self.report_session_num),
                turn_index: metadata_u64(&node, "turn_index")
                    .and_then(|value| u32::try_from(value).ok())
                    .unwrap_or(0),
                // Oracle `agent_depth`: like `turn_index`, kept even when
                // per-record dimensions are blanked.
                agent_depth: metadata_u64(&node, "agent_depth")
                    .and_then(|value| u32::try_from(value).ok())
                    .unwrap_or(0),
                worker_id: retain_dimensions.then(|| self.worker_id.to_string().into()),
                // Execution-instance identity remains in `correlation_id`.
                // Recorded adapters can preserve their public authored session
                // identity explicitly, as Weka does for flattened chains.
                conversation_id: retain_dimensions.then(|| {
                    metadata_string(&node, "artifact_conversation_id")
                        .unwrap_or(self.trace_id.as_str())
                        .to_owned()
                }),
                dimensions,
                // DAG-lowered nodes carry a lineage session shared across every
                // turn of the branch (oracle `x_correlation_id` scope); flat
                // graph nodes keep per-node identity.
                // A node may pin its record identity to the identity it sends
                // (request-only replay reports `request-replay:{trace}:{call}`).
                correlation_id: Some(if retain_dimensions {
                    match (pinned_identity, lineage_session) {
                        (Some(identity), _) => identity,
                        (None, Some(session)) => format!("{}:{session}", self.trace_id),
                        (None, None) => format!("{}:{node_id}", self.trace_id),
                    }
                } else {
                    String::new()
                }),
                // Oracle branch lineage: parent/root correlation ids exist only
                // on DAG-lowered nodes, and like `correlation_id` are blanked
                // unless per-record dimensions are retained.
                parent_correlation_id: if retain_dimensions {
                    metadata_string(&node, "lineage_parent")
                        .map(|parent| format!("{}:{parent}", self.trace_id))
                } else {
                    None
                },
                root_correlation_id: if retain_dimensions {
                    metadata_string(&node, "lineage_root")
                        .map(|root| format!("{}:{root}", self.trace_id))
                } else {
                    None
                },
                // Graph-engine cache-bust markers (per-conversation, own
                // minting) are not threaded into raw-export provenance here;
                // the agentic-replay path stamps them at `stamp_identity`.
                cache_bust_marker: None,
                cache_bust_target: None,
                audio_duration_s,
                has_credit_timestamp: issue.is_some(),
                // `max_tokens` is optional per graph node; an unauthored node
                // falls back to `default_max_tokens` for the dispatch budget and,
                // on a public authored graph that resolved `dataset.osl`, for the
                // body's generation slot — but that fallback must not be reported
                // as an authored OSL target: Python's `RequestedOSLMetric` raises
                // `NoMetricValue` when the trace never set `max_tokens`.
                requested_output_tokens_authored: max_tokens.is_some(),
                agent,
                outside_slice: node
                    .metadata
                    .get(aiperf_core::model::graph::input::LOOP_OUTSIDE_SLICE_METADATA)
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false),
                slice_lane: node
                    .metadata
                    .get(aiperf_core::model::graph::input::LOOP_SLICE_LANE_METADATA)
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|lane| u32::try_from(lane).ok()),
                asked_for_one_token: is_loop_primer && max_tokens == Some(1),
                ..RequestMetricMetadata::default()
            },
        );
        // Absent issuance still needs an observer slot, but its late bookkeeping
        // arrival is never exposed as credit issuance. A real tick zero is present.
        let arrival_ns = issue
            .map_or_else(|| self.clock.now_ns(), |issue| issue.observation.clock_ns)
            .saturating_sub(self.run_origin_ns);
        self.request_observer.on_arrival(
            uuid,
            arrival_ns,
            input_tokens
                .map(|count| usize::try_from(count).unwrap_or(usize::MAX))
                .unwrap_or_default(),
            max_output_tokens,
        );
        // Recorded-response contexts replay complete authored input and never
        // continue from a live Responses chain head, including one inherited
        // from a live-reply FORK parent. Other graph sources keep their existing
        // chaining behavior unless lowering explicitly disables it.
        let allows_response_chaining = !node
            .metadata
            .get(aiperf_core::model::graph::input::RESPONSE_CHAINING_DISABLED_METADATA)
            .and_then(Value::as_bool)
            .unwrap_or(false);
        // Responses continuation state keys by the DAG branch, not the trace:
        // sibling FORK branches must each find the parent's chain head.
        // A FORK node's `fork_parent` key is read (never consumed)
        // when the branch has no entry of its own yet — oracle
        // `seed_from_parent` copies `previous_response_id` into every child.
        let responses_continuation_keys = allows_response_chaining
            .then_some(lineage_session)
            .flatten()
            .map(
                |session| aiperf_core::request_execution::dispatch::ResponsesContinuationKeys {
                    session: format!("{}:{session}", self.trace_id),
                    fork_parent: (metadata_string(&node, "lineage_mode") == Some("fork"))
                        .then(|| metadata_string(&node, "lineage_parent"))
                        .flatten()
                        .map(|parent| format!("{}:{parent}", self.trace_id)),
                },
            );
        let turn = PreparedTurn {
            parent_correlation_id: None,
            is_spawn: false,
            runtime_session_id: self.trace_id.clone(),
            responses_continuation_keys,
            request,
            model,
            endpoint,
            endpoint_aware: true,
            allows_response_chaining,
            data_policy: TurnDataPolicy::ordinary(),
            // Graph traces are dispatched directly by their placement and
            // never routed as credits.
            deferred: None,
        };
        // Per-turn content-retention authority comes from the actual turn data
        // policy — never the endpoint selector. The graph dispatch path builds
        // every turn as `ordinary()`; a future restricted variant must revoke
        // selected publication at the terminal join instead of retaining text.
        let selected_text_authorized = turn.data_policy.retain_raw_exchange();
        let dispatch = match grpc_operation {
            Some(operation) => operation::GraphPreparedDispatch::Grpc(Box::new(
                PreparedGrpcDispatch::new(turn, operation),
            )),
            None => operation::GraphPreparedDispatch::Http(Box::new(turn)),
        };
        // A planned-abort node's own client cancellation is an expected plan
        // outcome, not a failure: it must not mark the node failed (which would
        // flag successors' `predecessor_failed`) nor enter the error count. The
        // same rule the executor applies decides it: only a cancellation under
        // the plan's own deadline is excused, never one under an earlier
        // competing deadline.
        let planned_abort = aiperf_workloads::graph::executor::planned_abort_won(&node, &options);
        let accepted = node_task::AcceptedGraphNode {
            node_id: node_id.to_owned(),
            node,
            context: context.clone(),
            uuid,
            issue,
            selected_text_authorized,
            max_output_tokens,
            input_tokens,
        };
        let cancellation = CancellationToken::new();
        let _waiter = operation::GraphOperationWaiter(cancellation.clone());
        let (first, mut first_received) = tokio::sync::oneshot::channel();
        let (reply, mut execution) = tokio::sync::oneshot::channel();
        let report = operation::GraphRequestReport::new(self.observer.clone(), pending);
        let owned_registration = registration.clone();
        self.reports.spawn(registration, async move {
            let operation = owner.clone().run_accepted_node(
                accepted,
                node_task::AcceptedGraphOperation {
                    transport,
                    dispatch,
                    report,
                    registration: owned_registration,
                    cancellation,
                    first,
                    reply,
                },
            );
            let result = std::panic::AssertUnwindSafe(operation)
                .catch_unwind()
                .await
                .unwrap_or(Err(RequestReportError::TaskPanicked));
            if let Err(error) = &result {
                let _ = owner.events.emit(GraphExecutionEvent::ReportFailure {
                    trace_id: owner.trace_id.clone(),
                    error: error.to_string(),
                });
            }
            result
        });
        let mut has_first = false;
        loop {
            tokio::select! {
                biased;
                first = &mut first_received, if !has_first => {
                    has_first = true;
                    if first.is_ok() { on_first_token(); }
                }
                result = &mut execution => {
                    let result = result.map_err(|_| anyhow!("native graph node owner lost its execution delivery"))?;
                    let failed = result.as_ref().map_or(true, |reply| match reply.status {
                        GraphReplyStatus::Failed => true,
                        GraphReplyStatus::Cancelled => !planned_abort,
                        _ => false,
                    });
                    if failed {
                        self.failed_nodes.borrow_mut().insert(node_id.to_owned());
                    }
                    return result;
                }
            }
        }
    }
}

/// Merge and validate generation metadata authored by native-graph lowering.
/// This graph-owned vocabulary is supported in every feature view.
fn native_graph_generation_body(node: &LlmNode) -> Result<Option<Map<String, Value>>> {
    let Some(generation) = node.metadata.get(GENERATION_METADATA_KEY) else {
        return Ok(None);
    };
    let body = generation.as_object().ok_or_else(|| {
        anyhow!(
            "graph node generation metadata {:?} must be an object",
            GENERATION_METADATA_KEY
        )
    })?;
    const FIELDS: &[&str] = &[
        "min_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
    ];
    if let Some(field) = body.keys().find(|field| !FIELDS.contains(&field.as_str())) {
        anyhow::bail!("graph node generation metadata has unsupported field {field:?}");
    }
    Ok(Some(body.clone()))
}

impl EngineGraphSink {
    /// Planned agent-workload record facts stamped by the `generated_agent`
    /// lowering, with `predecessor_failed` resolved against this trace's
    /// failed nodes. `None` for every other graph source.
    ///
    /// # Errors
    ///
    /// Fails the dispatch when the metadata does not decode. The lowering is
    /// its only producer — it serializes this same type, and every authored
    /// lowering refuses the reserved key — so a malformed value is a broken
    /// internal invariant. Dropping it would silently remove the request from
    /// the plan-fidelity gate and from `sessions_started`.
    fn agent_record(
        &self,
        node_id: &str,
        node: &LlmNode,
    ) -> Result<Option<Box<aiperf_core::model::metrics::ingest::AgentRecordFields>>> {
        let Some(value) = node.metadata.get(AGENT_RECORD_METADATA_KEY) else {
            return Ok(None);
        };
        // `AgentRecordFields` owns every field, so `&Value` deserializes it
        // directly and the dispatch path does not clone the metadata JSON.
        let mut fields = aiperf_core::model::metrics::ingest::AgentRecordFields::deserialize(value)
            .with_context(|| {
                format!(
                    "graph node {node_id:?} carries malformed {AGENT_RECORD_METADATA_KEY:?} \
                     metadata"
                )
            })?;
        let failed = self.failed_nodes.borrow();
        fields.predecessor_failed = Some(
            node.metadata
                .get(AGENT_DEPENDENCIES_METADATA_KEY)
                .and_then(Value::as_array)
                .is_some_and(|dependencies| {
                    dependencies
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|dependency| failed.contains(dependency))
                }),
        );
        Ok(Some(Box::new(fields)))
    }

    fn into_owned(self) -> Rc<Self> {
        let sink = Rc::new(self);
        *sink.owner.borrow_mut() = Rc::downgrade(&sink);
        sink
    }

    /// The identity this trace's requests carry on the wire: the continued
    /// session's `request_identity` override when one was handed over, else
    /// the trace id. Mirrors `GraphTraceProgram::wire_identity`.
    fn wire_identity(&self) -> &str {
        self.request_identity.as_deref().unwrap_or(&self.trace_id)
    }

    fn prepare_current_publication(
        &self,
        node_id: &str,
        request: &mut aiperf_workloads::graph::materialize::MaterializedGraphRequest,
        context: Option<&GraphDispatchContext>,
    ) -> Result<()> {
        if request.current_turn_messages.is_none() {
            return Ok(());
        }
        let node = self
            .nodes
            .borrow()
            .get(node_id)
            .map(|bound| bound.node.clone())
            .ok_or_else(|| anyhow!("graph node has no current-input preparation metadata"))?;
        let prepared = self.prepared_metadata(
            node_id,
            &node,
            &request.tools,
            &request.additional_body,
            &request.current_turn_messages,
        )?;
        // Reuse only the same frozen source. This publishes the cold result's
        // owner itself, so clearing stage metadata cannot retarget an old request.
        request.current_turn_messages = prepared.current_turn_messages.clone();
        let model = request
            .model
            .clone()
            .or_else(|| metadata_string(&node, "model").map(str::to_owned))
            .unwrap_or_else(|| self.model.clone());
        let mut input = GraphEndpointRequest::new(
            // Preparation-only probe: never dispatched or admitted to the mint.
            Uuid::nil(),
            model.clone(),
            Turn {
                model: Some(model),
                ..Turn::default()
            },
            request.streaming,
            request.max_tokens.unwrap_or(self.default_max_tokens),
            self.trace_id.clone(),
            context.map_or(self.phase, |context| context.phase),
        )
        .with_current_turn_messages(request.current_turn_messages.clone());
        input.system_message = self.system_message.clone();
        input.selector = metadata_string(&node, "endpoint").map(str::to_owned);
        self.endpoint_runtime.prepare_current_input(&input)
    }

    /// Install one driver-authorized stage before the shared executor runs it.
    ///
    /// Stage identity remains trace-local while node metadata and terminal-node
    /// classification are replaced atomically on this worker thread. Parsed
    /// metadata cannot carry across an authored rewrite of the same node id.
    fn configure_stage(&self, plan: &GraphTracePlan, dispatcher: Option<Rc<dyn ToolDispatcher>>) {
        *self.nodes.borrow_mut() = plan
            .graph
            .nodes
            .iter()
            .filter_map(|(node_id, node)| {
                node.as_llm()
                    .map(|node| (node_id.clone(), BoundGraphNode::bind(&plan.graph, node)))
            })
            .collect();
        self.prepared_metadata.borrow_mut().clear();
        self.consumed_output_refusals.borrow_mut().clear();
        self.envelope_specs.prune();
        self.prompt_variants.borrow_mut().clear();
        self.prepare_prompt_variant(&plan.graph, self.phase);
        *self.terminal_nodes.borrow_mut() = terminal_graph_nodes(plan);
        *self.tool_dispatcher.borrow_mut() = dispatcher;
        self.prepare_static_requests(&plan.graph);
        self.prepare_consumed_output_refusals(&plan.graph);
    }

    fn media_uuid_digest(&self) -> Option<&str> {
        self.cache_bust_media_uuids
            .then(|| {
                self.cache_bust_marker
                    .as_deref()
                    .and_then(aiperf_core::model::exchange::cache_bust::rid_digest)
            })
            .flatten()
    }

    fn prepare_prompt_variant(&self, graph: &GraphRecord, phase: Phase) {
        if phase == Phase::Profiling
            && self.cache_bust_marker.is_none()
            && !graph
                .nodes
                .values()
                .filter_map(|node| node.as_llm())
                .any(|node| {
                    node.request
                        .as_ref()
                        .is_some_and(|request| request.uses_recorded_raw_messages())
                })
        {
            return;
        }
        let role = if self.cache_bust_target
            == aiperf_workloads::input::graph_input::CacheBustTarget::WarmupIsolationSystem
        {
            "system"
        } else {
            "user"
        };
        match GraphPromptVariant::prepare(
            graph,
            self.segments.as_ref(),
            self.cache_bust_marker
                .as_deref()
                .map(|marker| (marker, role)),
        ) {
            Ok(variant) => self.prompt_variants.borrow_mut().push(variant),
            Err(error) => self
                .prompt_variants
                .borrow_mut()
                .push(GraphPromptVariant::admission_failure(graph, &error)),
        }
    }

    /// Recompute the per-stage consumed-non-text refusal verdicts from the
    /// admitted graph's validated splice inventory and each node's selected
    /// endpoint declarations. Runs at stage install beside
    /// `prepare_static_requests`; the verdict map was cleared with
    /// `prepared_metadata` earlier in `configure_stage`, so no verdict
    /// survives a stage rewrite. Endpoint selection is phase-independent
    /// (`resolve_profile` takes no phase) and cache-bust prompt variants
    /// preserve every splice, so one verdict per producer covers both phases.
    ///
    /// A producer is refused when the structural history predicate holds:
    /// some consumer's program splices the producer's output channel and that
    /// selected consumer reads inherited text or lowered wires. NIM current
    /// pairing is conditional on its own successfully projected image scope;
    /// required current-only policies ignore the raw provenance proxy. For
    /// unenrolled consumers raw provenance is still a structural proxy,
    /// not proof that the selected formatter reads that history. Unknown or
    /// unresolvable selections abstain: the guard cannot establish
    /// consumption there, which is not proof of no consumption — the
    /// under-refusal residual is accepted, and the node still fails at its
    /// own dispatch under the existing resolver rules.
    fn prepare_consumed_output_refusals(&self, graph: &GraphRecord) {
        // Consumer side: channel -> one consuming node, in deterministic
        // `BTreeMap` node order. A count/timing-only dependency or an edge
        // alone is not consumption; only the validated splice inventory is.
        let mut consumed_by: HashMap<&str, &str> = HashMap::new();
        for (consumer_id, node) in graph
            .nodes
            .iter()
            .filter_map(|(id, node)| node.as_llm().map(|node| (id, node)))
        {
            let Some(facts) = self.node_endpoint_facts(node) else {
                continue;
            };
            let Ok(channels) = node.splice_channels(graph) else {
                // An invalid program identity cannot establish consumption;
                // the node fails at its own dispatch under existing rules.
                continue;
            };
            let channels: Vec<_> = channels.collect();
            if channels.is_empty() {
                continue;
            }
            let renders_history = match facts.graph_input_consumption {
                Some(GraphInputConsumption::AllImagesCurrentTexts) => {
                    // Only successful current-image projection switches NIM to
                    // current pairing. Unknown, empty and malformed scopes keep
                    // the conservative inherited-text verdict. Probe only here,
                    // cold at stage install, never on the dispatch path.
                    facts.splices_lowered_wires || self.node_current_images(node) != Some(true)
                }
                Some(_) => facts.splices_lowered_wires || facts.needs_graph_logical_text,
                None => {
                    node.request
                        .as_ref()
                        .is_some_and(|request| request.uses_recorded_raw_messages())
                        || facts.splices_lowered_wires
                        || facts.needs_graph_logical_text
                }
            };
            if !renders_history {
                continue;
            }
            for channel in channels {
                consumed_by.entry(channel).or_insert(consumer_id.as_str());
            }
        }
        let mut refusals = self.consumed_output_refusals.borrow_mut();
        for (node_id, node) in graph
            .nodes
            .iter()
            .filter_map(|(id, node)| node.as_llm().map(|node| (id, node)))
        {
            let Some(consumer) = consumed_by.get(node.output.as_str()) else {
                continue;
            };
            let Some(facts) = self.node_endpoint_facts(node) else {
                // The producer's own selection is unresolvable; its dispatch
                // fails with the authoritative resolver error, so the guard
                // abstains rather than replacing that failure.
                continue;
            };
            // Producer side keys only on the selected descriptor's declared
            // output modalities — never `produces_tokens` (a
            // produces_tokens=false endpoint can still declare text output)
            // and never endpoint names. Mixed output with a Text or Tokens
            // leg stays allowed.
            let modalities = facts.descriptor.output_modalities;
            if modalities.contains(&Modality::Text) || modalities.contains(&Modality::Tokens) {
                continue;
            }
            refusals.insert(
                node_id.clone(),
                ConsumedOutputRefusal {
                    channel: node.output.clone(),
                    consumer: (*consumer).to_owned(),
                    endpoint: facts.descriptor.id,
                },
            );
        }
    }

    /// Cold-only conditional-consumer probe. Reuse the SAME projector and image
    /// fact as formatter_turn; any unreadable/malformed scope remains unknown.
    fn node_current_images(&self, node: &LlmNode) -> Option<bool> {
        use aiperf_core::segment_store::segment::ContentKind;
        let wires = node
            .current_turn_messages
            .as_ref()?
            .iter()
            .map(|handle| {
                if self.segments.required_node(*handle).ok()?.kind() != ContentKind::Message {
                    return None;
                }
                self.segments.shared(self.segments.view(*handle).ok()?).ok()
            })
            .collect::<Option<Vec<_>>>()?;
        current_media::project(&wires, GraphInputConsumption::AllImagesCurrentTexts)
            .ok()
            .map(|media| current_media::has_images(&media))
    }

    /// Resolve the selected endpoint's declared consumption facts for one
    /// node using the same selection inputs dispatch uses: the node's
    /// endpoint selector (or the run default profile) and its static
    /// streaming flag. `None` abstains per the guard contract.
    fn node_endpoint_facts(&self, node: &LlmNode) -> Option<SelectedGraphEndpointFacts> {
        let mut input = GraphEndpointRequest::new(
            // Preparation-only probe: never dispatched or admitted to the mint.
            Uuid::nil(),
            self.model.clone(),
            Turn::default(),
            node.streaming,
            self.default_max_tokens,
            self.trace_id.clone(),
            self.phase,
        );
        input.system_message = self.system_message.clone();
        input.selector = metadata_string(node, "endpoint").map(str::to_owned);
        self.endpoint_runtime.selected_endpoint_facts(&input)
    }

    fn prepare_static_requests(&self, graph: &GraphRecord) {
        let materializer = SegmentItemsMaterializer::new(self.segments.clone());
        for (node_id, node) in graph
            .nodes
            .iter()
            .filter_map(|(id, node)| node.as_llm().map(|node| (id, node)))
        {
            // Trace-local warmup can dispatch through a profiling-phase sink.
            // Prepare both envelope phases without baking numeric caps into them.
            for phase in [Phase::Profiling, Phase::Warmup] {
                // Invalid or not-yet-landed metadata still fails at dispatch,
                // not while admitting an unreachable node or streaming stage.
                if self
                    .prepare_static_request(node_id, node, graph, &materializer, phase)
                    .is_err()
                {
                    tracing::debug!(
                        failure_stage = "admission_metadata",
                        "graph metadata remains deferred to dispatch"
                    );
                }
            }
        }
    }

    fn prepare_static_request(
        &self,
        node_id: &str,
        node: &LlmNode,
        graph: &GraphRecord,
        materializer: &SegmentItemsMaterializer,
        phase: Phase,
    ) -> Result<()> {
        let static_prompt = materializer.static_prompt(graph, node).ok().flatten();
        let has_static_prompt = static_prompt.is_some();
        let mut request =
            aiperf_workloads::graph::materialize::GraphRequestMaterializer::materialize(
                materializer,
                node,
                static_prompt.unwrap_or_else(GraphPrompt::empty),
            )?;
        if has_static_prompt {
            request = self.publish_request(
                node_id,
                request,
                Some(&GraphDispatchContext {
                    phase,
                    trace_subphase: TraceSubphase::Profiling,
                    trace_instance: TraceInstanceId::new(self.trace_id.clone()),
                }),
            );
            request.prompt.validate_publication()?;
        }
        let uses_raw_messages = request.uses_raw_messages;
        let prepared = self.prepared_metadata(
            node_id,
            node,
            &request.tools,
            &request.additional_body,
            &request.current_turn_messages,
        )?;
        let model = request
            .model
            .or_else(|| metadata_string(node, "model").map(str::to_owned))
            .unwrap_or_else(|| self.model.clone());
        let body_max_tokens = request.max_tokens.or_else(|| {
            self.bind_default_output_tokens
                .then_some(self.default_max_tokens)
        });
        let mut input = GraphEndpointRequest::new(
            // Preparation-only probe: never dispatched or admitted to the mint.
            Uuid::nil(),
            model.clone(),
            Turn {
                model: Some(model),
                max_tokens: body_max_tokens
                    .map(u32::try_from)
                    .transpose()
                    .context("graph max_tokens exceeds u32")?,
                ..Turn::default()
            },
            request.streaming,
            request.max_tokens.unwrap_or(self.default_max_tokens),
            self.trace_id.clone(),
            phase,
        );
        input.system_message = self.system_message.clone();
        input.selector = metadata_string(node, "endpoint").map(str::to_owned);
        input.metadata = Some(prepared.clone());
        input.raw_program = uses_raw_messages;
        input.current_turn_messages = prepared.current_turn_messages.clone();
        if has_static_prompt {
            input.prompt = Some(request.prompt);
        }
        let policy = self.endpoint_runtime.prepare_program(input)?;
        // Never decode prefilter Responses media, including clips that the
        // formatter drops. Preserve the existing Chat-only source observation.
        if policy == Some(MessageProgramPolicy::Chat) && prepared.audio_duration_s.get().is_none() {
            prepared.audio_duration_s.set(node_measured_audio_duration(
                graph,
                node,
                self.segments.as_ref(),
            ));
        }
        Ok(())
    }

    fn did_drain_terminal_record(&self, is_profiling: bool) {
        self.terminal_records
            .set(self.terminal_records.get().saturating_add(1));
        if is_profiling {
            self.profiling_records
                .set(self.profiling_records.get().saturating_add(1));
        }
    }

    fn verify_finalized_records(&self) -> Result<()> {
        // The observer is shared across the worker's traces, so its global
        // `arrival_count`/retained counts are cumulative; the per-trace invariant
        // is that every request this trace registered emitted exactly one record.
        // Each emitted record was drained (`take_terminal` removed its slot), so
        // `arrivals == emitted` also implies this trace left nothing retained.
        let arrivals = self.arrivals.get();
        let emitted = self.terminal_records.get();
        ensure!(
            arrivals == emitted,
            "graph trace {:?} registered {arrivals} requests but emitted {emitted} metric records",
            self.trace_id
        );
        Ok(())
    }

    /// The request's input length: the node's authored `input_tokens` plus,
    /// when that excludes them, the captured token count of every live reply
    /// its prompt splices (the linear engine's `request_tokens` adds captured
    /// reply counts the same way). A spliced reply that was never written —
    /// failed, cancelled, or chopped away with its producer — contributes nothing,
    /// as it contributes nothing to the prompt; a written reply of unknown
    /// count leaves the length unknown rather than understated.
    fn input_tokens(&self, node: &LlmNode, spliced_replies: &[String]) -> Option<u64> {
        let authored = metadata_u64(node, "input_tokens")?;
        let captured = self.reply_tokens.borrow();
        spliced_replies
            .iter()
            .try_fold(authored, |total, channel| match captured.get(channel) {
                None => Some(total),
                Some(tokens) => tokens.map(|tokens| total.saturating_add(tokens)),
            })
    }

    /// Refuse a node whose history must hold every live reply it splices
    /// ([`LIVE_REPLIES_REQUIRED_METADATA`], `message_array_without_responses`)
    /// when a surviving producer never captured one, naming the turn whose
    /// reply is missing, as the linear engine refuses the snapshot turn after
    /// it. A producer removed by a loop frontier chop is not a failed or
    /// cancelled producer: its unavailable reply adds nothing to the resumed
    /// prompt, just as a chopped reply adds no input tokens.
    fn require_live_replies(&self, node: &LlmNode, spliced_replies: &[String]) -> Result<()> {
        if !node
            .metadata
            .get(LIVE_REPLIES_REQUIRED_METADATA)
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Ok(());
        }
        let captured = self.reply_tokens.borrow();
        let nodes = self.nodes.borrow();
        let Some(missing) = spliced_replies.iter().find(|channel| {
            !captured.contains_key(channel.as_str())
                && nodes
                    .values()
                    .any(|bound| bound.node.output == channel.as_str())
        }) else {
            return Ok(());
        };
        let producer = nodes
            .values()
            .map(|bound| bound.node.as_ref())
            .find(|producer| producer.output == *missing);
        let conversation = producer
            .and_then(|producer| metadata_string(producer, "conversation_id"))
            .or_else(|| metadata_string(node, "conversation_id"))
            .unwrap_or_default();
        let turn = producer
            .and_then(|producer| metadata_u64(producer, "turn_index"))
            .map_or_else(|| "?".to_owned(), |turn| turn.to_string());
        Err(anyhow!(
            "conversation {conversation:?} is missing the live response after snapshot turn {turn}"
        ))
    }

    /// Record a completed live reply's token count against its output channel.
    fn capture_reply_tokens(&self, node: &LlmNode, tokens: Option<u64>) {
        if node.recorded_assistant_response.is_none() {
            self.reply_tokens
                .borrow_mut()
                .insert(node.output.clone(), tokens);
        }
    }

    fn metadata_handle(&self, node: &LlmNode, name: &str) -> Result<Option<Handle>> {
        metadata_u64(node, name)
            .map(|index| Ok(Handle::from_raw(index)))
            .transpose()
    }

    /// Decode (once per node) and cache the authored dispatch metadata backing
    /// this node's segment handles, so repeated dispatches of the same node reuse
    /// the parsed values instead of re-reading segment bytes each fire. Errors
    /// surface on the first dispatch of the offending node, exactly as when the
    /// handles were decoded inline per dispatch.
    fn prepared_metadata(
        &self,
        node_id: &str,
        node: &LlmNode,
        tools: &Option<Bytes>,
        additional_body: &Option<Bytes>,
        current_turn_messages: &Option<CurrentTurnMessages>,
    ) -> Result<Rc<PreparedNodeMetadata>> {
        if let Some(prepared) = self.prepared_metadata.borrow().get(node_id).cloned()
            && prepared.request_tools == *tools
            && prepared.request_extra_body == *additional_body
            && match (&prepared.current_turn_messages, current_turn_messages) {
                (None, None) => true,
                (Some(left), Some(right)) => left.same_source(right),
                _ => false,
            }
        {
            return Ok(prepared);
        }
        let extra_headers: BTreeMap<String, String> =
            self.raw_string_map(node, "extra_headers_handle")?;
        let mut raw_tools = self.raw_array(node, "tools_handle")?;
        let raw_system = self.raw_array(node, "raw_system_handle")?;
        let mut extra_body = self.raw_object(node, "extra_body_handle")?;
        let parameters = self.raw_string_map(node, "request_parameters_handle")?;
        if let Some(wire) = tools.as_ref() {
            raw_tools = Some(serde_json::from_slice(wire).context("decoding typed graph tools")?);
        }
        if let Some(wire) = additional_body.as_ref() {
            extra_body =
                Some(serde_json::from_slice(wire).context("decoding typed graph additional body")?);
        }
        let mut extra_body = extra_body.unwrap_or_default();
        if let Some(generation) = native_graph_generation_body(node)? {
            for (field, value) in generation {
                extra_body.entry(field).or_insert(value);
            }
        }
        let extra_body = (!extra_body.is_empty()).then_some(extra_body);
        let token_ids = self.node_token_ids(node)?;
        let prepared = Rc::new(PreparedNodeMetadata {
            request_tools: tools.clone(),
            request_extra_body: additional_body.clone(),
            current_turn_messages: current_turn_messages.clone(),
            compiled_inputs: RefCell::new(Vec::new()),
            envelopes: self
                .envelope_specs
                .intern(raw_tools, raw_system, extra_body)?,
            token_ids,
            extra_headers: Rc::new(extra_headers),
            parameters,
            known_image_count: self
                .nodes
                .borrow()
                .get(node_id)
                .and_then(|bound| bound.known_image_count),
            audio_duration_s: Cell::new(None),
        });
        self.prepared_metadata
            .borrow_mut()
            .insert(node_id.to_string(), prepared.clone());
        Ok(prepared)
    }

    /// Resolve the node's typed token-ID segment, if its source planned one.
    ///
    /// Mirrors the dataset path (`Turn::raw_token_ids` and the pre-serialized
    /// wire): the handle must name a non-empty `TokenIds` segment, and anything
    /// else is refused rather than reinterpreted.
    fn node_token_ids(&self, node: &LlmNode) -> Result<Option<NodeTokenIds>> {
        let Some(handle) = self.metadata_handle(node, TOKEN_IDS_HANDLE_METADATA_KEY)? else {
            return Ok(None);
        };
        // The dataset's resolver, owned by the segment store: one kind check for
        // every consumer of a token-native handle.
        let ids = self
            .segments
            .required_token_ids(handle)
            .with_context(|| format!("graph metadata {TOKEN_IDS_HANDLE_METADATA_KEY:?}"))?
            .to_vec();
        let wire = self.segments.shared(self.segments.view(handle)?)?;
        Ok(Some(NodeTokenIds { ids, wire }))
    }

    fn raw_value(&self, node: &LlmNode, name: &str) -> Result<Option<Value>> {
        let Some(handle) = self.metadata_handle(node, name)? else {
            return Ok(None);
        };
        let stored = self.segments.required_node(handle)?;
        let wire = match stored.metadata {
            ContentMetadata::Raw | ContentMetadata::Message { .. } => {
                self.segments.bytes(self.segments.view(handle)?)?
            }
            _ => {
                return Err(anyhow!(
                    "graph metadata {name:?} handle {handle} contains {}, expected raw JSON",
                    stored.kind_name()
                ));
            }
        };
        serde_json::from_slice(wire)
            .map(Some)
            .with_context(|| format!("decoding graph metadata {name:?} handle {handle}"))
    }

    fn raw_array(&self, node: &LlmNode, name: &str) -> Result<Option<Vec<Value>>> {
        match self.raw_value(node, name)? {
            None => Ok(None),
            Some(Value::Array(values)) => Ok(Some(values)),
            Some(_) => Err(anyhow!("graph metadata {name:?} must be a JSON array")),
        }
    }

    fn raw_object(&self, node: &LlmNode, name: &str) -> Result<Option<Map<String, Value>>> {
        match self.raw_value(node, name)? {
            None => Ok(None),
            Some(Value::Object(values)) => Ok(Some(values)),
            Some(_) => Err(anyhow!("graph metadata {name:?} must be a JSON object")),
        }
    }

    /// A string-valued metadata object, collected in authored order.
    fn raw_string_map<C>(&self, node: &LlmNode, name: &str) -> Result<C>
    where
        C: Default + FromIterator<(String, String)>,
    {
        let Some(values) = self.raw_object(node, name)? else {
            return Ok(C::default());
        };
        values
            .into_iter()
            .map(|(key, value)| match value {
                Value::String(value) => Ok((key, value)),
                _ => Err(anyhow!(
                    "graph metadata {name:?} field {key:?} must be a string"
                )),
            })
            .collect()
    }
}

fn terminal_graph_nodes(plan: &GraphTracePlan) -> HashSet<String> {
    let nonterminal = plan
        .graph
        .edges
        .iter()
        .filter(|edge| edge.target != aiperf_core::model::graph::model::END_NODE_ID)
        .map(|edge| edge.source.as_str())
        .collect::<HashSet<_>>();
    plan.graph
        .nodes
        .keys()
        .filter(|node| !nonterminal.contains(node.as_str()))
        .cloned()
        .collect()
}

pub fn metadata_string<'a>(node: &'a LlmNode, name: &str) -> Option<&'a str> {
    node.metadata.get(name).and_then(Value::as_str)
}

/// Bounded single-line rendering of one authored graph identifier for a
/// refusal diagnostic: `Debug` quoting escapes control characters, and an
/// over-long quoted form is cut at a UTF-8 char boundary so the identifier
/// stays recognizable without flooding the retained diagnostic. The full
/// quoted form is materialized before the cut — only the rendered field is
/// bounded. Accepted graph names are never restricted, and the executor's
/// outer failure wrapper keeps its existing rendering.
fn bounded_diagnostic_name(name: &str) -> String {
    const MAX_QUOTED_CHARS: usize = 128;
    let quoted = format!("{name:?}");
    if quoted.chars().count() <= MAX_QUOTED_CHARS {
        return quoted;
    }
    let head: String = quoted.chars().take(MAX_QUOTED_CHARS).collect();
    format!("{head}…[truncated]")
}

pub fn metadata_u64(node: &LlmNode, name: &str) -> Option<u64> {
    node.metadata.get(name).and_then(Value::as_u64)
}

/// Snapshot the sink's accumulated prefix-cache block totals for the terminal
/// supplement; `None` when no call carried the loader metadata.
fn prefix_cache_blocks_snapshot(
    accumulator: &aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator,
) -> Option<aiperf_workloads::graph::supplement::PrefixCacheBlocks> {
    let mut blocks = aiperf_workloads::graph::supplement::PrefixCacheBlocks::new();
    if let Some((hit, total)) = accumulator.block_counts(Some("warmup")) {
        blocks = blocks.with_warmup(
            aiperf_workloads::graph::supplement::PrefixCachePhaseBlocks::new(hit, total),
        );
    }
    if let Some((hit, total)) = accumulator.block_counts(Some("profiling")) {
        blocks = blocks.with_profiling(
            aiperf_workloads::graph::supplement::PrefixCachePhaseBlocks::new(hit, total),
        );
    }
    (!blocks.is_empty()).then_some(blocks)
}

/// Accumulate one terminal call's optional loader block metadata under its
/// actual lifecycle scope.
///
/// A call is warmup when either its run phase is the warmup phase or it is the
/// trace-local warmup section of a profiling trace. The trace subphase alone
/// cannot say so: a warmup phase executes its traces' measured program under
/// the `Profiling` subphase, which is that trace's record partition.
fn accumulate_prefix_cache_blocks(
    accumulator: &mut aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator,
    phase: Phase,
    subphase: TraceSubphase,
    hit_blocks: Option<i64>,
    total_blocks: Option<i64>,
) {
    let scope = match (phase, subphase) {
        (Phase::Warmup, _) | (_, TraceSubphase::Warmup) => "warmup",
        (Phase::Profiling, TraceSubphase::Profiling) => "profiling",
    };
    accumulator.add_metadata(scope, hit_blocks, total_blocks);
}

/// Append this trace instance's suffix to the authored dynamo session headers.
///
/// The authored map arrives shared with the node's cached prepared metadata, so
/// a node that carries no `x-dynamo-session-id` (or whose trace id has no
/// instance part) returns that same owner without copying its entries.
///
/// The suffix is the trace's **own identity**, not the phase executing now. A
/// phase-qualified suffix would make a trace minted in warm-up and resumed in
/// profiling present a *different* `x-dynamo-session-id` to the engine. The engine therefore saw a new session and dropped the prefix
/// cache — defeating the KV reuse the warm-up handoff exists for. A per-phase
/// variant cannot appear in a session identity that has to survive a phase
/// change.
///
/// The identity is `phase-N::<template>::instance-K` for a phase-owned source
/// and `<template>::<uuid>::instance-K` for a pressure source, so it is already
/// unique per trace and already stable across a resume: a resumed trace keeps
/// the phase that minted it. Using it whole also stops the suffix being
/// recovered by splitting on the first `::`, which the phase prefix makes
/// ambiguous.
fn uniquify_dynamo_session_headers(
    headers: Option<Rc<BTreeMap<String, String>>>,
    trace_id: &str,
) -> Option<Rc<BTreeMap<String, String>>> {
    let headers = headers?;
    if !headers.contains_key("x-dynamo-session-id") {
        return Some(headers);
    }
    // The canonical parser owns the phase-qualified grammar; this function must
    // not split the id itself. It returns the **minting** phase, which is what
    // makes the suffix stable across a handoff.
    let Some(instance_nonce) =
        aiperf_core::model::graph::model::graph_trace_instance_session_suffix(trace_id)
    else {
        return Some(headers);
    };
    // No executing-phase variant: one would change the session id when a trace
    // minted in warm-up was resumed in profiling, so the engine would see a new
    // session and discard the prefix cache the handoff exists
    // for. The minting phase is already in `instance_nonce`, so the identity is
    // stable across the change by construction.
    let suffix = format!("::{instance_nonce}");
    let mut unique = headers.as_ref().clone();
    for name in ["x-dynamo-session-id", "x-dynamo-parent-session-id"] {
        if let Some(value) = unique.get_mut(name) {
            value.push_str(&suffix);
        }
    }
    Some(Rc::new(unique))
}

#[cfg(test)]
#[path = "execution/selected_outputs_tests.rs"]
mod selected_outputs_tests;

#[cfg(test)]
mod tests;

/// Frozen name-keyed selection over trace-program driver families.
///
/// Registration failures remain explicit even though stock names are compiled
/// into this binary. This keeps application construction on the same
/// transactional selection boundary used by injected distributions.
#[derive(Clone)]
pub struct RegisteredTraceProgramDrivers {
    factories: TransactionalRegistry<Arc<dyn TraceProgramDriverFactory>>,
    registration_error: Option<TraceDriverError>,
}

impl RegisteredTraceProgramDrivers {
    pub fn stock() -> Self {
        let mut factories = TransactionalRegistry::new();
        let registration_error = factories
            .commit(|staged| {
                staged.insert(
                    "static_graph",
                    Arc::new(StaticGraphTraceProgramDriverFactory)
                        as Arc<dyn TraceProgramDriverFactory>,
                )?;
                staged.insert(
                    "recorded_replay",
                    Arc::new(RecordedReplayTraceProgramDriverFactory::recorded_only())
                        as Arc<dyn TraceProgramDriverFactory>,
                )?;
                Ok::<(), aiperf_core::registry::registry_id::DuplicateName>(())
            })
            .err()
            .map(|error| TraceDriverError::new(error.to_string()));
        Self {
            factories,
            registration_error,
        }
    }

    pub fn insert(
        &mut self,
        name: &str,
        factory: Arc<dyn TraceProgramDriverFactory>,
    ) -> Result<(), TraceDriverError> {
        self.factories
            .insert(name, factory)
            .map_err(|error| TraceDriverError::new(error.to_string()))
    }

    fn resolve(
        &self,
        spec: &TraceDriverSpec,
    ) -> Result<&Arc<dyn TraceProgramDriverFactory>, TraceDriverError> {
        if let Some(error) = &self.registration_error {
            return Err(error.clone());
        }
        self.factories.get(&spec.kind).ok_or_else(|| {
            TraceDriverError::new(format!(
                "no linked trace program driver for {:?}",
                spec.kind
            ))
        })
    }
}

impl TraceProgramDriverFactory for RegisteredTraceProgramDrivers {
    fn capabilities(
        &self,
        spec: &TraceDriverSpec,
    ) -> Result<TraceDriverCapabilities, TraceDriverError> {
        self.resolve(spec)?.capabilities(spec)
    }

    fn create(
        &self,
        worker: WorkerIdentity,
        trace: &TraceIdentity,
        spec: &TraceDriverSpec,
    ) -> Result<Box<dyn TraceProgramDriver>, TraceDriverError> {
        self.resolve(spec)?.create(worker, trace, spec)
    }
}
