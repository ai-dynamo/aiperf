// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled-shard admission primitives and shard/pipeline execution.

#[cfg(feature = "distributed")]
use crate::capture::execute::capture::AdaptiveSamplerRecordProcessor;
#[cfg(feature = "distributed")]
use crate::phase::execute::dataset_build::build_controller_credit_phase_plan;
use anyhow::Context;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::distributed::WorkerGroupPartition;
use aiperf_core::rng::namespace;

use crate::capture::execute::capture_service::processors::ScheduledShardOutcome;
use crate::capture::execute::prefix_cache::PrefixCacheLookup;
use aiperf_core::model::metrics::MetricsConfig;
#[cfg(test)]
use aiperf_core::model::metrics::Phase as MetricsPhase;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::multiturn::RunScopedSampler;
use aiperf_workloads::scheduling::ancillary::RunUrlCursor;
use anyhow::{Result, ensure};
use {
    crate::capture::accuracy::AccuracyRecordProcessor,
    crate::capture::accuracy::ProblemAssociation,
    crate::capture::execute::capture::CapturePhaseProcessor,
    crate::capture::execute::capture_service::CaptureService,
    crate::capture::execute::capture_service::CaptureServiceRequest,
    crate::capture::execute::capture_service::PreparedCaptureService,
    crate::capture::execute::capture_service::RunCapturePolicy,
    crate::capture::execute::capture_service::cleanup_failed_capture_service,
    crate::capture::live_streaming::LiveResultsSink,
    crate::phase::execute::dataset_build::PreparedNativeConversationSourceFactory,
    crate::phase::execute::dataset_build::build_agent_phase_plan,
    crate::phase::execute::dataset_build::build_native_scheduled_phase_plan_with_source_factory,
    crate::phase::execute::dataset_build::user_centric_phase_scope,
    crate::phase::execute::plan::native_scheduled_resources,
    crate::phase::execute::plan::phase_scheduled_resources,
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::RequestExecutorFactory,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
    aiperf_workloads::adaptive::AdaptiveTerminalRecordSource,
    aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory,
    aiperf_workloads::scheduled_phase::policy::metrics_phase,
    aiperf_workloads::scheduled_phase::policy::phase_seamless_to_next,
};
use {
    crate::kernel::output_worker::RecordLanePaths, crate::kernel::shutdown::finish_with_shutdown,
    aiperf_workloads::scheduling::phase_identity::phase_identity_from_spec,
};
use {
    aiperf_core::clock::Clock, aiperf_core::clock::RealClock, aiperf_core::clock::RealClockAnchor,
};
use {aiperf_core::config::failure::OnFailure, aiperf_core::config::model::DispatchMode};
use {
    aiperf_core::model::exchange::TextTokenizer,
    aiperf_core::model::exchange::dispatch::TurnRecordProcessor,
};
use {
    aiperf_core::request_execution::dispatch::RequestExecutor,
    aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
};
use {aiperf_results::records::OutputsArtifact, aiperf_results::records::OutputsWallClock};
use {
    aiperf_workloads::timing::NoopPhaseObserver, aiperf_workloads::timing::PhaseKind,
    aiperf_workloads::timing::PhaseObserver,
};

#[cfg(not(feature = "distributed"))]
const CONTROLLER_CREDITS_REQUIRE_DISTRIBUTED: &str =
    "controller-issued scheduled credits require the distributed feature";

/// Split a wire cap fairly across trace partitions without reserving requests
/// on a shard whose conversations cannot supply them.
fn fixed_replay_request_budgets(capacities: &[u64], cap: u64) -> Vec<u64> {
    let cap = cap.min(capacities.iter().copied().sum());
    let mut low = 0;
    let mut high = capacities.iter().copied().max().unwrap_or(0);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        let used: u64 = capacities
            .iter()
            .map(|capacity| (*capacity).min(middle))
            .sum();
        if used <= cap {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let mut budgets: Vec<_> = capacities
        .iter()
        .map(|capacity| (*capacity).min(low))
        .collect();
    let mut remaining = cap - budgets.iter().sum::<u64>();
    for (budget, capacity) in budgets.iter_mut().zip(capacities) {
        if remaining > 0 && *budget < *capacity {
            *budget += 1;
            remaining -= 1;
        }
    }
    budgets
}

/// Fixed replay partitions conversations rather than turns. Their wire budgets
/// can therefore be unequal even when root counts match.
fn fixed_replay_phase_budgets(
    dataset: &aiperf_workloads::dataset::ResidentDatasetView,
    phase: &PhaseSpec,
    workers: u32,
) -> Result<Option<Vec<u64>>> {
    let PhaseSpec::FixedSchedule {
        common,
        start_offset,
        end_offset,
        ..
    } = phase
    else {
        return Ok(None);
    };
    let view = dataset.filter_first_turn_window(*start_offset, *end_offset)?;
    let mut capacities = vec![0; workers as usize];
    for (index, position) in view.sampleable_positions().enumerate() {
        if let Some(metadata) = view.metadata_at(position) {
            capacities[index % workers as usize] += metadata.turns.len() as u64;
        }
    }
    let cap = common.requests.unwrap_or_else(|| capacities.iter().sum());
    Ok(Some(fixed_replay_request_budgets(&capacities, cap)))
}

/// Skip exhausted shards in the usual round-robin ordinal order. A fixed
/// replay's uneven turn counts must not leave holes or overlap the next phase.
struct FixedReplayIssuance {
    fallback: Rc<dyn aiperf_core::model::distributed::IssuanceAuthority>,
    thread_id: usize,
    phases: Vec<Option<Vec<u64>>>,
}

impl FixedReplayIssuance {
    fn ordinal(&self, budgets: &[u64], within: usize) -> usize {
        budgets
            .iter()
            .enumerate()
            .map(|(index, budget)| {
                (*budget as usize).min(within)
                    + usize::from(index < self.thread_id && *budget as usize > within)
            })
            .sum()
    }
}

impl aiperf_core::model::distributed::IssuanceAuthority for FixedReplayIssuance {
    fn global_ordinal(
        &self,
        flat: usize,
        base: usize,
        within: usize,
        phase_index: Option<usize>,
    ) -> usize {
        phase_index
            .and_then(|index| self.phases.get(index))
            .and_then(Option::as_ref)
            .map_or_else(
                || {
                    self.fallback
                        .global_ordinal(flat, base, within, phase_index)
                },
                |budgets| base + self.ordinal(budgets, within),
            )
    }

    fn phase_local_ordinal(&self, phase_index: Option<usize>, within: usize) -> usize {
        phase_index
            .and_then(|index| self.phases.get(index))
            .and_then(Option::as_ref)
            .map_or_else(
                || self.fallback.phase_local_ordinal(phase_index, within),
                |budgets| self.ordinal(budgets, within),
            )
    }

    fn partition(&self) -> &dyn WorkerGroupPartition {
        self.fallback.partition()
    }
}

fn fixed_replay_issuance(
    shared: &ShardedShared,
    partition: aiperf_core::model::distributed::ModuloWorkerGroupPartition,
) -> Result<Rc<dyn aiperf_core::model::distributed::IssuanceAuthority>> {
    let fallback = crate::kernel::distributed_hooks::issuance_authority_for(partition);
    if shared.worker_groups != 1
        || shared.workers <= 1
        || shared.dispatch_mode != aiperf_core::config::model::DispatchMode::Independent
    {
        return Ok(fallback);
    }
    let phases = shared
        .phases
        .iter()
        .map(|phase| fixed_replay_phase_budgets(&shared.dataset, phase, shared.workers))
        .collect::<Result<Vec<_>>>()?;
    if phases.iter().all(Option::is_none) {
        return Ok(fallback);
    }
    Ok(Rc::new(FixedReplayIssuance {
        fallback,
        thread_id: partition.worker_group_id() as usize,
        phases,
    }))
}

/// The `Send + Sync` inputs one thread-per-core worker needs to build and run
/// its whole scheduled pipeline, shared read-only across the `W` worker threads
/// through an `Arc`.
///
/// Everything here is either owned+`Send` (config, dataset, phase specs, rng
/// roots), an `Arc` handle (the transport factory, the prepared-endpoint table
/// factory, the tokenizers), or `Copy` (the clock anchor). The `!Send` per-thread
/// stack — clock, transport sink, `RunCapture`, dispatcher, `SlotPool`s, plans —
/// is built *inside* each worker from these. Only the read-only dataset/registry
/// `Arc`s cross the spawn boundary, so no lock sits on the hot path.
pub struct ShardedShared {
    /// One notice latch for this native local run, shared by all workers and phases.
    pub connect_backoff_notice: Arc<std::sync::atomic::AtomicBool>,
    /// Run-scoped cancellation shared by every shard and centralized issuer.
    pub cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    pub diagnostics_tx: Option<
        tokio::sync::mpsc::UnboundedSender<
            aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent,
        >,
    >,
    /// One readiness epoch per phase-program index, including same-kind phases.
    /// The origin is shared even for independent dispatch.
    pub fixed_schedule_origins:
        HashMap<usize, Arc<aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin>>,
    pub marker_frontiers: Arc<aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers>,
    /// The injected transport factory (HTTP or gRPC). Each thread builds its own
    /// `workers == 1` sink from it, co-locating scheduler and transport.
    pub transport_factory: Arc<dyn RequestExecutorFactory>,
    /// Concrete prepared-endpoint table factory; each thread derives its own
    /// worker-local prepared table for transport and credit materialization.
    pub table_factory: Arc<NativePreparedEndpointTableFactory>,
    /// Exact coordinator endpoint table/default binding used to lower the
    /// resident dataset. Each source resolver wraps this shared immutable table
    /// in its thread-local `Rc` resolver.
    pub resident_endpoint_binding:
        Option<aiperf_workloads::input::dataset_input::ResidentDatasetEndpointBinding>,
    /// Cloned sampler registry (the source factory borrows it per thread).
    pub samplers: aiperf_workloads::dataset::SamplerRegistry,
    /// The resident dataset view every thread partitions.
    pub dataset: aiperf_workloads::dataset::ResidentDatasetView,
    /// AgentX marker/reset policy resolved by the owning dataset adapter.
    pub cache_bust_target: Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    /// Ordinary scheduled marker policy, separate from AgentX reset evidence.
    pub scheduled_cache_bust_target:
        Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    /// Suffix media UUIDs with the trajectory's RID digest on dispatch.
    pub cache_bust_media_uuids: bool,
    /// Side-channel subagent join-gate specs for the `agentic_replay` timing
    /// mode (empty for every non-agentic run). `Send + Sync` plain data, cloned
    /// per shard and threaded into the agentic phase plan.
    pub agentic_trees: std::sync::Arc<Vec<aiperf_workloads::scheduling::agentic_tree::TreeSpec>>,
    /// The same immutable member index shared by coordinator and worker pipelines.
    pub prefix_cache_lookup: Option<Arc<PrefixCacheLookup>>,
    /// Concurrency-lane plan for the `agentic_replay` timing mode (empty for
    /// every non-agentic run), threaded into the agentic phase plan.
    pub agentic_lanes: std::sync::Arc<aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan>,
    /// Type-erased cross-phase accelerated cache-warmup handoff carrier for the
    /// `agentic_replay` timing mode (empty for every non-accelerated run).
    /// `Send + Sync`; cloned per shard and threaded into both agentic phase plans.
    pub warmup_handoff: aiperf_workloads::scheduling::agentic_tree::WarmupHandoffCarrierAny,
    /// The run-level agent inputs of a `WorkloadKind::Agent` run; each shard
    /// builds its own worker services from them. `None` for every other run.
    pub agent: Option<crate::phase::agent::workload::AgentRunInputs>,
    /// Effective primary model.
    pub primary_model: String,
    /// Final native metrics policy.
    pub metrics_config: MetricsConfig,
    /// Lossless checkpoint context cloned into each worker-local capture.
    pub request_checkpoint: Option<crate::capture::execute::capture::RequestCheckpointCapture>,
    /// Resolved cadence for this run's cross-shard live snapshots.
    pub live_stats_interval: std::time::Duration,
    /// Shared response tokenizer.
    pub tokenizer: Arc<dyn TextTokenizer>,
    /// Shared post-response token accounting (visible output and sent-body ISL).
    pub token_accounting: RecordTokenAccounting,
    /// Ordered inference endpoint URLs.
    pub endpoint_urls: Vec<String>,
    /// Fully resolved transport policy.
    pub transport_config: crate::request::turn_execution::ExecutionTransportPolicy,
    /// Transport-selected lowering used by every per-thread conversation source.
    pub request_materializer: Arc<dyn aiperf_workloads::dataset::RequestMaterializer>,
    /// Dataset default output-token bound.
    pub default_output_tokens: usize,
    /// Dataset RNG root (seeded per phase inside the plan builder).
    pub dataset_rng_root: RngRoot,
    /// Run RNG root (arrival/cancellation/ramp derivations).
    pub rng_root: RngRoot,
    /// The authored phases (unsliced; each thread slices its own copy by `W`).
    pub phases: Vec<PhaseSpec>,
    /// Original authored position per phase, parallel to [`Self::phases`]
    /// (`None` for a lowering-synthesized phase). Thread slicing preserves
    /// phase order and count, so position `i` still aligns with `phases[i]`.
    pub authored_phase_indices: Vec<Option<usize>>,
    /// Stable benchmark id (adaptive artifact naming).
    pub benchmark_id: String,
    /// Run artifact directory (adaptive artifacts).
    pub artifact_dir: PathBuf,
    /// Whether raw HTTP exchanges are retained.
    pub raw_enabled: bool,
    /// Whether context-overflow records take the AGENTIC_REPLAY skip path.
    pub drops_agentic_overflow_records: bool,
    /// Final (relative) per-record artifact paths for the per-shard lanes.
    /// When this sharded run selected exact-fold AND any of these is requested, each
    /// worker opens its OWN [`RecordArtifactLane`] to a per-shard temp file derived
    /// from the artifact's file name (see
    /// [`crate::capture::shard_artifacts`]); the coordinator concatenates the
    /// per-shard files into the single final artifact at finalize. `None` on the
    /// retain path (the batch writers run over the merged retained records instead).
    pub records_path: Option<PathBuf>,
    pub raw_path: Option<PathBuf>,
    pub records_csv_path: Option<PathBuf>,
    pub records_parquet_path: Option<PathBuf>,
    /// `outputs.json` (relative path) with the run-origin wall-clock mapping
    /// shared by every local worker shard.
    pub outputs: Option<OutputsArtifact>,
    /// Rooted preparation only; each worker constructs its own local processor.
    pub selected_outputs: Option<crate::kernel::selected_outputs::SelectedOutputsWorkerInput>,
    /// One run-owned writer, shared by the admitted scheduled pipelines.
    pub output_worker: crate::kernel::output_worker::OutputWorkerHandle,
    /// Whether per-record artifacts include transport-timing trace columns.
    pub include_trace: bool,
    /// The run-origin wall-clock mapping for the records.jsonl rich
    /// `trace_data` projection, shared by every local worker shard's
    /// lane. Virtual when the run has no wall clock or the trace export is off.
    pub records_wall_clock: OutputsWallClock,
    /// The run's explicit profile artifact contract (native default), carried
    /// into each shard's record lane raw-row projection.
    pub profile_contract: aiperf_core::model::report::profile_contract::ProfileArtifactContract,
    /// Whether an adaptive phase needs each completed turn's terminal record.
    pub wants_adaptive_record: bool,
    /// The run's content-server origin, cloned into every shard's HTTP sink so
    /// published media URLs are tagged with their `(rid, mi, td)` correlation
    /// key at dispatch; `None` when no content server publishes files this run.
    pub content_server_base: Option<Arc<str>>,
    /// Native OTLP producers transferred once to their owning worker reactors.
    #[cfg(feature = "otel")]
    pub native_otel_workers:
        Option<Arc<crate::capture::execute::otel_stream::NativeOtelWorkerProducers>>,
    /// One local MLflow phase aggregator shared by every shard. It emits to
    /// the single run-owned MLflow service rather than creating worker runs.
    #[cfg(feature = "mlflow")]
    pub native_mlflow_phase_aggregator:
        Option<Arc<crate::capture::execute::mlflow_stream::NativeMlflowPhaseAggregator>>,
    /// Static-accuracy response associations, shared read-only across the shards.
    ///
    /// `Some` only for a static-accuracy run: each shard clones this `Send + Sync`
    /// handle, builds its own capture [`AccuracyRecordProcessor`] over the SAME
    /// associations, and registers it on the profiling phase. The disjoint per-shard
    /// captures concatenate at the coordinator, which grades them once on the main
    /// thread (the single `!Send` Python evaluator never crosses the spawn boundary).
    pub accuracy_associations: Option<Arc<[ProblemAssociation]>>,
    /// Whether this sharded run selected exact-fold: each worker capture
    /// folds every completed record into its own EXACT accumulator (stamped with a
    /// LOCAL-dense fold ordinal) and drops the heavy per-record data mid-run, so the
    /// coordinator merges bounded per-shard accumulators instead of retaining every
    /// record. `false` retains records for finalization.
    pub exact_fold: bool,
    /// Run-failure discipline.
    pub on_failure: OnFailure,
    /// The shared monotonic real-clock origin; each thread builds a reactor-local
    /// clock from it so all timestamps sit on one timeline.
    pub real_clock_anchor: RealClockAnchor,
    /// The run origin (`now_ns` captured once on the main thread).
    pub start_ns: i64,
    /// This process's worker group id (0 when not a controller child).
    pub worker_group_id: u32,
    /// This run's worker group count (1 when not a controller child).
    pub worker_groups: u32,
    /// This worker group's thread-per-core worker count.
    pub workers: u32,
    /// Each authored phase's global ordinal base (env for a controller child,
    /// computed for a lone process), keyed by authored phase name and injected
    /// identically into every thread's issuer.
    pub phase_ordinal_bases: HashMap<String, usize>,
    /// Each authored phase's global DRAW base for the sampler frontier: like
    /// `phase_ordinal_bases` but counting only sampler-consuming phases — an
    /// authored fixed schedule replays its trace and never advances the
    /// sampler, so its budget stays out of the draw base. A lone
    /// process computes that distinction; a controller child receives the
    /// controller's ordinal-base carrier verbatim, so its draw bases include
    /// fixed-schedule budgets. The base positions each phase's run-scoped
    /// cache-bust markers on the run-global frontier.
    pub phase_draw_bases: HashMap<String, usize>,
    /// Selected admission strategy for this worker group's worker threads.
    pub dispatch_mode: DispatchMode,
    /// Run-owned scheduled timing projection, shared by each shard source.
    pub ignore_trace_delays: bool,
    /// End a multi-turn conversation when one of its turns is truncated at the
    /// output-token cap, shared by each shard source.
    pub end_conversation_on_truncation: bool,
    /// Sender half of the coordinator's cross-shard live-metrics channel
    /// (`super::sharded_live`). `Some` when either a duplex publisher or a
    /// distributed worker-group live sink needs the coordinator's whole-shard
    /// merge. `None` leaves every shard without a `ShardLiveHandle`. Cloned
    /// once per shard thread; the coordinator keeps the paired receiver.
    pub live_heartbeat_tx: Option<
        tokio::sync::mpsc::UnboundedSender<crate::capture::execute::sharded_live::ShardLiveUpdate>,
    >,
    /// Whether a duplex presentation publisher consumes the shard updates, so
    /// each shard also ships its metrics delta and phase facts.
    pub has_live_presentation: bool,
    /// Runtime-owned whole-worker-group live observer. The `LiveFanout` on
    /// each shard uses its nonblocking reducer; the distributed adapter owns
    /// cadence and transport.
    pub worker_group_live:
        Option<Arc<crate::capture::execute::worker_group_live::WorkerGroupLiveObserver>>,
}

/// Build and run one worker thread's complete scheduled pipeline over its `1/W`
/// nested partition, returning its record shard.
///
/// Each thread is a self-contained worker with a fresh
/// reactor-local clock, a `workers == 1` co-located transport (no hop), an
/// injected two-level [`IssuanceAuthority`] + injected ordinal bases, its
/// per-thread worker group partition threaded into both the sampler and the issuer, and
/// phases sliced to this thread's `1/W` share. It runs [`run_scheduled_phases`]
/// and never touches a run-level sidecar (metrics, telemetry, profiler), the
/// live sink, the heartbeat lane, or an artifact — those stay
/// once-per-worker-group on the main thread. An agent phase carries its own
/// per-shard environment sidecar (`build_agent_phase_plan`).
///
/// Called on a worker OS thread inside that thread's own `current_thread` runtime
/// + `LocalSet`, so its entire `!Send` stack is thread-local.
pub(crate) async fn execute_scheduled_shard(
    shared: &ShardedShared,
    thread_id: usize,
    coordinator_sidecar_tx: Option<
        tokio::sync::mpsc::UnboundedSender<
            aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
        >,
    >,
    phase_sidecar_presence: &[bool],
) -> Result<ScheduledShardOutcome> {
    let mut guard =
        aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOriginAbortGuard::new(
            &shared.fixed_schedule_origins,
        );
    let mut marker_guard =
        aiperf_workloads::scheduling::marker_frontier::MarkerFrontierAbortGuard::new(
            &shared.marker_frontiers,
        );
    let result = execute_scheduled_shard_inner(
        shared,
        thread_id,
        coordinator_sidecar_tx,
        phase_sidecar_presence,
    )
    .await;
    if result.is_ok() {
        guard.complete();
        marker_guard.complete();
    }
    result
}

async fn execute_scheduled_shard_inner(
    shared: &ShardedShared,
    thread_id: usize,
    coordinator_sidecar_tx: Option<
        tokio::sync::mpsc::UnboundedSender<
            aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
        >,
    >,
    phase_sidecar_presence: &[bool],
) -> Result<ScheduledShardOutcome> {
    // A reactor-local clock on the shared real-clock timeline (the graph
    // thread-per-core model); never the coordinator's clock object.
    let clock: Rc<dyn Clock> = RealClock::from_anchor(shared.real_clock_anchor);
    // This thread's nested `(worker_group × thread)` partition — the same object feeds the
    // sampler (which instances it draws) and the issuer (which global ordinals it
    // stamps), so `within*(worker_groups*W) + index == instance` holds and the ordinals
    // tile 0..total.
    let partition = crate::kernel::worker_group_origin::two_level_partition(
        shared.worker_group_id,
        shared.worker_groups,
        thread_id,
        shared.workers,
    )?;

    let prepared_endpoints: Arc<dyn PreparedEndpointTableFactory> = shared.table_factory.clone();
    let credit_materializer = shared
        .transport_factory
        .requires_grpc_operation_materializer()
        .then(|| {
            crate::phase::centralized::native_credit_materializer_factory(
                shared.dataset.clone(),
                shared.primary_model.clone(),
                shared.request_materializer.clone(),
                shared.tokenizer.clone(),
                shared.default_output_tokens,
                shared.cache_bust_media_uuids,
                shared.resident_endpoint_binding.clone(),
                shared.table_factory.as_ref(),
            )
        })
        .transpose()?;
    let execution_backend = shared.transport_factory.build(ExecutionBackendConfig {
        // One worker keeps the sink and scheduler on this thread's reactor.
        workers: 1,
        coordinator_clock: clock.clone(),
        real_clock_anchor: shared.real_clock_anchor,
        base_urls: shared.endpoint_urls.clone(),
        model: shared.primary_model.clone(),
        transport: shared.transport_config.clone(),
        prepared_endpoints: Some(prepared_endpoints),
        credit_materializer,
        virtual_worker_width: None,
        // A `workers == 1` co-located sink runs on this shard's own thread; the
        // shard labels its records itself through the capture below.
        worker_labels: None,
        // `use_server_token_count` makes the client-tokenized counts dead
        // weight: `into_record` always prefers server usage over them in that
        // mode, so installing the accounting here would just spend a
        // tokenizer pass on every response for values no one reads.
        // Withholding it lets the sink's existing `Option` guard skip the work
        // outright.
        token_accounting: (!shared.metrics_config.use_server_token_count)
            .then(|| shared.token_accounting.clone()),
        content_server_base: shared.content_server_base.clone(),
    })?;
    // Each `Independent` worker thread slices the authored phases into its
    // own `1/W` share (see `slice_phase_for_thread`); the pipeline below is shared
    // with the `Centralized` coordinator, which passes the full un-thread-sliced
    // phases instead.
    let sliced_phases: Vec<PhaseSpec> = shared
        .phases
        .iter()
        .map(|phase| {
            let mut sliced = crate::phase::sharded_scheduled::slice_phase_for_thread(
                phase,
                thread_id,
                shared.workers,
                shared.dispatch_mode,
            );
            if shared.worker_groups == 1
                && let Some(budgets) =
                    fixed_replay_phase_budgets(&shared.dataset, phase, shared.workers)?
            {
                sliced.common_mut().requests = Some(budgets[thread_id]);
            }
            Ok(sliced)
        })
        .collect::<Result<_>>()?;
    // This thread IS the executing worker for every request it issues (the
    // `workers == 1` backend above is a co-located sink, so there is no hop that
    // could re-attribute them). Label its records with the two-level partition
    // index, which is unique across the whole `(worker_group × thread)` grid and is the
    // same residue class that decides which corpus positions this thread draws.
    let worker_label = aiperf_results::records::worker_label(partition);
    let phase_sidecars = coordinator_sidecar_tx.map(|sender| {
        aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(
            shared
                .phases
                .iter()
                .enumerate()
                .map(|(phase_index, phase)| {
                    if phase_sidecar_presence
                        .get(phase_index)
                        .copied()
                        .unwrap_or(false)
                    {
                        vec![std::rc::Rc::new(aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecar {
                            worker_id: thread_id,
                            phase_index,
                            wait_for_finish: phase.common().is_warmup(),
                            clock: clock.clone(),
                            sender: sender.clone(),
                            phase_end_ns: std::cell::Cell::new(None),
                        })
                            as std::rc::Rc<
                                dyn aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar,
                            >]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
        )
    });
    execute_scheduled_pipeline(
        shared,
        thread_id,
        partition,
        sliced_phases,
        clock,
        execution_backend,
        Some(worker_label),
        &crate::phase::centralized::ShardDispatch::Awaited,
        // Controller-owned routing runs one pipeline per worker-group process,
        // never one per thread: a per-thread credit lane would register W
        // router workers for one process and place against a topology that does
        // not exist. `Independent` shards are never credit-driven.
        None,
        // Worker-local proxies rendezvous with the coordinator's real phase sidecars.
        phase_sidecars.unwrap_or_default(),
    )
    .await
}

/// Which root a scheduled pipeline draws its request-cancellation stream from.
///
/// Arrival intervals and ramps always derive from the run root itself
/// (byte-identically to the distributed controller's single issuer). Only the
/// cancellation stream's scope depends on the issuance topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CancellationRngScope {
    /// One issuer owns every credit: the oracle's own
    /// `timing.request.cancellation` stream off the run root.
    RunRoot,
    /// Thread-per-core shards each issue their own credits: split per shard
    /// under [`namespace::TIMING_REQUEST_CANCELLATION_WORKER`], so short
    /// per-shard streams cannot repeat the same first non-cancelling draws.
    PerShard(usize),
}

impl CancellationRngScope {
    fn for_pipeline(dispatch_mode: DispatchMode, shard_id: usize) -> Self {
        if dispatch_mode.has_single_issuer() {
            Self::RunRoot
        } else {
            Self::PerShard(shard_id)
        }
    }

    /// The cancellation root under this scope. A seedless run root yields a
    /// seedless root, preserving the ordinary entropy semantics.
    fn root(self, run_root: RngRoot) -> RngRoot {
        match self {
            Self::RunRoot => run_root,
            Self::PerShard(shard_id) => run_root.derive_indexed_root(
                namespace::TIMING_REQUEST_CANCELLATION_WORKER,
                // usize is at most 64 bits on every supported target.
                shard_id as u64,
            ),
        }
    }
}

/// Build and run one complete scheduled pipeline over `partition` with
/// `sliced_phases`, dispatching every issued turn through `execution_backend`.
///
/// Shared by two callers:
/// - [`execute_scheduled_shard`] runs one pipeline per `Independent` worker
///   thread, over that thread's `1/W` nested partition and thread-sliced phases,
///   dispatching to a co-located (`workers == 1`) transport sink.
/// - [`crate::phase::centralized::run_centralized`] runs ONE coordinator-owned
///   pipeline over the full worker group partition and un-thread-sliced phases,
///   dispatching each turn through the cross-thread thread-per-core hop executor.
///
/// `shard_id` names this pipeline's per-shard artifact temp directory (`0` for
/// the single-coordinator `Centralized` pipeline).
///
/// `worker_label` is this pipeline's executing-worker identity for the per-record
/// `worker_id`, and is `Some` exactly when the pipeline runs its own requests: a
/// per-thread shard labels its own records, while the single-coordinator pipeline
/// passes `None` because the hop worker loop knows which thread actually ran each
/// request.
///
/// `credit_source` is `Some` only for a distributed `Centralized` worker group
/// under **controller-owned** routing. It replaces exactly two things and
/// nothing else: every phase's workload (a
/// `ControllerCreditWorkload`
/// over the shared lane instead of a `PhaseSpec`-derived schedule), and the
/// capture's issuance authority (the controller's stamped ordinal instead of
/// this group's residue formula). Capture, record processors, accuracy capture,
/// the live fan-out, per-shard artifact lanes, and the cross-thread
/// `CentralizedRouterAdapter` credit-dispatch path are all reached from below
/// the workload seam and are unchanged.
#[allow(clippy::too_many_arguments)]
pub async fn execute_scheduled_pipeline(
    shared: &ShardedShared,
    shard_id: usize,
    partition: aiperf_core::model::distributed::ModuloWorkerGroupPartition,
    sliced_phases: Vec<PhaseSpec>,
    clock: Rc<dyn Clock>,
    execution_backend: Rc<dyn RequestExecutor>,
    worker_label: Option<Arc<str>>,
    dispatch: &crate::phase::centralized::ShardDispatch,
    credit_source: Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>,
    mut phase_sidecars: aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets,
) -> Result<ScheduledShardOutcome> {
    #[cfg(not(feature = "distributed"))]
    ensure!(
        credit_source.is_none(),
        CONTROLLER_CREDITS_REQUIRE_DISTRIBUTED
    );
    let start_ns = shared.start_ns;
    let processor_width = if matches!(shared.dispatch_mode, DispatchMode::Centralized)
        && !clock.is_virtual()
        && execution_backend.execution_workers().len() > 1
    {
        execution_backend.execution_workers().len()
    } else {
        0
    };
    let selected_outputs = if processor_width == 0 {
        shared
            .selected_outputs
            .as_ref()
            .map(|input| input.prepare_processor())
            .transpose()?
    } else {
        None
    };
    // when this sharded run selected exact-fold AND a per-record artifact is
    // requested, this shard streams each completed record's rows into its OWN lane
    // writing to a per-shard temp file (`<artifact_dir>/.shard-<id>/<name>`), dropping
    // the record immediately after — exactly like the single-thread lane. The
    // coordinator concatenates the per-shard files into the single final artifact at
    // finalize (`shard_artifacts::concatenate_shard_artifacts`). `None` on the retain
    // path or when no lane artifact is requested.
    let per_shard = |relative: &Option<PathBuf>| -> Option<PathBuf> {
        relative.as_ref().map(|path| {
            crate::capture::shard_artifacts::shard_artifact_path(
                &shared.artifact_dir,
                shard_id,
                path,
            )
        })
    };
    let mut live_sinks: Vec<Rc<dyn LiveResultsSink>> = Vec::new();
    #[cfg(feature = "otel")]
    if let Some(native_otel_sink) = shared
        .native_otel_workers
        .as_ref()
        .and_then(|workers| workers.take_sink(shard_id))
    {
        live_sinks.push(native_otel_sink);
    }
    #[cfg(feature = "mlflow")]
    if let Some(phase_aggregator) = shared.native_mlflow_phase_aggregator.as_ref() {
        live_sinks.push(Rc::new(
            crate::capture::execute::mlflow_stream::NativeMlflowResultsSink::new(
                phase_aggregator.clone(),
                shard_id,
            ),
        ) as Rc<dyn LiveResultsSink>);
    }
    #[cfg(feature = "mlflow")]
    let live_sink = match live_sinks.len() {
        0 => None,
        1 => live_sinks.pop(),
        _ => Some(Rc::new(
            crate::capture::execute::mlflow_stream::FanoutLiveResultsSink::new(live_sinks),
        ) as Rc<dyn LiveResultsSink>),
    };
    #[cfg(not(feature = "mlflow"))]
    let live_sink = live_sinks.pop();
    let lane_paths = RecordLanePaths {
        records: per_shard(&shared.records_path).map(|path| {
            aiperf_results::records::RecordArtifact {
                path,
                wall_clock: shared.records_wall_clock,
            }
        }),
        raw: per_shard(&shared.raw_path).map(|path| aiperf_results::records::RecordArtifact {
            path,
            wall_clock: shared.records_wall_clock,
        }),
        records_csv: per_shard(&shared.records_csv_path),
        records_parquet: per_shard(&shared.records_parquet_path).map(|path| {
            aiperf_results::records::RecordArtifact {
                path,
                wall_clock: shared.records_wall_clock,
            }
        }),
        outputs: shared.outputs.as_ref().map(|outputs| OutputsArtifact {
            path: crate::capture::shard_artifacts::shard_artifact_path(
                &shared.artifact_dir,
                shard_id,
                &outputs.path,
            ),
            wall_clock: outputs.wall_clock,
        }),
        include_trace: shared.include_trace,
    };
    // One ledger for the whole pipeline, shared by every phase's workload:
    // `flat_local` is the capture's `begin` order across the entire pipeline,
    // not a per-phase counter, so a per-phase ledger would restart at zero and
    // mis-stamp every phase after the first.
    // Agent credits name whole sessions; their dynamic model calls are folded
    // with worker-local dense ordinals, not stamped with a session ordinal.
    let controller_ordinals = (credit_source.is_some() && shared.agent.is_none()).then(|| {
        Rc::new(aiperf_workloads::scheduling::credit_work::ControllerOrdinalLedger::new())
    });
    let PreparedCaptureService {
        capture,
        dispatcher,
        reports,
    } = match CaptureService::prepare(CaptureServiceRequest {
        request_checkpoint: shared.request_checkpoint.clone(),
        output_worker: Some(shared.output_worker.clone()),
        selected_outputs: selected_outputs.clone(),
        profile_contract: shared.profile_contract,
        clock: clock.clone(),
        origin_ns: start_ns,
        metrics_config: shared.metrics_config.clone(),
        policy: RunCapturePolicy {
            is_raw_enabled: shared.raw_enabled,
            // Every consumer of this shard's live fan-out (built below) reads
            // the retained path's live copy: the realtime sink, the
            // shard-to-coordinator heartbeat, and a centralized worker group's
            // direct observer. Missing one starves it whenever the shard is not
            // on the exact-fold path (adaptive phases, distributed runs).
            needs_live_record: live_sink.is_some()
                || shared.live_heartbeat_tx.is_some()
                || (matches!(shared.dispatch_mode, DispatchMode::Centralized)
                    && shared.worker_group_live.is_some()),
            needs_adaptive_record: shared.wants_adaptive_record,
            // when the run selected exact-fold, each worker capture folds every
            // completed record into its OWN exact accumulator and drops the heavy
            // per-record data mid-run. The fold ordinal comes from this capture's private
            // `fold_dispatch_next` counter (`assign_fold_ordinal` at `begin`), which is
            // LOCAL-dense `0..N_shard` — NOT the STRIDED global ordinal the
            // issuance authority stamps through `global_ordinal` on both retained
            // joins and fold settlement. That global key orders terminal errors; each
            // shard's metric store still uses local dense rows and the shards
            // concatenate through `append_store` at merge, yielding a summary within
            // numerical tolerance of the retain path (counts/percentiles exact,
            // sums/means a few ULPs).
            is_exact_fold: shared.exact_fold,
            drops_agentic_overflow_records: shared.drops_agentic_overflow_records,
        },
        // Under controller-owned routing the run-global ordinal is the
        // controller's, stamped on the credit; a residue formula of this
        // group's own would collide and break the merge's tiling precondition,
        // because which group runs a given conversation is decided dynamically.
        issuance: match &controller_ordinals {
            Some(ledger) => Rc::new(
                aiperf_workloads::scheduling::credit_work::ControllerIssuedOrdinals::new(
                    ledger.clone(),
                ),
            )
                as Rc<dyn aiperf_core::model::distributed::issuance::IssuanceAuthority>,
            None => fixed_replay_issuance(shared, partition)?,
        },
        phase_ordinal_bases: shared.phase_ordinal_bases.clone(),
        lane_paths: if processor_width > 0 {
            crate::kernel::output_worker::RecordLanePaths::default()
        } else {
            lane_paths.clone()
        },
        execution_backend: execution_backend.clone(),
        model: shared.primary_model.clone(),
        worker_label,
        prefix_cache_lookup: shared.prefix_cache_lookup.clone(),
    }) {
        Ok(prepared) => prepared,
        Err(error) => {
            return cleanup_failed_capture_service(
                &execution_backend,
                selected_outputs.as_ref(),
                error,
            )
            .await;
        }
    };
    let shard_accuracy_processor: Option<Rc<AccuracyRecordProcessor>> = shared
        .accuracy_associations
        .as_ref()
        .map(|associations| Rc::new(AccuracyRecordProcessor::new(associations.clone())));
    if let Some(processor) = &shard_accuracy_processor {
        capture.attach_accuracy_processor(processor.clone());
    }
    if processor_width > 0 {
        if let Some(selected) = &shared.selected_outputs {
            capture.authorize_selected_output_issues(selected);
        } else if lane_paths.outputs.is_some() {
            capture.authorize_native_output_issues();
        }
        capture.stage_residual_outputs();
    }
    let mut forwarded_task = None;
    let execution_result = async {
        execution_backend.set_run_origin(start_ns)?;
        let resolver = crate::phase::execute::plan::resident_dataset_source_resolver(
            shared.resident_endpoint_binding.as_ref(),
            shared.table_factory.as_ref(),
        )?;
        let source_factory = PreparedNativeConversationSourceFactory {
            endpoint_resolver: resolver,
            samplers: &shared.samplers,
            materializer: shared.request_materializer.clone(),
            defer_grpc_operations: shared
                .transport_factory
                .requires_grpc_operation_materializer(),
            ignore_trace_delays: shared.ignore_trace_delays,
            end_conversation_on_truncation: shared.end_conversation_on_truncation,
            cache_bust_media_uuids: shared.cache_bust_media_uuids,
            // Inject this thread's partition so its sampler draws only its nested
            // subset of the worker group's instances.
            worker_group_partition: Some(partition),
            // The controller names absolute conversation indices; a residue filter
            // here (including the one this process would inherit from
            // `AIPERF_WORKER_GROUP_*`) would hide positions it can legitimately
            // name. Off for every autonomous path, so nothing else changes.
            whole_corpus_positions: credit_source.is_some(),
            // One sampler per worker thread for the whole run: this factory outlives
            // the phase loop below, so every phase draws from the cursor the
            // previous phase left behind instead of rebuilding it.
            run_sampler: RunScopedSampler::new(),
        };

        let shared_resources = native_scheduled_resources(&sliced_phases);

        // The pipeline's owner chose the placement: the centralized issuer
        // routes every turn as a credit at any width (a co-located sink's
        // credits are hosted on this reactor); `independent` shards await one
        // dispatch future per request.
        let credit_dispatch = dispatch.routes_credits();
        // Build the live fan-out for this shard: the adaptive sampler is fed
        // through AdaptiveSamplerRecordProcessor, not this fan-out (heartbeat
        // accumulation belongs to the one shared worker-group observer, which this
        // fan-out only forwards records into).
        //
        // `live_publisher` (the single-thread `LivePublisherHandle`) is never built
        // here: it owns a private, worker-local `MetricsAccumulator`, and if each of
        // this run's shard threads built its own instance, each would publish
        // `metrics_snapshot` events reflecting only that one shard's fraction of
        // traffic -- an actively wrong live view, not merely a missing one. Instead,
        // this shard gets a `ShardLiveHandle` (`super::sharded_live`): a cheap,
        // fixed-order t-digest accumulator that reports to the coordinator thread,
        // which is the only thing that ever merges and publishes. See
        // `sharded_live`'s module docs for the full design and its documented
        // approximations.
        //
        // Gated on `live_sink.is_some() || shared.live_heartbeat_tx.is_some()`,
        // mirroring `compose_sidecars.rs`'s `live_sink.is_some() ||
        // live_publisher_handle.is_some()`: a run that requests only duplex
        // live metrics (no OTLP live streaming) must still construct this
        // fan-out, or `on_record` never fires and the coordinator never
        // receives a heartbeat.
        let shard_live = shared.live_heartbeat_tx.as_ref().map(|tx| {
            let handle = crate::capture::execute::sharded_live::ShardLiveHandle::new(
                if processor_width > 0 {
                    processor_width + 1
                } else {
                    shard_id
                },
                clock.clone(),
                shared.live_stats_interval,
                start_ns,
                tx.clone(),
                shared.metrics_config.run_capabilities,
                shared
                    .has_live_presentation
                    .then(|| shared.metrics_config.clone()),
            );
            if processor_width > 0 {
                handle.with_absolute_ordinals()
            } else {
                handle
            }
        });
        let worker_group_live = matches!(shared.dispatch_mode, DispatchMode::Centralized)
            .then(|| shared.worker_group_live.clone())
            .flatten();
        let fanout: Option<Rc<crate::capture::execute::live_fanout::LiveFanout>> =
            if live_sink.is_some() || shard_live.is_some() || worker_group_live.is_some() {
                let fanout = crate::capture::execute::live_fanout::LiveFanout::new(
                    live_sink.clone(),
                    None, // record_lane — already wired through RunCapture
                    None, // adaptive — fed through AdaptiveSamplerRecordProcessor
                    None, // live_publisher — single-thread path only, see above
                    shard_live,
                    worker_group_live,
                    clock.clone(),
                    start_ns,
                );
                let fanout = if processor_width > 0 {
                    if let Some(tx) = &shared.live_heartbeat_tx {
                        fanout.with_centralized_phase(
                            crate::capture::execute::sharded_live::ShardLiveHandle::new(
                                processor_width,
                                clock.clone(),
                                shared.live_stats_interval,
                                start_ns,
                                tx.clone(),
                                shared.metrics_config.run_capabilities,
                                None,
                            ),
                        )
                    } else {
                        fanout
                    }
                } else {
                    fanout
                };
                Some(Rc::new(fanout))
            } else {
                None
            };
        if processor_width > 0 {
            use {
                crate::capture::execute::capture_service::processors::ProcessorLiveRecipe,
                crate::capture::execute::capture_service::processors::WorkerCaptureRecipe,
            };
            let forwarded = fanout.as_ref().and_then(|fanout| {
                let demand = fanout.forwarding_demand();
                if demand == crate::capture::execute::live_fanout::Demand::NONE {
                    return None;
                }
                let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
                let fanout = fanout.clone();
                forwarded_task = Some(tokio::task::spawn_local(async move {
                    while let Some(record) = receiver.recv().await {
                        fanout.on_forwarded(&record);
                    }
                }));
                Some((sender, demand))
            });
            let recipes = execution_backend
                .execution_workers()
                .iter()
                .enumerate()
                .map(|(index, worker)| {
                    let per_worker = |relative: &Option<PathBuf>| {
                        relative.as_ref().map(|path| {
                            crate::capture::shard_artifacts::shard_artifact_path(
                                &shared.artifact_dir,
                                index,
                                path,
                            )
                        })
                    };
                    Ok((
                        format!("{}-records", worker.thread_name),
                        WorkerCaptureRecipe {
                            anchor: shared.real_clock_anchor,
                            origin_ns: start_ns,
                            metrics_config: shared.metrics_config.clone(),
                            policy: RunCapturePolicy {
                                is_raw_enabled: shared.raw_enabled,
                                needs_live_record: fanout.is_some(),
                                needs_adaptive_record: shared.wants_adaptive_record,
                                is_exact_fold: shared.exact_fold,
                                drops_agentic_overflow_records: shared
                                    .drops_agentic_overflow_records,
                            },
                            lane_paths: RecordLanePaths {
                                records: per_worker(&shared.records_path).map(|path| {
                                    aiperf_results::records::RecordArtifact {
                                        path,
                                        wall_clock: shared.records_wall_clock,
                                    }
                                }),
                                raw: per_worker(&shared.raw_path).map(|path| {
                                    aiperf_results::records::RecordArtifact {
                                        path,
                                        wall_clock: shared.records_wall_clock,
                                    }
                                }),
                                records_csv: per_worker(&shared.records_csv_path),
                                records_parquet: per_worker(&shared.records_parquet_path).map(
                                    |path| aiperf_results::records::RecordArtifact {
                                        path,
                                        wall_clock: shared.records_wall_clock,
                                    },
                                ),
                                outputs: shared.outputs.as_ref().map(|outputs| OutputsArtifact {
                                    path: crate::capture::shard_artifacts::shard_artifact_path(
                                        &shared.artifact_dir,
                                        index,
                                        &outputs.path,
                                    ),
                                    wall_clock: outputs.wall_clock,
                                }),
                                include_trace: shared.include_trace,
                            },
                            output: shared.output_worker.clone(),
                            selected: shared.selected_outputs.clone(),
                            profile_contract: shared.profile_contract,
                            worker_label: worker
                                .record_label
                                .clone()
                                .context("execution worker lacks record identity")?,
                            prefix_cache_lookup: shared.prefix_cache_lookup.clone(),
                            accuracy_associations: shared.accuracy_associations.clone(),
                            forwarded: forwarded.clone(),
                            live: shared.live_heartbeat_tx.as_ref().map(|sender| {
                                ProcessorLiveRecipe {
                                    worker: index,
                                    interval: shared.live_stats_interval,
                                    sender: sender.clone(),
                                    capabilities: shared.metrics_config.run_capabilities,
                                    presentation_metrics: shared
                                        .has_live_presentation
                                        .then(|| shared.metrics_config.clone()),
                                }
                            }),
                        },
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            reports.configure_processors(recipes)?;
        } else {
            reports.configure()?;
        }
        reports.start()?;
        let mut plans = Vec::with_capacity(sliced_phases.len());
        let url_cursor = RunUrlCursor::new(
            shared.endpoint_urls.len(),
            partition.worker_group_id() as usize,
        );
        let mut profiling_index = 0usize;
        // Arrival/ramp lineage stays on the run root (one shared per-phase
        // sequence on every shard, matching the oracle and the distributed
        // controller's issuer); only thread shards split cancellation.
        let run_rng_root = shared.rng_root;
        let cancellation_rng_root =
            CancellationRngScope::for_pipeline(shared.dispatch_mode, shard_id).root(run_rng_root);
        let agent_services = shared
            .agent
            .as_ref()
            .map(|inputs| {
                // The task grid is this pipeline's own partition: one thread's
                // residue of the `(worker_group × thread)` grid for a shard, the
                // whole worker group for the centralized single issuer.
                crate::phase::agent::workload::AgentWorkerServices::build(
                    inputs,
                    partition.worker_group_id() as usize,
                    partition.worker_group_count() as usize,
                    &clock,
                )
            })
            .transpose()?;
        for (phase_index, phase) in sliced_phases.iter().enumerate() {
            let phase_resources =
                phase_scheduled_resources(phase_index, phase, shard_id, shared, &shared_resources);
            #[cfg(feature = "distributed")]
            let mut adaptive_sampler = None;
            let mut plan = if let Some(services) = agent_services.as_ref() {
                build_agent_phase_plan(
                    phase_index,
                    shared.authored_phase_indices[phase_index],
                    phase,
                    phase_seamless_to_next(&sliced_phases, phase_index),
                    run_rng_root,
                    cancellation_rng_root,
                    clock.clone(),
                    start_ns,
                    &shared.endpoint_urls,
                    &phase_resources,
                    services,
                    credit_source.clone(),
                )?
            } else if let (Some(source), Some(ordinals)) =
                (credit_source.as_ref(), controller_ordinals.as_ref())
            {
                #[cfg(feature = "distributed")]
                {
                    let (plan, sampler) = build_controller_credit_phase_plan(
                        phase_index,
                        shared.authored_phase_indices[phase_index],
                        phase,
                        phase_seamless_to_next(&sliced_phases, phase_index),
                        &shared.dataset,
                        &shared.primary_model,
                        shared.default_output_tokens,
                        shared.dataset_rng_root,
                        run_rng_root,
                        cancellation_rng_root,
                        &source_factory,
                        shared.tokenizer.clone(),
                        clock.clone(),
                        start_ns,
                        &shared.endpoint_urls,
                        source.clone(),
                        ordinals.clone(),
                    )?;
                    adaptive_sampler = sampler;
                    plan
                }
                #[cfg(not(feature = "distributed"))]
                {
                    let _ = (source, ordinals);
                    anyhow::bail!(CONTROLLER_CREDITS_REQUIRE_DISTRIBUTED);
                }
            } else {
                // A thread-sliced `user_centric` phase reproduces the AUTHORED
                // cohort's virtual-history seeding instead of re-deriving it from
                // its own sliced `users`. The seeding's per-user turn caps are a
                // function of the cohort size (`session_age = virtual_age /
                // num_users`), so a shard-local plan at `workers == users` seeds
                // nothing but a fresh user and no shard starts in steady state —
                // silently changing the planned turn mix, and under a `sessions`
                // bound the planned volume, with `--workers`.
                //
                // The cohort is bound only when this phase really IS this shard's
                // residue class of the authored `users`, and only when the phase's
                // initial population is the authored `users` at all.
                //
                // `shared.workers` is the TRANSPORT width, not the slicing width:
                // `run_centralized` — the DEFAULT dispatch mode — slices every
                // phase with width 1 and passes `shard_id = 0` while
                // `shared.workers` stays the transport width, so a guard keyed on
                // it alone binds only `{index % workers == 0}` there — a fraction
                // of the cohort the single issuer must seed whole. Comparing the
                // sliced `users` against `owned_positions(authored_users, shard_id,
                // shared.workers)`, the slicer's own share, engages exactly on the
                // thread-per-core path and declines under any other slicing.
                //
                // An authored adaptive `users` control is declined too: it replaces
                // the phase's initial population with the unsliced adaptive
                // `minimum` (`execute::dataset_build`), so the authored cohort is
                // not the population being seeded, and the intended adaptive
                // seeding cohort is a separate, still-open question.
                let authored_user_centric = authored_user_centric_cohort(
                    &sliced_phases[phase_index],
                    shared.phases.get(phase_index),
                    shard_id,
                    shared.workers,
                );
                build_native_scheduled_phase_plan_with_source_factory(
                    phase_index,
                    None,
                    shared.authored_phase_indices[phase_index],
                    phase,
                    phase_seamless_to_next(&sliced_phases, phase_index),
                    &shared.dataset,
                    &shared.primary_model,
                    shared.default_output_tokens,
                    shared.dataset_rng_root,
                    run_rng_root,
                    cancellation_rng_root,
                    &source_factory,
                    shared.tokenizer.clone(),
                    clock.clone(),
                    start_ns,
                    &shared.benchmark_id,
                    &shared.artifact_dir,
                    &shared.endpoint_urls,
                    &phase_resources,
                    shared
                        .wants_adaptive_record
                        .then(|| capture.clone() as Rc<dyn AdaptiveTerminalRecordSource>),
                    shared.on_failure,
                    shared.cache_bust_target,
                    shared.scheduled_cache_bust_target,
                    shared.agentic_trees.clone(),
                    shared.agentic_lanes.clone(),
                    shared.warmup_handoff.clone(),
                    dispatch.defers_single_turn(),
                    // The run-global DRAW base of this phase (cumulative prior
                    // sampler draws — fixed-schedule budgets excluded): the
                    // position-addressed shard enters at `base + shard_id`,
                    // continuing the single issuer's cursor across the boundary
                    shared
                        .phase_draw_bases
                        .get(phase.common().name.as_str())
                        .copied()
                        .unwrap_or(0) as u64,
                    authored_user_centric.as_ref(),
                    // User-centric session ids stride this pipeline's residue
                    // of the `(worker_group × thread)` grid, keeping the
                    // exported correlation id unique across shards.
                    partition,
                    // ... and this phase's residue of the run's user-centric
                    // phase axis, keeping it unique across phases. Slicing
                    // never changes the variant sequence, so `sliced_phases`
                    // gives every shard the same scope.
                    user_centric_phase_scope(&sliced_phases, phase_index),
                )?
            };
            // Controller credits name corpus positions and ordinals, but not URLs.
            // Both autonomous and controller-owned phases use this group's
            // worker-local cursor; clones keep it advancing across phases.
            plan.ancillary.url_selector = url_cursor.as_ref().map(|cursor| {
                Box::new(cursor.clone()) as Box<dyn aiperf_workloads::timing::UrlSelector>
            });
            let profiling_idx = if phase.common().exclude_from_results {
                None
            } else {
                let idx = profiling_index;
                profiling_index += 1;
                Some(idx)
            };
            let identity = phase_identity_from_spec(
                phase,
                phase_index,
                shared.authored_phase_indices[phase_index],
                profiling_idx,
            );
            let record_processor: Rc<dyn TurnRecordProcessor> = Rc::new(CapturePhaseProcessor {
                capture: capture.clone(),
                phase: metrics_phase(phase)?,
                identity,
                has_credit_timestamp: plan.workload.has_credit_timestamps(),
                fanout: fanout.clone(),
            });
            let mut record_processors = vec![record_processor];
            // Static-accuracy captures its terminal responses on the profiling phase
            // only; each shard feeds its own
            // processor, drained into the outcome after the run.
            if !phase.common().exclude_from_results
                && let Some(accuracy_processor) = &shard_accuracy_processor
            {
                record_processors.push(accuracy_processor.clone() as Rc<dyn TurnRecordProcessor>);
            }
            // A controller-owned adaptive phase measures locally and decides
            // remotely, so this shard feeds the same `AdaptiveSamplerRecordProcessor`
            // the local adaptive path uses, over the same finished worker
            // records. The credit driver ships what it accumulates.
            #[cfg(feature = "distributed")]
            if let Some(sampler) = adaptive_sampler {
                record_processors.push(Rc::new(AdaptiveSamplerRecordProcessor {
                    source: capture.clone() as Rc<dyn AdaptiveTerminalRecordSource>,
                    sampler,
                }) as Rc<dyn TurnRecordProcessor>);
            }
            plan = plan
                .with_record_processors(record_processors)
                .with_performance_record_capture(false)
                .with_native_metric_record_dimensions(false)
                // This pipeline reads only `(uuid, issued_offset_ns)` off the
                // phase's per-turn timing rows, so the conversation and session
                // identities those rows would otherwise copy per request are
                // never read.
                .with_timing_record_identities(false)
                // `Centralized` routes every turn as a credit the worker returns
                // out of band; every other mode awaits one dispatch future per
                // request. Selected per phase because the phase runtime owns the
                // credit-return loop's lifetime.
                .with_credit_dispatch(credit_dispatch)
                // This pipeline builds its report from the DRAINED WORKER records
                // and reads only the timing recorder off the phase report
                // (`issued_times` below), so the phase's own compatibility and
                // native-metric planes are computed per request and thrown away.
                // True for every dispatch mode here, not just credit dispatch.
                .with_discarded_local_measurement(true);
            // Extend, never replace: an agent phase already carries its
            // environment sidecar.
            plan.sidecars.extend(phase_sidecars.take(phase_index));
            plans.push(plan);
        }

        let observer: Rc<dyn PhaseObserver> = match &fanout {
            Some(fanout) => fanout.clone(),
            None => Rc::new(NoopPhaseObserver) as Rc<dyn PhaseObserver>,
        };
        let diagnostics = if let Some(tx) = &shared.diagnostics_tx {
            let observer = Rc::new(
                aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsObserver::new(
                    shard_id,
                    tx.clone(),
                    observer,
                ),
            ) as Rc<dyn PhaseObserver>;
            (
                observer,
                aiperf_workloads::scheduled_phase::runtime::PhaseDiagnostics::Shard,
            )
        } else {
            (
                observer,
                aiperf_workloads::scheduled_phase::runtime::PhaseDiagnostics::Aggregate,
            )
        };
        let phased =
            aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_cancellation_and_diagnostics(
                plans,
                clock.clone(),
                dispatcher,
                diagnostics.0,
                aiperf_results::metrics::native_report_observer_factory(),
                shared.cancellation.clone(),
                diagnostics.1,
            )
            .await?;
        // Warmup cancellation intentionally prevents profiling from starting.
        // Retain its records and complete the normal shard aggregation/cleanup.
        ensure!(
            phased
                .reports
                .iter()
                .any(|report| report.kind == PhaseKind::Profiling)
                || phased.phases.iter().any(|phase| phase.was_cancelled),
            "sharded scheduled worker completed without a profiling report"
        );
        Ok(phased)
    }
    .await;

    // Fold-and-drop modes (sketch or exact-fold) already folded every completed
    // record on the fly (the worker moved each out of its observer as it streamed), so
    // there is nothing left to drain and materializing that Vec would reintroduce the
    // O(records) peak. Only the retain path drains.
    let sealed = reports.seal_reports().await;
    let execution_result = finish_with_shutdown(execution_result, sealed, "sharded report seal");
    let drained = if execution_result.is_ok() && !capture.folds_records() {
        if processor_width > 0 {
            execution_backend
                .transfer_records(clock.now_ns())
                .map(|()| Vec::new())
        } else {
            execution_backend.drain_records(clock.now_ns())
        }
    } else {
        Ok(Vec::new())
    };
    let mut processor_outcomes = Vec::new();
    let mut residual_retained = None;
    let processor_result = if processor_width > 0 {
        async {
            if !capture.folds_records() {
                let issued_times = execution_result
                    .as_ref()
                    .map(|phased| {
                        phased
                            .reports
                            .iter()
                            .flat_map(|report| report.report.turns.iter())
                            .map(|turn| (turn.uuid, turn.issued_offset_ns))
                            .collect::<HashMap<_, _>>()
                    })
                    .unwrap_or_default();
                residual_retained = Some(capture.finish(&issued_times, Vec::new())?);
            }
            let residual = residual_retained
                .as_ref()
                .cloned()
                .unwrap_or_else(|| capture.take_residual_outputs());
            reports.transfer_residual_outputs(residual)?;
            processor_outcomes = reports.seal_processors().await?;
            Ok(())
        }
        .await
    } else {
        Ok(())
    };
    let shutdown = execution_backend.shutdown().await;
    let processor_join = reports.join_processors().await;
    let forwarding = match forwarded_task {
        Some(task) => task.await.context("joining centralized record forwarding"),
        None => Ok(()),
    };
    let execution_result =
        finish_with_shutdown(execution_result, processor_result, "record processor seal");
    let execution_result =
        finish_with_shutdown(execution_result, processor_join, "record processor join");
    let execution_result = finish_with_shutdown(execution_result, forwarding, "record forwarding");
    // Reconcile accepted native rows even when execution or backend shutdown
    // failed. Files cannot leave the shard before the actual flush/footer receipt.
    let native_output = capture.finish_record_lane().await;
    let mut native_output_receipts: Vec<_> = native_output
        .as_ref()
        .ok()
        .cloned()
        .flatten()
        .into_iter()
        .collect();
    let execution_result =
        finish_with_shutdown(execution_result, shutdown, "sharded execution backend");
    let execution_result = finish_with_shutdown(
        execution_result,
        native_output.map(|_| ()),
        "sharded ordinary output",
    );
    // Retain every drain before any fallible merge can drop unvisited outcomes.
    let mut processor_selected = processor_outcomes
        .iter_mut()
        .filter_map(|processor| processor.selected.take())
        .collect::<Vec<_>>();
    let outcome = (|| -> Result<ScheduledShardOutcome> {
        let phased = execution_result?;
        for phase in &phased.reports {
            let timing = &phase.report.schedule_timing;
            tracing::debug!(
                target: "aiperf_schedule_timing",
                shard_id,
                phase_id = %phase.phase_id,
                phase_kind = ?phase.kind,
                issued_turns = timing.issued_turns,
                early_turns = timing.early_turns,
                mean_issue_lateness_ms = timing.mean_issue_lateness_ms,
                max_issue_lateness_ms = timing.max_issue_lateness_ms,
                "local scheduled issuance timing"
            );
        }
        let drained = drained?;
        // A fold-and-drop mode folded each completed record into this shard's own bounded
        // accumulator as it streamed and dropped it (only errored records retained): sketch
        // keeps a t-digest partition, exact-fold keeps a dense EXACT accumulator
        // whose rows sit at their LOCAL-dense fold ordinals. The retain path keeps the full
        // record Vec. Shards merge accumulator-to-accumulator (`append_store` concatenates
        // the dense exact stores) downstream, so the coordinator never holds O(all records)
        // in either fold mode.
        let mut records = if capture.folds_records() {
            // The native lane's actual drain already completed above; the
            // coordinator may concatenate only after every shard returns its receipt.
            let (accumulator, errored) = capture.take_streamed();
            crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                accumulator: Box::new(accumulator),
                errored,
            }
        } else {
            crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                match residual_retained.take() {
                    Some(records) => records,
                    None => {
                        // Built only here, where the retained-record finalize
                        // actually reads it. Hoisting it above the fold/retain
                        // split cost one hash entry (a uuid plus its issued
                        // offset) per issued turn on every shard, and both
                        // common paths discarded it: a fold-and-drop capture
                        // (`metrics_only`/`exact_fold`, the default) never
                        // reaches this finalize, and a processor-owned shard has
                        // already taken `residual_retained`.
                        let issued_times = phased
                            .reports
                            .iter()
                            .flat_map(|report| report.report.turns.iter())
                            .map(|turn| (turn.uuid, turn.issued_offset_ns))
                            .collect::<HashMap<_, _>>();
                        capture.finish(&issued_times, drained)?
                    }
                },
            )
        };
        let mut prefix_cache_totals = match &records {
            crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                retained,
            ) => capture.prefix_cache_totals(retained)?,
            crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                ..
            } => capture.prefix_cache_totals(&[])?,
        };
        let mut summary_errors = capture.take_summary_errors();
        let mut processor_records = Vec::with_capacity(processor_outcomes.len());
        for (processor_index, processor) in processor_outcomes.into_iter().enumerate() {
            tracing::debug!(
                processor_index,
                retained_payload_high_water_bytes = processor.payload_high_water_bytes,
                run_retained_payload_high_water_bytes = processor.run_payload_high_water_bytes,
                "record processor sealed logical payload diagnostics"
            );
            if let Some(native) = processor.native {
                native_output_receipts.push(native);
            }
            if let Some(accuracy) = &shard_accuracy_processor {
                accuracy.adopt_request_metadata(processor.accuracy_metadata)?;
            }
            prefix_cache_totals.merge(&processor.prefix_cache_totals)?;
            summary_errors.extend(processor.summary_errors);
            processor_records.push(processor.records);
        }
        records.absorb_processors(processor_records)?;
        if processor_width > 0
            && let crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                accumulator,
                ..
            } = &mut records
        {
            // Keep metric/sketch merges in fixed worker order. Only the error
            // map restores the coordinator's first-ready-join representatives.
            reports.rebuild_error_summary(accumulator, summary_errors)?;
        }
        // Drain this shard's static-accuracy captures (empty for a non-accuracy run);
        // the coordinator concatenates every shard's captures and grades once.
        let accuracy_captures = shard_accuracy_processor
            .map(|processor| processor.take_captures())
            .transpose()?
            .unwrap_or_default();
        let was_cancelled = phased.phases.iter().any(|phase| phase.was_cancelled);
        let has_warmup = phased
            .reports
            .iter()
            .any(|report| report.kind == PhaseKind::Warmup);
        let phase_windows = phased
            .phases
            .iter()
            .map(crate::kernel::phase_window::PhaseWindowFact::from_stats)
            .collect();
        let branch_stats =
            crate::capture::execute::branch_stats::PhaseBranchSnapshots::from_reports(
                &phased.reports,
            )?;
        // This shard's share of the run-level truncation early-end counters. The
        // coordinator sums the shards to reproduce the oracle's whole-phase
        // aggregate (`records_tracker.py:341-346`).
        let sessions_ended_on_truncation = phased
            .phases
            .iter()
            .filter(|phase| phase.kind == PhaseKind::Profiling)
            .fold(0u64, |total, phase| {
                total.saturating_add(phase.sessions_ended_on_truncation)
            });
        let turns_skipped_on_truncation = phased
            .phases
            .iter()
            .filter(|phase| phase.kind == PhaseKind::Profiling)
            .fold(0u64, |total, phase| {
                total.saturating_add(phase.turns_skipped_on_truncation)
            });
        Ok(ScheduledShardOutcome {
            records,
            selected_outputs: Vec::new(),
            native_output_receipts,
            prefix_cache_totals,
            accuracy_captures,
            was_cancelled,
            report_tail_throttled: execution_backend.report_tail_throttled(),
            has_warmup,
            phase_windows,
            branch_stats,
            sessions_ended_on_truncation,
            turns_skipped_on_truncation,
        })
    })();
    let selected_drain = selected_outputs
        .as_ref()
        .map(|capture| capture.close_shard())
        .transpose();
    match outcome {
        Ok(mut outcome) => {
            outcome.selected_outputs = std::mem::take(&mut processor_selected);
            outcome.selected_outputs.extend(selected_drain?);
            Ok(outcome)
        }
        Err(error) => {
            for pending in processor_selected {
                let _ = pending.drain().await;
            }
            if let Some(selected) = &selected_outputs {
                selected.abort();
            }
            let selected_result = match selected_drain {
                Ok(Some(pending)) => pending.drain().await.map(|_| ()).map_err(Into::into),
                Ok(None) => Ok(()),
                Err(error) => Err(error.into()),
            };
            finish_with_shutdown(Err(error), selected_result, "selected shard output")
        }
    }
}

/// Bind only a phase that owns the authored cohort's actual residue class.
fn authored_user_centric_cohort(
    sliced: &PhaseSpec,
    authored: Option<&PhaseSpec>,
    shard_id: usize,
    workers: u32,
) -> Option<aiperf_workloads::scheduling::user_centric::AuthoredUserCentricCohort> {
    match (sliced, authored) {
        (
            PhaseSpec::UserCentric {
                users: sliced_users,
                common,
                ..
            },
            Some(PhaseSpec::UserCentric { users, rate, .. }),
        ) if workers > 1
            && !common.adaptive_scale.as_ref().is_some_and(|adaptive| {
                matches!(
                    adaptive.control_variable,
                    aiperf_core::protocol::protocol_dto::AdaptiveControlVariableSpec::Users
                )
            })
            && *sliced_users
                == aiperf_core::model::distributed::owned_positions(
                    *users as u64,
                    shard_id as u32,
                    workers,
                ) as usize =>
        {
            Some(
                aiperf_workloads::scheduling::user_centric::AuthoredUserCentricCohort {
                    users: *users,
                    request_rate: *rate,
                    thread_id: shard_id as u32,
                    workers,
                },
            )
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
