// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Top-level native execution entrypoints, run summaries, and artifact writers.

use crate::kernel::profile_metric_coverage::evaluate_profile_metric_coverage;
use crate::phase::execute::plan::ExactFoldInputs;
use crate::phase::execute::plan::exact_fold_eligible;
use crate::phase::execute::plan::wants_per_record_artifacts;
use crate::phase::execute::ramp_adaptive::build_tokenizer;
use crate::phase::execute::ramp_adaptive::record_token_accounting;
use crate::runtime::execute::sidecars::PreparedNativeSidecarResources;
use crate::runtime::execute::sidecars::content_server_media_base;
use crate::runtime::execute::sidecars::create_run_artifacts;
use aiperf_core::model::distributed::WorkerGroupPartition;
use aiperf_workloads::scheduling::endpoint_plan::default_prepared_endpoint_profile;
use aiperf_workloads::scheduling::endpoint_plan::is_fixed_schedule;
use anyhow::Context;
use std::collections::BTreeMap;

use crate::readiness::{PreparedOnlineReadiness, ReadinessTransportFactory};
use aiperf_core::clock::Clock;
use aiperf_core::clock::{RealClock, RealClockAnchor};
use aiperf_core::config::model::phase::PhaseSessions;
use aiperf_core::config::model::workload_kind::format_honours_absolute_start_offsets;
use aiperf_core::config::{failure::OnFailure, model::DispatchMode};
use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_core::model::exchange::TextTokenizer;
#[cfg(any(test, feature = "distributed"))]
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::metrics::{
    AccumulatorSummary, ExportContext, MediaFetchCounters, MetricsConfig, NativeReport,
    Phase as MetricsPhase, RunOutcome,
};
use aiperf_core::model::report::report_output::ReportPairRunFacts;
use aiperf_core::model::report::{
    metric_tag::MetricTagId,
    report_output::{ReportRunInfo, ReportServerMetricsMetadata, ReportSummary},
};
#[cfg(test)]
use aiperf_core::protocol::protocol_dto::MetricsSpec;
use aiperf_core::protocol::protocol_dto::{ModelSelectionStrategy, PhaseSpec};
use aiperf_core::request_execution::token_accounting::{
    AuthoredInputTokenCounter, RecordTokenAccounting,
};
use aiperf_core::rng::RngRoot;
use aiperf_results::accuracy::{AccuracyEvaluator, EvaluatorLoadConfig, EvaluatorLoadResult};
use aiperf_results::gpu_telemetry::EnergyEfficiencyInputs;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::records::{
    OutputsArtifact, OutputsWallClock, group_record_errors, record_lane::RecordArtifactLane,
    write_outputs_json, write_raw_records_jsonl, write_records_csv, write_records_jsonl,
};
use aiperf_results::server_metrics::accumulator::ServerMetricsSummary;
use aiperf_workloads::graph::phase_runtime::GraphTraceTerminalCallback;
use aiperf_workloads::graph::replay::{
    CacheIsolationPolicy, CompletedReplayTask, ReplayCheckpoint, ReplayProvenance,
    ReplayRunIdentity, ReplayTaskClassification, ReplayTaskFacts, ReplayTaskOutcome,
    ReplayTraceSupplement, TraceTerminalReason, classify_replay_task, recorded_stop_is_verified,
    redact_replay_provenance, render_replay_failures,
};
use aiperf_workloads::graph::tools::{
    TraceProgramDriverFactory, is_recorded_submission_completion,
};
use anyhow::{Result, anyhow, bail, ensure};
use std::{
    cell::RefCell,
    collections::BTreeSet,
    path::{Component, Path},
    rc::Rc,
    sync::Arc,
};
use {
    crate::capture::accuracy::AccuracyDataset, crate::capture::accuracy::AccuracyRecordProcessor,
    crate::capture::accuracy::load_evaluator_problems_with_grader,
    crate::capture::gpu_telemetry::GpuTelemetryRun,
    crate::capture::network_latency::NetworkLatencyRun,
    crate::capture::network_latency::WorkerGroupNetworkRtt,
    crate::capture::network_latency::resolve_worker_group_network_rtt,
    crate::capture::server_metrics::ServerMetricsRun,
    crate::graph::execute::graph_backend::OnlineGraphPhaseBackendFactory,
    crate::graph::execution::GraphEndpointRuntimeFactory,
    crate::graph::execution::GraphPlacementFactory,
    crate::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory,
    crate::graph::phase_runtime::run_graph_phases,
    crate::phase::execute::dataset_build::artifact_path,
    crate::phase::execute::dataset_build::inherit_profiling_cancellation,
    crate::phase::execute::dataset_build::metrics_config,
    crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::NativeWorkloadPlan,
    crate::phase::execute::plan::exact_fold_enabled_by_env,
    crate::phase::execute::plan::validate_plan,
    crate::request::turn_execution::RequestExecutorFactory,
    crate::runtime::execute::compose_sidecars::PhaseExportContext,
    crate::runtime::execute::compose_sidecars::compose_phase_sidecars,
    crate::runtime::execute::compose_sidecars::defer_local_phase_export_outcome,
    crate::runtime::execute::compose_sidecars::execute_native_inner,
    crate::runtime::execute::compose_sidecars::observe_server_metrics_cancellation,
    crate::runtime::execute::compose_sidecars::write_phase_summary_exports_with_records,
    crate::runtime::execute::sidecars::BuiltinNativeSidecarResourceFactory,
    crate::runtime::execute::sidecars::NativeSidecarResourceFactory,
    crate::runtime::execute::sidecars::prepare_execute_entry_artifact_dir,
    crate::runtime::execution_factories::ExecutionFactories,
    crate::runtime::extensions::AIPerfRegistry,
    aiperf_workloads::graph::phase_runtime::validate_graph_phases,
    aiperf_workloads::scheduling::phase_identity::phase_identities,
};
#[cfg(test)]
use {
    crate::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
    crate::request::turn_execution::ExecutionBackendConfig,
    aiperf_core::model::metrics::ModelEndpoint,
    aiperf_core::model::metrics::captured::{CapturedHttpExchange, CapturedModelOutput},
    aiperf_core::request_execution::dispatch::RequestExecutor,
    async_trait::async_trait,
};

mod output_supervisor;
mod request_replay_artifacts;
use crate::kernel::{
    phase_window::{
        PhaseWindow, PhaseWindowFact, profiling_active_duration_ns, profiling_window,
        warmup_active_duration_ns, warmup_window,
    },
    shutdown::finish_with_shutdown,
};

struct PreparedNativeExecution<'a> {
    clock: Rc<dyn Clock>,
    real_clock_anchor: RealClockAnchor,
    transport_factory: Arc<dyn RequestExecutorFactory>,
    graph_placement: &'a dyn GraphPlacementFactory,
    trace_driver: Arc<dyn TraceProgramDriverFactory>,
    endpoint_control_http: Arc<dyn crate::endpoint_control::EndpointControlHttpProviderFactory>,
    registry: &'a AIPerfRegistry,
    sidecar_factory: &'a dyn NativeSidecarResourceFactory,
    docker_preflight_runtime_factory:
        &'a dyn crate::runtime::application::DockerPreflightRuntimeFactory,
    readiness: Option<(
        Box<dyn PreparedOnlineReadiness>,
        &'a dyn ReadinessTransportFactory,
    )>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
}

/// Runtime-only dependencies shared by the graph and scheduled native drivers.
struct NativeExecutionDispatch<'a> {
    transport_factory: Arc<dyn RequestExecutorFactory>,
    graph_placement: &'a dyn GraphPlacementFactory,
    trace_driver: Arc<dyn TraceProgramDriverFactory>,
    registry: &'a AIPerfRegistry,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
}

fn date_local_profiling_summary(summary: &mut ReportSummary, accumulator: &MetricsAccumulator) {
    let all_record_span = summary.start_time.zip(summary.end_time);
    let dated_span = accumulator
        .column_store()
        .successful_record_span_ns(&ExportContext::phase(MetricsPhase::Profiling))
        .or(all_record_span);
    summary.start_time = dated_span.map(|(start, _)| start);
    summary.end_time = dated_span.map(|(_, end)| end);
}

/// Run-level facts derived from one pass over a run's captured records.
///
/// The graph tail derives the run span, warmup presence, and
/// successful-endpoint set from the full record population before any fold
/// drops clean rows. Sharing that one pass keeps the
/// per-record cost allocation-free: an endpoint URL is cloned only the first
/// time it is observed, so a run against a handful of URLs allocates a
/// handful of strings rather than one per record.
#[derive(Default)]
struct CapturedRecordScan {
    has_warmup: bool,
    profiling_start: Option<i64>,
    profiling_end: Option<i64>,
    run_start: Option<i64>,
    run_end: Option<i64>,
    endpoints_successful: BTreeSet<String>,
}

impl CapturedRecordScan {
    /// Fold one record's run-level facts into the scan.
    fn observe(&mut self, ingest: &aiperf_core::model::metrics::RecordIngest) {
        if ingest.phase == MetricsPhase::Warmup {
            self.has_warmup = true;
        }
        self.run_start = Some(
            self.run_start
                .map_or(ingest.start_ns, |start| start.min(ingest.start_ns)),
        );
        self.run_end = Some(
            self.run_end
                .map_or(ingest.end_ns, |end| end.max(ingest.end_ns)),
        );
        if ingest.phase == MetricsPhase::Profiling {
            self.profiling_start = Some(
                self.profiling_start
                    .map_or(ingest.start_ns, |start| start.min(ingest.start_ns)),
            );
            self.profiling_end = Some(
                self.profiling_end
                    .map_or(ingest.end_ns, |end| end.max(ingest.end_ns)),
            );
            if !ingest.errored
                && !ingest.canceled
                && let Some(url) = &ingest.dimensions.endpoint_url
                && !self.endpoints_successful.contains(url)
            {
                self.endpoints_successful.insert(url.clone());
            }
        }
    }
}

/// Derive the run-level facts of a whole captured-record population; the
/// allocation tests compare the fused reduction against it.
#[cfg(test)]
fn scan_captured_records(records: &[CapturedRecord]) -> CapturedRecordScan {
    let mut scan = CapturedRecordScan::default();
    for record in records {
        scan.observe(&record.ingest);
    }
    scan
}

/// Reduce one captured-record population into the run's retained set while
/// deriving every record's run-level facts.
///
/// `on_record` runs once per record before the retention decision, so the
/// caller folds the record into its metrics accumulator (and streams the
/// per-record artifact row on the fold path) without a second pass. The retain
/// path keeps every record and therefore sizes its output from the input
/// length; the fold path retains only errored records and starts empty.
fn reduce_captured_records(
    records: Vec<CapturedRecord>,
    graph_fold: bool,
    mut on_record: impl FnMut(&CapturedRecord) -> Result<()>,
) -> Result<(Vec<CapturedRecord>, CapturedRecordScan)> {
    let mut scan = CapturedRecordScan::default();
    let mut retained = Vec::with_capacity(if graph_fold { 0 } else { records.len() });
    for record in records {
        on_record(&record)?;
        scan.observe(&record.ingest);
        let is_error = record.ingest.errored || record.ingest.canceled;
        if !graph_fold || is_error {
            retained.push(record);
        }
    }
    Ok((retained, scan))
}

#[cfg(test)]
#[path = "entrypoints/record_reduction_allocation_tests.rs"]
mod record_reduction_allocation_tests;

pub(crate) struct NativeExecutionDependencies<'a> {
    pub(crate) transport_factory: Arc<dyn RequestExecutorFactory>,
    pub(crate) graph_placement: &'a dyn GraphPlacementFactory,
    pub(crate) trace_driver: Arc<dyn TraceProgramDriverFactory>,
    pub(crate) endpoint_control_http:
        Arc<dyn crate::endpoint_control::EndpointControlHttpProviderFactory>,
    pub(crate) registry: &'a AIPerfRegistry,
    pub(crate) sidecar_factory: &'a dyn NativeSidecarResourceFactory,
    pub(crate) docker_preflight_runtime_factory:
        &'a dyn crate::runtime::application::DockerPreflightRuntimeFactory,
    pub(crate) readiness: Option<(
        Box<dyn PreparedOnlineReadiness>,
        &'a dyn ReadinessTransportFactory,
    )>,
    pub(crate) cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Runtime-only duplex-session identity for a direct `--execute-v2`
    /// session, threaded the same way as `cancellation`. See
    /// [`crate::capture::execute::live_publisher::LivePublisherInputs`].
    pub(crate) live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    pub(crate) results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
}

/// Clamp each fixed-schedule request cap to its offset-window-filtered corpus
/// and resolve the session count before partitioning thread budgets.
pub(crate) fn normalize_fixed_schedule_targets(
    dataset: &aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phases: &mut [PhaseSpec],
) -> Result<()> {
    let full_view = dataset.full_view();
    for phase in phases {
        let PhaseSpec::FixedSchedule {
            common,
            start_offset,
            end_offset,
            ..
        } = phase
        else {
            continue;
        };
        let view = full_view.filter_first_turn_window(*start_offset, *end_offset)?;
        let sessions = view.selected_positions().len();
        let turns: usize = view
            .selected_positions()
            .filter_map(|position| view.metadata_at(position))
            .map(|metadata| metadata.turns.len())
            .sum();
        common.requests = Some(
            common
                .requests
                .map_or(turns as u64, |cap| cap.min(turns as u64)),
        );
        common.sessions = Some(aiperf_core::config::model::phase::PhaseSessions::Count(
            sessions as u64,
        ));
    }
    Ok(())
}

/// Local prepared-linear admission after each phase's dataset view is applied.
/// Centralized admission needs only one sampleable position per phase; sharded
/// admission counts the full capacity to bound its worker grid. The distributed
/// controller separately checks the full corpus and each fixed-schedule window.
fn scheduled_sampleable_corpus_admission_capacity(
    dataset: &aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phases: &[PhaseSpec],
    centralized: bool,
) -> Result<usize> {
    let full_view = dataset.full_view();
    let mut capacity: Option<usize> = None;
    for phase in phases {
        let phase_view = match phase {
            PhaseSpec::FixedSchedule {
                start_offset,
                end_offset,
                ..
            } => full_view.filter_first_turn_window(*start_offset, *end_offset)?,
            _ => full_view.clone(),
        };
        let phase_capacity = phase_view
            .sampleable_positions()
            .take(if centralized { 1 } else { usize::MAX })
            .count();
        capacity = Some(capacity.map_or(phase_capacity, |current| current.min(phase_capacity)));
    }
    Ok(capacity.unwrap_or_default())
}

/// Resolve full-pass session bounds before local thread slicing, retaining only
/// runtime provenance so the phase source can realign its sampler at phase start.
fn normalize_full_pass_targets(
    full_view: &aiperf_workloads::dataset::ResidentDatasetView,
    phases: &mut [PhaseSpec],
    centralized: bool,
) -> Result<()> {
    if !phases
        .iter()
        .any(|phase| phase.common().sessions.is_some_and(PhaseSessions::is_all))
    {
        return Ok(());
    }
    for phase in phases {
        if !phase.common().sessions.is_some_and(PhaseSessions::is_all) {
            continue;
        }
        ensure!(
            aiperf_workloads::dataset::sampler::supports_full_pass_sampling(
                full_view.sampling_strategy()
            ),
            "Phase '{}' sets sessions: all (one full pass over every conversation), but sampling \
             strategy {:?} cannot guarantee coverage. Random sampling and custom strategies can \
             repeat some conversations and skip others. Use --dataset-sampling-strategy \
             sequential or shuffle, or bound the run with --num-conversations (sessions: N in YAML).",
            phase.common().name,
            full_view.sampling_strategy()
        );
        let phase_view = match phase {
            PhaseSpec::FixedSchedule {
                start_offset,
                end_offset,
                ..
            } => full_view.filter_first_turn_window(*start_offset, *end_offset)?,
            _ => full_view.clone(),
        };
        let capacity = phase_view.sampleable_positions().count() as u64;
        tracing::info!(
            "Phase {}: sessions=all, running one full pass over {} conversations",
            phase.common().name,
            aiperf_core::fsio::number_format::comma_u64(capacity)
        );
        let capacity = match ModuloWorkerGroupPartition::from_env()
            .filter(|partition| partition.worker_group_count() > 1 && !centralized)
        {
            Some(partition) => aiperf_core::model::distributed::owned_positions(
                capacity,
                partition.worker_group_id(),
                partition.worker_group_count(),
            ),
            None => capacity,
        };
        let common = phase.common_mut();
        common.sessions = Some(PhaseSessions::Count(capacity));
        common.sessions_from_dataset = true;
    }
    Ok(())
}

/// Resolve full-pass bounds for either scheduled or graph execution without
/// conflating their dataset models or authored phase indices.
pub(crate) fn resolved_sessions_for_plan(
    plan: &crate::phase::execute::plan::NativeWorkloadPlan,
) -> Result<std::collections::BTreeMap<usize, u64>> {
    match &plan.dataset {
        crate::phase::execute::plan::NativeDatasetPlan::PreparedLinear(_) => Ok(
            aiperf_core::model::report::export_config::resolved_sessions_from_phases(
                &plan.phases,
                &plan.authored_phase_indices,
            ),
        ),
        crate::phase::execute::plan::NativeDatasetPlan::Graph(graph)
            if graph.input.is_request_replay() =>
        {
            // Request-only replay bounds the bundle, then clears the executed
            // phase stop so per-call traces cannot consume it again. Resolve the
            // original full pass from the shaped bundle and authored public stop.
            let count =
                aiperf_workloads::input::graph_input::request_replay_session_count(&graph.input)
                    as u64;
            Ok(
                aiperf_core::model::report::export_config::authored_full_pass_phase_indices(
                    &plan.export,
                )
                .into_iter()
                .map(|index| (index, count))
                .collect(),
            )
        }
        crate::phase::execute::plan::NativeDatasetPlan::Graph(graph) => {
            let mut resolved = std::collections::BTreeMap::new();
            for (execution_index, phase) in plan.phases.iter().enumerate() {
                if !phase.common().sessions.is_some_and(PhaseSessions::is_all) {
                    continue;
                }
                let authored_index = if plan.authored_phase_indices.is_empty() {
                    execution_index
                } else {
                    let Some(index) = plan
                        .authored_phase_indices
                        .get(execution_index)
                        .copied()
                        .flatten()
                    else {
                        continue;
                    };
                    index
                };
                let count =
                    aiperf_workloads::graph::phase_runtime::full_pass_sampleable_root_count(
                        graph.input.as_ref(),
                        phase,
                        graph.t_star_window,
                    )?;
                resolved.insert(authored_index, count as u64);
            }
            Ok(resolved)
        }
        _ => Ok(std::collections::BTreeMap::new()),
    }
}

/// Project the structural corpus facts a distributed controller admits on,
/// from the corpus this process has already composed.
///
/// Both facts come from one dataset load, because the controller pays for that
/// load exactly once per run and a second one would be both slow and a second
/// chance to diverge.
pub(crate) fn scheduled_distributed_corpus_facts(
    dataset: &aiperf_workloads::input::dataset_input::PreparedDatasetInput,
    phases: &[PhaseSpec],
    benchmark_id: &str,
    run_rng_root: aiperf_core::rng::RngRoot,
    ignore_trace_delays: bool,
) -> Result<crate::kernel::distributed_hooks::DistributedCorpusFacts> {
    let full_view = dataset.full_view();
    // The run-wide cursor addresses the whole sampleable corpus; a fixed
    // schedule addresses its own filtered corpus through its own facts below.
    let sampleable_capacity = full_view.sampleable_positions().count();
    ensure!(
        sampleable_capacity > 0,
        "scheduled phase contains no sampleable conversations"
    );
    let fixed_schedules = phases
        .iter()
        .enumerate()
        .filter_map(|(phase_index, phase)| match phase {
            PhaseSpec::FixedSchedule {
                auto_offset,
                start_offset,
                end_offset,
                ..
            } => Some(fixed_schedule_phase_facts(
                &full_view,
                phase_index,
                *auto_offset,
                *start_offset,
                *end_offset,
                ignore_trace_delays,
            )),
            _ => None,
        })
        .collect::<Result<Vec<_>>>()?;
    let cache_bust = dataset
        .cache_bust_target
        .filter(|target| *target != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None)
        .map(|target| -> Result<_> {
            let conversation_ids = full_view
                .sampleable_positions()
                .map(|position| {
                    full_view
                        .metadata_at(position)
                        .map(|metadata| metadata.conversation_id.to_string())
                        .ok_or_else(|| anyhow!("scheduled marker position has no metadata"))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(
                crate::kernel::distributed_hooks::DistributedCacheBustFacts {
                    benchmark_id: benchmark_id.to_owned(),
                    target,
                    conversation_ids,
                },
            )
        })
        .transpose()?;
    Ok(crate::kernel::distributed_hooks::DistributedCorpusFacts {
        cache_bust,
        graph: None,
        agent_task_source: None,
        sampleable_capacity,
        sampling_strategy: full_view.sampling_strategy().to_owned(),
        turns_by_draw_position: Some(full_view.sampleable_turn_counts()),
        // The run-scoped sampler is built by the first scheduled phase.
        sampler_root: crate::phase::execute::dataset_build::scheduled_dataset_sampler_root(
            dataset.random_seed.map_or(run_rng_root, |seed| {
                aiperf_core::rng::RngRoot::new(Some(seed))
            }),
            run_rng_root,
            0,
            aiperf_core::rng::configured_runtime_rng_backend(),
        ),
        fixed_schedules,
        phase_identities: crate::kernel::distributed_hooks::configured_phase_identities(phases),
        // The scheduled lowering executes exactly the authored phases.
        profile_metric_coverage:
            crate::kernel::profile_metric_coverage::ProfileMetricCoveragePlan::authored(phases),
        recorded_replay_provenance: None,
        agentic: None,
        authored_phase_indices: Vec::new(),
        dataset_provenance: dataset.remote_provenance.clone(),
    })
}

/// Project one fixed-schedule phase's replay schedule from its
/// offset-window-filtered corpus. Schedule zero is the earliest first-turn
/// timestamp under `auto_offset`, else the authored start offset. A timestamped
/// continuation keeps its absolute offset; an untimestamped continuation uses
/// its relative delay unless `ignore_trace_delays`, otherwise on completion.
/// This matches the local source's filtered timing view.
fn fixed_schedule_phase_facts(
    full_view: &aiperf_workloads::dataset::ResidentDatasetView,
    phase_index: usize,
    auto_offset: bool,
    start_offset: Option<f64>,
    end_offset: Option<f64>,
    ignore_trace_delays: bool,
) -> Result<crate::kernel::distributed_hooks::FixedSchedulePhaseFacts> {
    use crate::kernel::distributed_hooks::{
        FixedScheduleConversationFacts, FixedScheduleTurnTiming,
    };
    use aiperf_workloads::scheduling::fixed_schedule::milliseconds_to_ns;
    let view = full_view.filter_first_turn_window(start_offset, end_offset)?;
    let mut firsts = Vec::new();
    for position in view.sampleable_positions() {
        let metadata = view
            .metadata_at(position)
            .ok_or_else(|| anyhow!("fixed-schedule position {position} has no metadata"))?;
        let Some(first) = metadata.turns.first() else {
            continue;
        };
        let timestamp_ms = first
            .timestamp_ms
            .filter(|ms| ms.is_finite())
            .ok_or_else(|| {
                anyhow!(
                    "First turn of {} missing a finite timestamp_ms",
                    metadata.conversation_id
                )
            })?;
        firsts.push((timestamp_ms, metadata));
    }
    ensure!(
        !firsts.is_empty(),
        "No conversations with valid first-turn timestamps found"
    );
    let schedule_zero_ms = if auto_offset {
        firsts
            .iter()
            .map(|(timestamp_ms, _)| *timestamp_ms)
            .fold(f64::INFINITY, f64::min)
    } else {
        start_offset.unwrap_or(0.0)
    };
    let conversations = firsts
        .into_iter()
        .map(|(timestamp_ms, metadata)| {
            let continuations = metadata.turns[1..]
                .iter()
                .map(|turn| {
                    Ok(match (turn.timestamp_ms, turn.delay_ms) {
                        (Some(timestamp_ms), _) => FixedScheduleTurnTiming::AtOffset(
                            milliseconds_to_ns(timestamp_ms - schedule_zero_ms)?,
                        ),
                        (None, Some(delay_ms)) if !ignore_trace_delays => {
                            FixedScheduleTurnTiming::AfterDelay(milliseconds_to_ns(delay_ms)?)
                        }
                        (None, _) => FixedScheduleTurnTiming::OnCompletion,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(FixedScheduleConversationFacts {
                conversation_id: metadata.conversation_id.to_string(),
                first_offset_ns: milliseconds_to_ns(timestamp_ms - schedule_zero_ms)?,
                continuations,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let requests = conversations
        .iter()
        .map(|conversation| conversation.continuations.len() as u64 + 1)
        .sum();
    Ok(crate::kernel::distributed_hooks::FixedSchedulePhaseFacts {
        phase_index,
        sessions: conversations.len() as u64,
        requests,
        conversations,
    })
}

fn dynamic_rate_needs_single_issuer(
    dataset: &NativeDatasetPlan,
    phases: &[PhaseSpec],
    dispatch: DispatchMode,
) -> bool {
    matches!(
        dataset,
        NativeDatasetPlan::PreparedLinear(_) | NativeDatasetPlan::StaticAccuracy(_)
    ) && dispatch == DispatchMode::Independent
        && phases
            .iter()
            .any(|phase| phase.common().rate_ramp.is_some() || phase.common().rate_series.is_some())
}

fn finish_native_shard_cleanup(
    result: Result<NativeExecutionOutcome>,
    directories: &mut crate::capture::shard_artifacts::ShardArtifactDirectories,
) -> Result<NativeExecutionOutcome> {
    // The execution owner has joined its workers/processors and supervision
    // has joined the ordinary writer. Earlier cleanup can race failed seals or
    // startup rollback; waiting for concatenation misses those failures entirely.
    // Only an outputs merge/publication failure retains source shards. Execution
    // failure, cancellation, or deferred failure after publication does not leak
    // run scratch or poison the next run's exclusive shard reservation.
    let retain_sources = result.as_ref().is_err_and(|error| {
        error
            .downcast_ref::<crate::capture::shard_artifacts::OutputsJsonMergeError>()
            .is_some()
    });
    let cleanup = if retain_sources {
        for path in directories.recovery_paths() {
            tracing::warn!(
                path = %path.display(),
                "retaining outputs.json source shard after publication failure; remove it before rerunning with the same artifact directory"
            );
        }
        Ok(())
    } else {
        directories.cleanup()
    };
    finish_with_shutdown(result, cleanup, "native shard artifacts")
}

/// The single native driver layer: construct the run clock once, then let the
/// clock drive itself.
///
/// The `{clock}` seam is the whole difference between a real and a virtual run.
/// The transport binding declares which via
/// [`uses_virtual_clock`](crate::runtime::registry::NativeTransportExecution::uses_virtual_clock)
/// (only `dry_run` with `clock: sim` says virtual); everything downstream —
/// reactor discipline ([`Clock::drive`]), graph placement, and worker count — is
/// a pure function of that one bit, chosen here and nowhere else. A virtual run
/// forces one worker and inline whole-trace placement because a `SimClock` can
/// only advance the single reactor its idle-pump drives; thread-per-core workers
/// own private reactors the pump cannot reach.
pub(crate) fn execute_prepared_native_plan_uncommitted_with_runtime_factories(
    mut plan: NativeWorkloadPlan,
    dependencies: NativeExecutionDependencies<'_>,
    transaction: &mut dyn crate::runtime::registry::PreparedRunTransaction,
    report_facts: ReportPairRunFacts,
    run_metadata: BTreeMap<String, String>,
) -> Result<crate::runtime::registry::PreparedRunReceipt> {
    let NativeExecutionDependencies {
        transport_factory,
        graph_placement,
        trace_driver,
        endpoint_control_http,
        registry,
        sidecar_factory,
        docker_preflight_runtime_factory,
        readiness,
        cancellation,
        live_publisher,
        results_root,
    } = dependencies;
    validate_plan(&plan)?;
    aiperf_core::segment_store::program::body::configured_body_max_slices()?;
    let virtual_clock = plan
        .transport
        .as_ref()
        .is_some_and(|transport| transport.uses_virtual_clock());
    // Refuse a captured mixed origin before any route prepares persistent state.
    crate::kernel::worker_group_origin::ensure_shared_origin_compatible(virtual_clock)?;
    // Resolve the complete run before graph/scheduled dispatch and worker slicing.
    inherit_profiling_cancellation(&mut plan.phases);
    // The engine owns artifact-dir resolution and creation (plan-time stays
    // side-effect-free): absolutize the authored path lexically and create it
    // fail-closed before any preparation work, so every downstream artifact
    // writer (compose_sidecars, request-replay, graph) inherits one absolute,
    // existing root.
    prepare_execute_entry_artifact_dir(&mut plan.artifact_dir)?;
    if let NativeDatasetPlan::PreparedLinear(prepared) = &plan.dataset {
        normalize_full_pass_targets(
            &prepared.full_view(),
            &mut plan.phases,
            plan.dispatch_mode == DispatchMode::Centralized,
        )?;
    }
    let resolved_sessions = if plan
        .export
        .genai_perf
        .envelope
        .profile_summary_context
        .is_some()
    {
        resolved_sessions_for_plan(&plan)?
    } else {
        std::collections::BTreeMap::new()
    };
    aiperf_core::model::report::export_config::apply_resolved_sessions(
        &mut plan.export,
        &resolved_sessions,
    );
    // Resolve requests as min(authored cap, filtered turns) and sessions from
    // the filtered trace before thread slicing. A controller child already
    // receives its wire budgets and does not normalize them again.
    if let NativeDatasetPlan::PreparedLinear(prepared) = &plan.dataset
        && ModuloWorkerGroupPartition::from_env().is_none()
    {
        normalize_fixed_schedule_targets(prepared, &mut plan.phases)?;
    }
    // Cap independent worker grids so the FULL
    // `worker_groups * workers` fits within the least sampleable
    // phase-effective corpus. Fixed schedules can narrow the resident view
    // before their source is built; applying the same capacity here prevents
    // an empty shard before worker startup. Centralized dispatch instead has
    // one issuer owning the full worker-group partition and uses `workers` as
    // its independent credit-execution pool, so it has no per-worker source
    // to admit. Every dispatch mode still requires a nonempty phase-effective
    // corpus before preparing artifact writers (the artifact directory already
    // exists). Graph and static-accuracy plans partition differently and are left
    // untouched.
    if let NativeDatasetPlan::PreparedLinear(prepared) = &plan.dataset {
        let centralized = plan.dispatch_mode == DispatchMode::Centralized;
        let sampleable_capacity =
            scheduled_sampleable_corpus_admission_capacity(prepared, &plan.phases, centralized)?;
        ensure!(
            sampleable_capacity > 0,
            "scheduled phase contains no sampleable conversations"
        );
        // The worker grid width is `worker_groups * workers`; `worker_groups` comes from the same
        // `AIPERF_WORKER_GROUP_COUNT` env the two-level partition reads (default 1).
        let worker_groups = ModuloWorkerGroupPartition::from_env()
            .map(|partition| partition.worker_group_count())
            .unwrap_or(1)
            .max(1) as usize;
        let max_workers = (sampleable_capacity / worker_groups).max(1);
        if !centralized && plan.workers > max_workers {
            plan.workers = max_workers;
            plan.worker_reduction_reasons.push("corpus_size");
        }
    }
    // Adaptive scale must observe the run's AGGREGATE load through ONE controller
    // on ONE control knob. Under thread-per-core sharding each of W workers would
    // run its own controller over a 1/W load slice — none reaching a coherent
    // saturation decision — and all W would race the same adaptive artifact files.
    // Pin adaptive runs to a single worker so the controller is global and its
    // artifact writer is unique.
    //
    // Neither hazard exists under controller-owned routing, and the pin would be
    // actively wrong there: this process runs no adaptive controller and writes
    // no adaptive artifact at all — the run's one controller lives in the
    // *controller* process, and each shard here only opens a window sampler and
    // ships what it measured. Aggregation across shards is the same exact
    // concatenation the controller already performs across worker groups. Pinning
    // would instead drop this group to one worker, which controller-owned
    // routing refuses outright (`compose_sidecars`), so an adaptive centralized
    // run could never start.
    //
    // The condition is `centralized` AND *a controller child* — the same pair
    // `compose_sidecars` uses to decide whether this process can reach the
    // credit lane at all. A single-process local `centralized` run has no
    // controller, builds its own adaptive controller per shard, and therefore
    // keeps the pin.
    let is_controller_owned = plan.dispatch_mode
        == aiperf_core::config::model::DispatchMode::Centralized
        && ModuloWorkerGroupPartition::from_env().is_some();
    if plan.workers > 1
        && !is_controller_owned
        && plan
            .phases
            .iter()
            .any(|phase| phase.common().adaptive_scale.is_some())
    {
        plan.workers = 1;
        plan.worker_reduction_reasons.push("adaptive_scale");
    }
    // A rate ramp/series retargets ONE renewal frontier. An
    // autonomous (`independent`) process with W threads would
    // build W pending targets at the initial low rate and sleep through the
    // ramp, so it runs one issuer per process — a single-process run and each
    // autonomous worker group alike (each group paces its own rate share).
    // Centralized already has one issuer: the local pipeline's, or the
    // distributed controller's, whose actuators retarget its one pacer.
    if plan.workers > 1
        && dynamic_rate_needs_single_issuer(&plan.dataset, &plan.phases, plan.dispatch_mode)
    {
        tracing::info!(
            previous_workers = plan.workers,
            effective_workers = 1,
            reason = "dynamic_rate_single_issuer",
            "Rate ramp/series uses one issuer per process"
        );
        plan.workers = 1;
        plan.worker_reduction_reasons
            .push("dynamic_rate_single_issuer");
    }
    let real_clock_anchor = RealClockAnchor::now();
    #[cfg(test)]
    execution_anchor_capture::record_created(real_clock_anchor.instant());
    let clock: Rc<dyn Clock> = if virtual_clock {
        Rc::new(aiperf_core::clock::SimClock::new())
    } else {
        RealClock::from_anchor(real_clock_anchor)
    };
    let inline_placement = crate::graph::execution::InlineGraphPlacementFactory;
    let placement: &dyn GraphPlacementFactory = if virtual_clock {
        if plan.workers > 1 {
            plan.worker_reduction_reasons.push("virtual_clock");
        }
        plan.workers = 1;
        &inline_placement
    } else {
        graph_placement
    };
    let slot: Rc<RefCell<Option<Result<crate::runtime::registry::PreparedRunReceipt>>>> =
        Rc::new(RefCell::new(None));
    let slot_for_body = slot.clone();
    let clock_for_body = clock.clone();
    let outcome = clock.drive(Box::pin(async move {
        let report = prepare_and_execute_native(
            plan,
            PreparedNativeExecution {
                clock: clock_for_body,
                real_clock_anchor,
                transport_factory,
                graph_placement: placement,
                trace_driver,
                endpoint_control_http: endpoint_control_http.clone(),
                registry,
                sidecar_factory,
                docker_preflight_runtime_factory,
                readiness,
                cancellation,
                live_publisher,
                results_root,
            },
            transaction,
            report_facts,
            run_metadata,
            resolved_sessions,
        )
        .await;
        *slot_for_body.borrow_mut() = Some(report);
    }));
    ensure!(
        !outcome.deadlocked,
        "native virtual-clock run deadlocked: parked with no schedulable virtual-time event"
    );
    slot.borrow_mut()
        .take()
        .ok_or_else(|| anyhow!("native run driver produced no report"))?
}

#[cfg(test)]
type UserFilePreWriteHook = Box<dyn FnOnce(&Path, &Path)>;

#[cfg(test)]
thread_local! {
    static USER_FILE_PRE_WRITE_HOOK: RefCell<Option<UserFilePreWriteHook>> =
        const { RefCell::new(None) };
}

#[cfg(test)]
fn run_user_file_pre_write_hook(root: &Path, relative: &Path) {
    USER_FILE_PRE_WRITE_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().take() {
            hook(root, relative);
        }
    });
}

pub(crate) fn materialize_user_files(
    artifact_dir: &Path,
    files: &[aiperf_core::model::report::run_export::UserFileSpecV2],
) -> Result<()> {
    use aiperf_core::fsio::artifact_file::{
        create_directory_at, open_directory_at_for_writes, open_directory_no_follow_for_writes,
        write_file_at,
    };

    if files.is_empty() {
        return Ok(());
    }
    let root_path = artifact_dir
        .canonicalize()
        .with_context(|| format!("canonicalizing artifact root {}", artifact_dir.display()))?;
    let root = open_directory_no_follow_for_writes(&root_path)
        .with_context(|| format!("opening artifact root {}", root_path.display()))?;
    for file in files {
        let relative = Path::new(&file.path);
        ensure!(
            file.path.split(std::path::is_separator).next_back() != Some("."),
            "user file path {:?} must not end in a lexical current-directory component",
            file.path
        );
        ensure!(
            relative
                .components()
                .all(|component| matches!(component, Component::Normal(_))),
            "user file path {:?} must contain only normal relative components",
            file.path
        );
        ensure!(
            !file
                .path
                .chars()
                .next_back()
                .is_some_and(std::path::is_separator),
            "user file path {:?} must name a file, not a directory",
            file.path
        );
        let parent = relative.parent().unwrap_or_else(|| Path::new(""));
        let mut safe_parent = root
            .try_clone()
            .with_context(|| format!("retaining artifact root for user file {:?}", file.path))?;
        for component in parent.components() {
            let Component::Normal(component) = component else {
                anyhow::bail!("user file path {:?} has a non-normal component", file.path);
            };
            let component = component
                .to_str()
                .context("user file components must remain valid UTF-8")?;
            safe_parent = match open_directory_at_for_writes(&safe_parent, component) {
                Ok(directory) => Ok(directory),
                Err(error)
                    if error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
                {
                    create_directory_at(&safe_parent, component)
                }
                Err(error) => Err(error),
            }
            .with_context(|| {
                format!(
                    "opening parent {component:?} for user file {:?} without following symlinks",
                    file.path
                )
            })?;
        }
        let name = relative
            .file_name()
            .and_then(|name| name.to_str())
            .context("user file path must name a UTF-8 file")?;
        #[cfg(test)]
        run_user_file_pre_write_hook(&root_path, relative);
        write_file_at(&safe_parent, name, file.content.as_bytes()).with_context(|| {
            format!(
                "writing user file {:?} without following symlinks",
                file.path
            )
        })?;
    }
    Ok(())
}

pub(crate) struct PreparedAccuracy {
    pub(crate) evaluator: Box<dyn AccuracyEvaluator>,
    pub(crate) loaded: EvaluatorLoadResult,
    pub(crate) dataset: AccuracyDataset,
    pub(crate) processor: Rc<AccuracyRecordProcessor>,
    pub(crate) tokenizer: Arc<dyn TextTokenizer>,
    pub(crate) verbose: bool,
}

/// Resolve the run's SigV4 credential chains eagerly, before any request —
/// readiness probes included — is dispatched.
///
/// The oracle resolves AWS credentials at signer initialization
/// (`SigV4RequestSigner._init_credentials`), so a run whose credentials cannot resolve fails
/// at startup with the oracle diagnostic instead of dispatching requests that
/// each fail signing. Signing intent is authored-only: every
/// signing profile — explicit `auth_type = "sigv4"`, including the SageMaker
/// transport's derived default — carries it on the typed endpoint config, so
/// scanning `auth_type` covers every chain the run can use.
async fn preflight_sigv4_signing(request: &NativeWorkloadPlan) -> Result<()> {
    let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &request.endpoint;
    preflight_sigv4_profiles(profiles).await
}

/// Resolve every SigV4 credential chain the prepared profiles sign with.
///
/// Shared by the ordinary execution path and the overlapped readiness probe:
/// the probe signs its requests too, so credentials must resolve before the
/// first probe attempt. Without that, a missing-credential run would surface a
/// readiness timeout instead of the oracle's startup diagnostic.
pub(crate) async fn preflight_sigv4_profiles(
    profiles: &[aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2],
) -> Result<()> {
    // Distinct chains to resolve: the profile name selects the chain, so
    // deduplicate on it.
    let mut chains = std::collections::BTreeSet::new();
    for profile in profiles {
        if profile.config.auth_type
            == Some(aiperf_core::model::exchange::endpoint::EndpointAuthType::Sigv4)
        {
            chains.insert(profile.config.aws_profile.clone());
        }
    }
    for chain in chains {
        aiperf_core::transport_http_wire::transport::http_transport::preflight_sigv4_credentials(
            chain.as_deref(),
        )
        .await
        .map_err(|error| anyhow!(error.to_string()))?;
    }
    Ok(())
}

async fn prepare_and_execute_native(
    mut request: NativeWorkloadPlan,
    execution: PreparedNativeExecution<'_>,
    transaction: &mut dyn crate::runtime::registry::PreparedRunTransaction,
    report_facts: ReportPairRunFacts,
    run_metadata: BTreeMap<String, String>,
    mut resolved_sessions: std::collections::BTreeMap<usize, u64>,
) -> Result<crate::runtime::registry::PreparedRunReceipt> {
    let PreparedNativeExecution {
        clock,
        real_clock_anchor,
        transport_factory,
        graph_placement,
        trace_driver,
        endpoint_control_http,
        registry,
        sidecar_factory,
        docker_preflight_runtime_factory,
        readiness,
        cancellation,
        live_publisher,
        results_root,
    } = execution;
    if request.dataset.is_graph() {
        validate_graph_request(&request)?;
        // Readiness can issue inference requests on any prepared profile, not
        // just the profile selected by a graph node. Admit all bindings first.
        let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
            &request.endpoint;
        for profile in profiles.iter() {
            let transport = request
                .transport
                .as_ref()
                .ok_or_else(|| anyhow!("graph execution plan is missing its transport binding"))?;
            let factory = registry.endpoints().resolve_factory(&profile.endpoint_id)?;
            crate::graph::execution::validate_graph_http_endpoint_binding(
                &profile.profile_id,
                factory.as_ref(),
                transport.graph_transport_label(),
            )?;
        }
        if let NativeDatasetPlan::Graph(graph) = &request.dataset {
            for program in &graph.input.programs {
                trace_driver
                    .capabilities(&program.driver)
                    .map_err(|error| anyhow!(error.to_string()))?;
            }
            // Docker-backed replay environments are selected and sealed into
            // graph during input preparation. Preflight them before
            // endpoint readiness, which may itself issue traffic, rather than
            // waiting for the first trace-open in a graph worker.
            let docker_runtime = docker_preflight_runtime_factory.build(clock.clone());
            crate::runtime::application::preflight_recorded_agent_graph_environments(
                docker_runtime.as_ref(),
                graph.input.programs.iter(),
            )
            .await
            .context("preflighting direct recorded-agent Docker environments")?;
        }
    }
    let mut accuracy = prepare_static_accuracy(&request).await?;
    let evaluator_view = accuracy.as_ref().map(|accuracy| {
        aiperf_workloads::dataset::ResidentDatasetView::full(accuracy.dataset.dataset().clone())
    });
    if let Some(evaluator_view) = evaluator_view.as_ref() {
        // The evaluator owns the static-accuracy resident view. Normalize before
        // worker slicing so independent workers partition one full pass rather
        // than each resolving `all` against the whole evaluator corpus.
        if let Err(error) = normalize_full_pass_targets(
            evaluator_view,
            &mut request.phases,
            request.dispatch_mode == DispatchMode::Centralized,
        ) {
            return finish_accuracy_lifecycle(Err(error), accuracy.as_mut()).await;
        }
        resolved_sessions =
            aiperf_core::model::report::export_config::resolved_sessions_from_phases(
                &request.phases,
                &request.authored_phase_indices,
            );
        aiperf_core::model::report::export_config::apply_resolved_sessions(
            &mut request.export,
            &resolved_sessions,
        );
    }
    if let Some(accuracy) = accuracy.as_ref() {
        let worker_groups = ModuloWorkerGroupPartition::from_env()
            .map(|partition| partition.worker_group_count())
            .unwrap_or(1)
            .max(1) as usize;
        // A member's grading pool caps at its per-group problem share; the same
        // reduction binds the credit-lane width contract
        // (`effective_credit_width`).
        request.workers = aiperf_workloads::input::execution_input::cap_width_for_accuracy(
            request.workers as u64,
            Some(accuracy.dataset.len() as u64),
            worker_groups as u64,
        ) as usize;
    }
    let mut sidecars = match sidecar_factory
        .prepare(&request, clock.clone(), real_clock_anchor, registry)
        .await
    {
        Ok(sidecars) => sidecars,
        Err(error) => {
            return finish_accuracy_lifecycle(
                Err(error.context("preparing native sidecar resources")),
                accuracy.as_mut(),
            )
            .await;
        }
    };
    sidecars.results_root = results_root;
    if let Err(error) = crate::capture::accuracy::validate_accuracy_export_clock(
        accuracy
            .as_ref()
            .map(|accuracy| accuracy.evaluator.as_ref()),
        sidecars.clock.is_virtual(),
        sidecars.run_utc_anchor.as_ref(),
    ) {
        sidecars.shutdown_run_resources().await;
        return finish_accuracy_lifecycle(Err(error), accuracy.as_mut()).await;
    }
    if let Err(error) = attach_server_profiler_hook(
        &request,
        &mut sidecars,
        clock.clone(),
        endpoint_control_http.as_ref(),
    ) {
        sidecars.shutdown_run_resources().await;
        return finish_accuracy_lifecycle(
            Err(error.context("preparing endpoint-local server profiler hook")),
            accuracy.as_mut(),
        )
        .await;
    }
    #[cfg(feature = "grpc")]
    if request
        .transport
        .as_ref()
        .is_some_and(|execution| execution.graph_transport_label() == "grpc")
    {
        let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
            &request.endpoint;
        let models = request
            .models
            .items
            .iter()
            .map(|model| model.name.clone())
            .collect::<Vec<_>>();
        if let Err(error) = crate::request::vllm_control::preflight_vllm_control_profiles(
            profiles,
            registry.endpoints(),
            &models,
            sidecars.clock.clone(),
            cancellation.clone(),
        )
        .await
        {
            sidecars.shutdown_run_resources().await;
            return finish_accuracy_lifecycle(
                Err(error.context("waiting for native vLLM control preflight")),
                accuracy.as_mut(),
            )
            .await;
        }
    }
    // Resolve SigV4 credentials before readiness: the probes sign too, so
    // without this a missing-credential run would surface a readiness failure
    // instead of the oracle's startup diagnostic — and with readiness disabled
    // it would "complete" with every request failed at signing.
    if let Err(error) = preflight_sigv4_signing(&request).await {
        sidecars.shutdown_run_resources().await;
        return finish_accuracy_lifecycle(
            Err(error.context("resolving AWS credentials for request signing")),
            accuracy.as_mut(),
        )
        .await;
    }
    if let Some((readiness, transport_factory)) = readiness
        && !readiness.is_empty()
    {
        let clock = sidecars.clock.clone();
        let transport = transport_factory.build(clock.clone());
        if let Err(error) = readiness.wait(clock, transport, cancellation.clone()).await {
            sidecars.shutdown_run_resources().await;
            return finish_accuracy_lifecycle(
                Err(error.context("waiting for endpoint readiness")),
                accuracy.as_mut(),
            )
            .await;
        }
    }
    if cancellation
        .as_ref()
        .is_some_and(aiperf_core::clock::cancellation::RunCancellation::is_cancelled)
    {
        sidecars.shutdown_run_resources().await;
        return finish_accuracy_lifecycle(
            Err(anyhow::Error::new(
                aiperf_core::clock::cancellation::RunCancellationError(
                    "native execution cancelled while waiting for endpoint readiness",
                ),
            )),
            accuracy.as_mut(),
        )
        .await;
    }
    let is_local_system = ModuloWorkerGroupPartition::from_env().is_none();
    let output_worker = match crate::kernel::output_worker::OutputWorker::start_for_clock(
        sidecars.clock.is_virtual(),
    ) {
        Ok(worker) => worker,
        Err(error) => {
            sidecars.shutdown_run_resources().await;
            return finish_accuracy_lifecycle(Err(error.into()), accuracy.as_mut()).await;
        }
    };
    sidecars.output_worker = Some(output_worker.handle());
    let cancellation =
        cancellation.unwrap_or_else(aiperf_core::clock::cancellation::RunCancellation::new);
    let result = output_supervisor::execute(
        output_worker,
        cancellation.clone(),
        sidecars.clock.clone(),
        // Bound supervisor frame size independently of the largest execution
        // arm (graph, scheduled, or replay); this allocation is once per run.
        Box::pin(execute_native(
            request,
            accuracy.as_mut(),
            &mut sidecars,
            NativeExecutionDispatch {
                transport_factory,
                graph_placement,
                trace_driver,
                registry,
                cancellation: Some(cancellation),
                live_publisher,
            },
        )),
    )
    .await;
    sidecars.output_worker = None;
    let result = finish_native_shard_cleanup(result, &mut sidecars.shard_artifacts);
    let report = finish_accuracy_lifecycle(result, accuracy.as_mut()).await;
    let has_report = report.is_ok();
    let receipt = match report {
        Ok(NativeExecutionOutcome {
            report: native_report,
            deferred_execution_failure,
            graph_sessions_started,
            recorded_replay_complete,
        }) => {
            let mut report_facts = report_facts;
            if let Some(graph) = report_facts.graph.as_mut() {
                graph.worker_count = native_report
                    .run
                    .executed_workers
                    .context("native graph report is missing prepared placement width")?;
                if graph.input_format == GENERATED_AGENT_FORMAT {
                    graph.sessions_started = graph_sessions_started;
                }
            }
            sidecars.force_seal_live_streaming();
            let failure = deferred_execution_failure.clone();
            let committed = transaction
                .commit_authoritative(crate::kernel::prepared_run::PreparedRunOutcome {
                    native_report,
                    resolved_sessions,
                    report_facts,
                    recorded_replay_complete,
                    run_metadata,
                    report_commit: None,
                    deferred_execution_failure,
                })
                .map_err(|error| match &failure {
                    Some(failure) => failure.with_secondary(error),
                    None => error,
                });
            match committed {
                Ok(committed) => {
                    sidecars.release_live_streaming_after_report_commit().await;
                    // The oracle records a budget-tripped server-metrics
                    // collection as a run-level exit error. The receipt is the
                    // only carrier the coordinator terminal reads, so stamp it
                    // here where the run's server-metrics state is in scope.
                    let server_metrics_collection_stopped =
                        sidecars.server_metrics.as_ref().is_some_and(
                            crate::capture::server_metrics::ServerMetricsRun::collection_stopped,
                        );
                    transaction
                        .finish(committed)
                        .map(|mut receipt| {
                            receipt.server_metrics_collection_stopped =
                                server_metrics_collection_stopped;
                            receipt
                        })
                        .map_err(|error| match &failure {
                            Some(failure) => failure.with_secondary(error),
                            None => error,
                        })
                }
                Err(error) => Err(error),
            }
        }
        Err(error) => Err(error),
    };
    if is_local_system && has_report {
        use aiperf_core::model::report::oracle_log::system::AllResultsReceived;
        use aiperf_core::model::report::oracle_log::system::SystemStage;
        use aiperf_core::model::report::oracle_log::system::SystemStateChanged;
        aiperf_core::oracle_log!(SystemStateChanged {
            previous: SystemStage::Processing,
            current: SystemStage::Stopping,
        });
        aiperf_core::oracle_log!(AllResultsReceived);
    }
    sidecars.shutdown_run_resources().await;
    if is_local_system && has_report {
        use aiperf_core::model::report::oracle_log::system::SystemStage;
        use aiperf_core::model::report::oracle_log::system::SystemStateChanged;
        aiperf_core::oracle_log!(SystemStateChanged {
            previous: SystemStage::Stopping,
            current: SystemStage::Shutdown,
        });
    }
    receipt
}

fn attach_server_profiler_hook(
    request: &NativeWorkloadPlan,
    sidecars: &mut PreparedNativeSidecarResources,
    clock: Rc<dyn Clock>,
    endpoint_control_http: &dyn crate::endpoint_control::EndpointControlHttpProviderFactory,
) -> Result<()> {
    let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &request.endpoint;
    let profile = default_prepared_endpoint_profile(profiles)?;
    if profile.config.server_profiler.is_none() {
        return Ok(());
    }
    let provider = endpoint_control_http.prepare(
        clock.clone(),
        crate::endpoint_control::EndpointControlClientPolicy::default(),
    );
    let hooks = crate::capture::control_hooks::prepare_endpoint_control_hooks(
        clock,
        provider.as_ref(),
        profile,
    )?;
    sidecars.server_profiler = hooks
        .server_profiler
        .map(|hook| Rc::new(crate::capture::control_hooks::ServerProfilerCoordinator::new(hook)));
    Ok(())
}

/// Test-only capture of the production execution anchor.
///
/// Records the monotonic instant of the `RealClockAnchor` actually created by
/// execution and the instant of the anchor actually consumed by
/// `announce_runtime_configured`, so a test can assert they are the same anchor
/// and that it was captured after the readiness probe finished. Not public, not
/// serialized, and not part of any wire contract.
#[cfg(test)]
pub(crate) mod execution_anchor_capture {
    use std::cell::RefCell;
    use std::time::Instant;

    /// The most recent instant and how many times it was recorded.
    ///
    /// A count, not a presence flag: a driver asserts exactly one capture at
    /// each site so an empty or defaulted capture cannot pass vacuously.
    #[derive(Default)]
    struct Recorded {
        last: Option<Instant>,
        count: usize,
    }

    impl Recorded {
        fn record(&mut self, instant: Instant) {
            self.count += 1;
            self.last = Some(instant);
        }

        fn clear(&mut self) {
            *self = Self::default();
        }
    }

    thread_local! {
        static CREATED: RefCell<Recorded> = RefCell::new(Recorded::default());
        static CONSUMED: RefCell<Recorded> = RefCell::new(Recorded::default());
    }

    /// Record the instant execution captured its anchor.
    pub(crate) fn record_created(instant: Instant) {
        CREATED.with(|slot| slot.borrow_mut().record(instant));
    }

    /// Record the instant the configured announcement consumed its anchor.
    pub(crate) fn record_consumed(instant: Instant) {
        CONSUMED.with(|slot| slot.borrow_mut().record(instant));
    }

    /// The anchor execution created, if execution ran on this thread.
    pub(crate) fn created() -> Option<Instant> {
        CREATED.with(|slot| slot.borrow().last)
    }

    /// The anchor the configured announcement consumed, if it ran here.
    pub(crate) fn consumed() -> Option<Instant> {
        CONSUMED.with(|slot| slot.borrow().last)
    }

    /// How many anchors production execution captured on this thread.
    pub(crate) fn created_count() -> usize {
        CREATED.with(|slot| slot.borrow().count)
    }

    /// How many anchors the configured announcement consumed on this thread.
    pub(crate) fn consumed_count() -> usize {
        CONSUMED.with(|slot| slot.borrow().count)
    }

    /// Clear both slots so one test cannot observe another's values.
    pub(crate) fn reset() {
        CREATED.with(|slot| slot.borrow_mut().clear());
        CONSUMED.with(|slot| slot.borrow_mut().clear());
    }
}

/// Runtime configuration completes only after the response tokenizer is ready.
pub(super) fn announce_runtime_configured(anchor: RealClockAnchor) {
    #[cfg(test)]
    execution_anchor_capture::record_consumed(anchor.instant());
    if ModuloWorkerGroupPartition::from_env().is_none() {
        use aiperf_core::model::report::oracle_log::system::NativeResourcesConfigured;
        use aiperf_core::model::report::oracle_log::system::SystemConfigured;
        use aiperf_core::model::report::oracle_log::system::SystemStage;
        use aiperf_core::model::report::oracle_log::system::SystemStateChanged;
        aiperf_core::oracle_log!(NativeResourcesConfigured {
            seconds: anchor.now_ns().max(0) as f64 / 1_000_000_000.0,
        });
        aiperf_core::oracle_log!(SystemStateChanged {
            previous: SystemStage::Configuring,
            current: SystemStage::Ready,
        });
        aiperf_core::oracle_log!(SystemConfigured);
    }
}

/// Native report plus the execution disposition preserved through final export.
pub(crate) struct NativeExecutionOutcome {
    report: NativeReport,
    deferred_execution_failure: Option<crate::kernel::prepared_run::DeferredExecutionFailure>,
    /// Sessions whose first profiling request was sent, from the graph arm's
    /// agent-fact tally; `None` for every non-graph arm. Reported only for the
    /// `generated_agent` source.
    graph_sessions_started: Option<u64>,
    /// Terminal recorded-replay completeness, when this is a recorded run.
    recorded_replay_complete: Option<bool>,
}

impl From<NativeReport> for NativeExecutionOutcome {
    fn from(report: NativeReport) -> Self {
        Self {
            report,
            deferred_execution_failure: None,
            graph_sessions_started: None,
            recorded_replay_complete: None,
        }
    }
}

/// The graph input format whose report carries `sessions_started`.
const GENERATED_AGENT_FORMAT: &str = "generated_agent";

async fn execute_native(
    request: NativeWorkloadPlan,
    accuracy: Option<&mut PreparedAccuracy>,
    sidecars: &mut PreparedNativeSidecarResources,
    dispatch: NativeExecutionDispatch<'_>,
) -> Result<NativeExecutionOutcome> {
    let NativeExecutionDispatch {
        transport_factory,
        graph_placement,
        trace_driver,
        registry,
        cancellation,
        live_publisher,
    } = dispatch;
    // One worker-group live session per process run, created here and shared
    // by both engine arms; outside a distributed worker-group launch the env
    // helper answers `None` and no session exists. Every engine arm creates
    // it, graph included: creating it offers the group's registration snapshot
    // (revision 0), which is the live coverage the controller's progress-stall
    // watchdog and run-level publication wait for. It is created here, before
    // either arm binds its controller credit lane, so a controller-owned run's
    // coverage never depends on a first credit. The graph arm's
    // retained-memory census bridge keeps its own live-channel and wall-clock
    // gate where it is built.
    let worker_group_live_sink =
        crate::capture::execute::worker_group_live::worker_group_live_sink_from_env(
            registry.distributed_hooks().as_deref(),
            &request.benchmark_id,
        )?;
    // Phase observers may finish or drop inside either arm. Their final
    // measurement snapshot must remain live while artifacts are uploaded.
    let _live_delivery =
        crate::capture::execute::worker_group_live::WorkerGroupLiveDeliveryGuard::new(
            worker_group_live_sink.clone(),
        );
    if request.dataset.is_graph() {
        ensure!(
            accuracy.is_none(),
            "graph execution received prepared static-accuracy state"
        );
        // Graph callbacks share one coordinator-owned live fan-out for real
        // records and lifecycle observations, independently of the retained-
        // memory inventory bridge and its worker-group census publication.
        return execute_graph_native(
            request,
            sidecars,
            graph_placement,
            trace_driver,
            registry,
            cancellation,
            NativeLiveChannels {
                live_publisher,
                worker_group_live_sink,
            },
        )
        .await;
    }
    execute_scheduled_native(
        request,
        accuracy,
        sidecars,
        transport_factory,
        registry,
        cancellation,
        live_publisher,
        worker_group_live_sink,
    )
    .await
    .map(NativeExecutionOutcome::from)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_scheduled_native(
    request: NativeWorkloadPlan,
    accuracy: Option<&mut PreparedAccuracy>,
    sidecars: &mut PreparedNativeSidecarResources,
    transport_factory: Arc<dyn RequestExecutorFactory>,
    registry: &AIPerfRegistry,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    worker_group_live_sink: Option<
        Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
    >,
) -> Result<NativeReport> {
    // This run-scoped future owns the scheduled setup/report state. Keep it
    // out of every enclosing supervisor future and its debug poll frame.
    Box::pin(execute_native_inner(
        request,
        accuracy,
        sidecars,
        transport_factory,
        registry,
        cancellation,
        live_publisher,
        worker_group_live_sink,
    ))
    .await
}

pub(crate) fn validate_graph_request(request: &NativeWorkloadPlan) -> Result<()> {
    ensure!(
        request.models.items.len() == 1,
        "authored graph runs require exactly one configured default model; per-node model overrides remain supported"
    );
    ensure!(
        matches!(request.models.strategy, ModelSelectionStrategy::RoundRobin),
        "authored graph runs require round_robin model selection"
    );
    ensure!(
        request.dataset.is_graph(),
        "graph execution requires a direct graph input plan"
    );
    validate_graph_phases(&request.phases)?;
    // A fixed schedule floors every node at its absolute recorded start. Only
    // the formats whose recorded starts are absolute offsets from the run
    // origin (weka_trace, tracelab) or that preparation stamps from recorded
    // turn timestamps (dag_jsonl) can honour that; every other format's
    // executor anchors the same floor to the node's ready instant, silently
    // replaying the recorded timeline at the wrong times. Refuse rather than
    // run it wrong.
    if let NativeDatasetPlan::Graph(graph) = &request.dataset
        && request
            .phases
            .iter()
            .any(|phase| matches!(phase, PhaseSpec::FixedSchedule { .. }))
    {
        ensure!(
            graph.input.metadata.format != "dag_jsonl"
                || !spans_multiple_worker_groups(ModuloWorkerGroupPartition::from_env()),
            "{}",
            aiperf_core::config::validate::DAG_DISTRIBUTED_FIXED_SCHEDULE_REFUSAL
        );
        // The shared gate also refuses a dag_jsonl corpus its profiling fixed
        // schedule cannot replay (an untimed root, a delay-only turn, or a
        // recorded offset outside the graph clock) before dispatch.
        aiperf_workloads::graph::phase_runtime::admit_graph_fixed_schedule(
            &graph.input,
            &request.phases,
        )?;
    }
    Ok(())
}

/// Bind this graph worker group's end of the controller credit lane, or `None`
/// when this run drives its own trace partition.
///
/// Keyed on `centralized` AND a worker-group partition — the same pair
/// `compose_sidecars` uses on the scheduled path — and then on the hooks
/// themselves: `connect_credit_work_source` answers `None` for a process with no
/// controller address, so a single-process local `centralized` graph run keeps
/// the autonomous phase loop exactly. A process that *is* a controller child but
/// cannot bind the lane fails here rather than silently running a second,
/// uncoordinated schedule while the controller places credits nobody executes.
#[cfg(feature = "distributed")]
async fn connect_graph_credit_lane(
    request: &NativeWorkloadPlan,
    registry: &AIPerfRegistry,
) -> Result<Option<aiperf_workloads::graph::credit_work::ControllerGraphLane>> {
    if request.dispatch_mode != aiperf_core::config::model::DispatchMode::Centralized
        || ModuloWorkerGroupPartition::from_env().is_none()
    {
        return Ok(None);
    }
    let Some(hooks) = registry.distributed_hooks() else {
        return Ok(None);
    };
    // The graph placement executes traces across `request.workers` local
    // threads, which is the width this group reports as its dispatchable
    // capacity.
    let worker_slots = u32::try_from(request.workers.max(1)).unwrap_or(u32::MAX);
    let Some(lane) = hooks
        .connect_credit_work_source(worker_slots)
        .await
        .context("connecting this graph worker group's controller credit lane")?
    else {
        return Ok(None);
    };
    tracing::info!(
        worker_slots,
        "executing controller-issued graph credits instead of an autonomous trace partition"
    );
    Ok(Some(
        aiperf_workloads::graph::credit_work::ControllerGraphLane::new(lane),
    ))
}

/// Without the `distributed` feature no process can be a controller child, so a
/// graph run always drives its own trace partition.
#[cfg(not(feature = "distributed"))]
async fn connect_graph_credit_lane(
    _request: &NativeWorkloadPlan,
    _registry: &AIPerfRegistry,
) -> Result<Option<aiperf_workloads::graph::credit_work::ControllerGraphLane>> {
    Ok(None)
}

/// Live channels shared by the native engine arms: the protocol-v2 event
/// publisher inputs and this process's one worker-group live session.
pub(crate) struct NativeLiveChannels {
    /// The direct engine's live publisher inputs, when the run has a live
    /// event channel.
    pub(crate) live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    /// This process's one worker-group live session, created once by the
    /// caller and shared by both engine arms; `None` keeps census publication
    /// local-only.
    pub(crate) worker_group_live_sink:
        Option<Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>>,
}

fn prepared_graph_report_run_info(
    request: &NativeWorkloadPlan,
    allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation,
) -> Result<ReportRunInfo> {
    // A Hermès/EXO request-only replay runs on the graph runtime but keeps
    // its own reported mode.
    let is_request_replay = matches!(
        &request.dataset,
        NativeDatasetPlan::Graph(graph) if graph.input.is_request_replay()
    );
    Ok(ReportRunInfo {
        mode: Some(
            if is_request_replay {
                "request_replay"
            } else {
                "graph"
            }
            .into(),
        ),
        model: Some(request.models.items[0].name.clone()),
        requested_workers: Some(request.requested_workers),
        executed_workers: Some(
            usize::try_from(allocation.width())
                .context("prepared graph width exceeds this platform")?,
        ),
        worker_reduction_reasons: request
            .worker_reduction_reasons
            .iter()
            .map(|reason| reason.to_string())
            .collect(),
    })
}

type GraphLiveCallbackParts = (
    Option<aiperf_workloads::graph::phase_runtime::GraphRecordCallback>,
    Rc<dyn aiperf_workloads::timing::PhaseObserver>,
    Rc<RefCell<Option<anyhow::Error>>>,
);

fn graph_live_callbacks(
    live_sink: Option<Rc<dyn crate::capture::live_streaming::LiveResultsSink>>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherHandle>,
    worker_group_live: Option<
        Arc<crate::capture::execute::worker_group_live::WorkerGroupLiveObserver>,
    >,
    request_checkpoint: Option<crate::capture::execute::capture::RequestCheckpointCapture>,
    clock: Rc<dyn Clock>,
    origin_ns: i64,
) -> GraphLiveCallbackParts {
    let checkpoint_failure = Rc::new(RefCell::new(None));
    if live_sink.is_none()
        && live_publisher.is_none()
        && worker_group_live.is_none()
        && request_checkpoint.is_none()
    {
        return (
            None,
            Rc::new(aiperf_workloads::timing::NoopPhaseObserver),
            checkpoint_failure,
        );
    }
    // Graph workers deliver records and phase snapshots to this one coordinator;
    // no shard merger or separate worker-group heartbeat producer is introduced.
    let fanout = Rc::new(crate::capture::execute::live_fanout::LiveFanout::new(
        live_sink,
        None,
        None,
        live_publisher,
        None,
        // A distributed graph worker group reports its phase lifecycle and
        // record progress through the same worker-group observer as the
        // scheduled arm, so the controller sees live coverage and progress.
        worker_group_live,
        clock,
        origin_ns,
    ));
    let records = fanout.clone();
    let callback: aiperf_workloads::graph::phase_runtime::GraphRecordCallback = {
        let checkpoint_failure = checkpoint_failure.clone();
        Rc::new(move |record, execution_phase_index| {
            if let Some(checkpoint) = &request_checkpoint
                && checkpoint_failure.borrow().is_none()
                && let Err(error) = checkpoint.write(record)
            {
                *checkpoint_failure.borrow_mut() = Some(error);
            }
            let view = crate::capture::execute::live_fanout::RecordView {
                ingest: &record.ingest,
                execution_phase_index,
                output: Some(&record.output),
                raw: record.raw.as_ref(),
                dispatch_ordinal: None,
                uuid: record.uuid,
                x_correlation_id: &record.x_correlation_id,
            };
            // LiveFanout's only fallible consumer is its record lane, which is
            // absent above. Graph artifact ownership remains in the existing tail.
            #[expect(
                clippy::expect_used,
                reason = "invariant: LiveFanout fails only through its record lane, which graph live fan-out omits"
            )]
            records
                .on_record(&view)
                .expect("graph live fan-out has no fallible record-lane consumer");
        })
    };
    (Some(callback), fanout, checkpoint_failure)
}

pub(crate) async fn execute_graph_native(
    request: NativeWorkloadPlan,
    sidecars: &mut PreparedNativeSidecarResources,
    graph_placement: &dyn GraphPlacementFactory,
    trace_driver: Arc<dyn TraceProgramDriverFactory>,
    registry: &AIPerfRegistry,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_channels: NativeLiveChannels,
) -> Result<NativeExecutionOutcome> {
    // Keep direct callers behind the same pre-replay admission boundary.
    crate::kernel::worker_group_origin::ensure_shared_origin_compatible(
        sidecars.clock.is_virtual(),
    )?;
    #[cfg(feature = "distributed")]
    let planned_replay_traces = request.planned_replay_traces.clone();
    let graph = match &request.dataset {
        NativeDatasetPlan::Graph(graph) => graph,
        NativeDatasetPlan::PreparedLinear(_)
        | NativeDatasetPlan::StaticAccuracy(_)
        | NativeDatasetPlan::Agent(_) => {
            bail!("graph execution received a non-graph dataset plan")
        }
    };
    let graph_random_seed = graph.random_seed;
    let plan_fidelity_gate = graph.plan_fidelity_gate;
    let graph_default_output_tokens = graph.default_output_tokens;
    let bind_default_output_tokens = graph.bind_default_output_tokens;
    let allow_dataset_wrap = graph.allow_dataset_wrap;
    let cache_bust_enabled = graph.cache_bust_target.is_enabled();
    let t_star_window = graph.t_star_window;
    let ignore_trace_delays = graph.ignore_trace_delays;
    let system_idle_gap_cap_seconds = graph.system_idle_gap_cap_seconds;
    let mut metrics_config = metrics_config(
        &request.metrics,
        request.endpoint.use_server_token_count(),
        request
            .endpoint
            .run_capabilities(is_fixed_schedule(&request.phases), registry.endpoints())?,
        request.export.visibility,
        request.live_sweeps,
        // `workload_kind` routes any config carrying `cfg.accuracy` to
        // `StaticAccuracy` before graph/replay classification, so neither of
        // these entrypoints is reachable for an accuracy run.
        false,
    )?;
    metrics_config.prefer_server_output_token_count = graph.input.metadata.format
        == "agent_recording"
        && graph.input.programs.iter().any(|program| {
            program.replay.as_ref().is_some_and(|replay| {
                replay.comparability_annotations.get("request_wire_exact")
                    == Some(&serde_json::Value::Bool(false))
            })
        });
    let tokenizer = build_tokenizer(&request.tokenizer)?;
    // A duration-bounded `generated_agent` stream carries a plan-on-demand
    // recipe instead of lowered programs; the phase runtime installs the source
    // built from it, bound to this run's tokenizer.
    let lazy_source = graph
        .lazy_recipe
        .as_ref()
        .map(|recipe| recipe.source_factory(Arc::clone(&tokenizer), sidecars.results_root.clone()));
    announce_runtime_configured(sidecars.real_clock_anchor);
    // A request-only replay sends recorded histories verbatim with no
    // authored per-node count; its client ISL is counted from the sent body.
    let request_replay_log =
        request_replay_artifacts::RequestReplayArtifactLog::from_bundle(&graph.input)?;
    // `use_server_token_count` makes the client-tokenized input counts dead
    // weight: the observer always prefers server usage over them in that mode,
    // so installing the accounting would spend a full JSON parse and a
    // tokenizer pass on every request for a value nothing reads. Withholding it
    // lets the sink's existing `Option` guard skip the work outright.
    //
    // The decision is made per endpoint profile inside
    // `PreparedRunnerGraphEndpointRuntimeFactory::new`, not here: profiles are
    // independently configurable, so a run whose default profile reports server
    // counts can still carry a named profile that does not. A run-level gate
    // would silently strip that profile's client counts. Building the
    // accounting here unconditionally is cheap — it wraps an already-built
    // tokenizer — and the factory withholds it where it is dead weight.
    let token_accounting =
        if graph.input.metadata.format == "agent_recording" && request_replay_log.is_none() {
            // Recorded-agent lowerers attach per-node counts from the
            // reconstructed canonical message histories. Preserve those counts
            // rather than reducing provider-native messages to
            // endpoint-extracted text.
            RecordTokenAccounting::new(tokenizer, Arc::new(AuthoredInputTokenCounter))
        } else {
            record_token_accounting(tokenizer, request.tokenizer.apply_chat_template)
        };
    let mut input = graph.input.clone();
    ensure!(
        !input.programs.is_empty() || lazy_source.is_some(),
        "authored graph input contains no root traces after root limiting"
    );
    let checkpoint_path = request.artifact_dir.join("replay-checkpoint.json");
    let spans_worker_groups = spans_multiple_worker_groups(ModuloWorkerGroupPartition::from_env());
    if graph.replay_resume && spans_worker_groups {
        bail!(
            "recorded-agent resume requires one controller-owned worker group; worker groups > 1 is unsupported"
        );
    }
    // Each worker group writes bundles to its own local filesystem, and there
    // is no cross-group capture merge, so one final writer needs one group.
    if graph.playback_output.is_some() && spans_worker_groups {
        bail!(
            "recorded-agent playback output requires one worker group; worker groups > 1 is unsupported"
        );
    }
    let replay_checkpoint = prepare_recorded_replay_checkpoint(
        &input,
        graph.replay_resume,
        &checkpoint_path,
        rng_root_for_checkpoint(graph.random_seed.or(request.random_seed)),
        graph.cache_bust_target.replay_cache_isolation_mode(),
    )?
    .map(|checkpoint| Rc::new(RefCell::new(checkpoint)));
    let replay_run_identity = replay_checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.borrow().run.clone());
    if let Some(checkpoint) = replay_checkpoint.as_ref()
        && graph.replay_resume
    {
        let admitted = input.programs.len();
        let programs = input
            .programs
            .iter()
            .filter(|program| {
                let Some(replay) = program.replay.as_ref() else {
                    return true;
                };
                !checkpoint.borrow().should_skip(
                    &replay.identity,
                    replay.manifest_ordinal,
                    &replay.source_digest,
                    &replay.request_profile_identity,
                    replay.expected_llm_node_count,
                )
            })
            .cloned()
            .collect();
        input = Arc::new(aiperf_core::model::graph::input::GraphInputBundle {
            programs,
            segments: input.segments.clone(),
            metadata: input.metadata.clone(),
            concurrent_windows: None,
        });
        // The accepted join opens a new execution segment only when verified
        // prior work was actually skipped: then this invocation's artifacts
        // cover just the resumed remainder while the checkpoint covers every
        // segment, and comparison must mark the run resumed_segment rather
        // than present one segment's metrics beside whole-run denominators.
        // Persist the ordinal before any resumed work runs so even a crashed
        // segment records it. A resume that skipped nothing covers the whole
        // run. A completed resume prepares only a ready placement below and
        // keeps the prior checkpoint byte-identical.
        if !input.programs.is_empty() && input.programs.len() < admitted {
            checkpoint.borrow_mut().begin_resumed_segment();
            checkpoint
                .borrow()
                .write_atomic(&checkpoint_path)
                .map_err(|error| anyhow!("persisting recorded replay segment ordinal: {error}"))?;
        }
    }
    let primary_model = request.models.items[0].name.clone();
    let default_output_tokens = graph_default_output_tokens;
    let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
        configured_profiles,
    ) = &request.endpoint;
    let endpoints_configured = configured_profiles
        .iter()
        .flat_map(|profile| profile.config.urls.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let endpoint_runtime_factory: Arc<dyn GraphEndpointRuntimeFactory> = {
        let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
            &request.endpoint;
        let transport = request
            .transport
            .clone()
            .ok_or_else(|| anyhow!("graph execution plan is missing its transport binding"))?;
        Arc::new(PreparedRunnerGraphEndpointRuntimeFactory::new(
            registry.endpoints().clone(),
            profiles.clone(),
            Some(token_accounting),
            transport,
            content_server_media_base(&request)?,
            crate::graph::execution::GraphCaptureSwitches {
                raw_enabled: request.artifacts.raw_path.is_some(),
                trace_export: request.artifacts.trace,
            },
        )?)
    };
    let real_clock_anchor = sidecars.real_clock_anchor;
    let clock = sidecars.clock.clone();
    let start_ns = crate::kernel::worker_group_origin::run_origin_now_ns(&clock)?;
    let run_origin_utc_ns =
        crate::kernel::worker_group_origin::run_origin_utc_ns(sidecars.run_utc_anchor, start_ns);
    let rng_root = RngRoot::new(graph_random_seed.or(request.random_seed));
    let on_failure = OnFailure::graph_or_default(request.failure_policy);
    // Scenario-locked first-turn cache bust mints per-conversation markers only
    // when the run resolves a target.
    let cache_bust = graph.cache_bust_target.is_enabled().then(|| {
        aiperf_workloads::graph::cache_bust::GraphCacheBust {
            benchmark_id: request.benchmark_id.clone(),
            target: graph.cache_bust_target,
            prefix_hex_digits: aiperf_workloads::graph::cache_bust::GRAPH_CACHE_BUST_HEX_DIGITS,
            media_uuids: graph.cache_bust_media_uuids,
        }
    });
    let selected_outputs = sidecars.selected_outputs(
        &request,
        start_ns,
        metrics_config.clone(),
        aiperf_results::records::selected_outputs::FragmentPresence::Present,
    )?;
    // A lazily planned stream admits no lowered programs but is not a no-work
    // run: the phase runtime installs the plan-on-demand source instead.
    let has_lazy_source = lazy_source.is_some();
    let backends = OnlineGraphPhaseBackendFactory {
        placement: graph_placement,
        trace_driver,
        worker_count: request.workers,
        clock: clock.clone(),
        real_clock_anchor,
        run_origin_ns: start_ns,
        model: primary_model.clone(),
        default_max_tokens: default_output_tokens,
        bind_default_output_tokens,
        system_message: graph.system_prompt.as_deref().map(Arc::from),
        endpoint_runtime_factory,
        segments: input.segments.clone(),
        catalog: graph.catalog.clone(),
        replay_run_identity,
        metrics: metrics_config.clone(),
        raw_enabled: request.artifacts.raw_path.is_some(),
        on_failure,
        cache_bust,
        ignore_trace_delays,
        // Formats whose recorded starts are always absolute anchor every phase;
        // the recorded schedule (floors and the inert `--ignore-trace-delays`)
        // is derived per phase (`phase_recorded_schedule`).
        absolute_start_offsets: format_honours_absolute_start_offsets(&input.metadata.format),
        trace_format: input.metadata.format.clone(),
        system_idle_gap_cap_seconds,
        trace_idle_gap_cap_seconds: graph.trace_idle_gap_cap_seconds,
        playback_output: graph.playback_output.clone(),
        selected_outputs: selected_outputs
            .as_ref()
            .map(|capture| capture.worker_input()),
        lazy_source,
        loop_plan: graph.loop_plan.clone(),
        // The loop's synthesized WARMUP has no authored origin, so its
        // records carry no authored phase identity.
        authored_phase_indices: request.authored_phase_indices.clone(),
    };
    if input.programs.is_empty() && !has_lazy_source {
        // A completed resume still reports actual prepared placement width,
        // but admits no traces or phases and never advances its checkpoint.
        let prepared = match backends.prepare_no_work() {
            Ok(prepared) => prepared,
            Err(error) => {
                return Err(
                    crate::graph::phase_runtime::selected_outputs::drain_selected_setup_failure(
                        error,
                    )
                    .await,
                );
            }
        };
        let allocation = prepared.allocation;
        let selected_shards = prepared.selected_shards;
        drop(prepared.placement);
        if let Some(selected) = &selected_outputs {
            let receiver = selected_shards
                .context("selected outputs ready roster has no worker shard intake")?;
            let intake = vec![(allocation.width() as usize, receiver)];
            for shard in
                crate::graph::phase_runtime::selected_outputs::collect_selected_shards(intake)
                    .drain()
                    .await?
            {
                selected.absorb_shard(shard).await?;
            }
            selected.finish().await?;
        }
        let mut outcome = RunOutcome {
            run: prepared_graph_report_run_info(&request, allocation)?,
            ..RunOutcome::default()
        };
        outcome.summary.admitted_zero_traces = true;
        tracing::info!(
            "recorded replay resume: every recorded attempt already has a verified success; nothing to replay"
        );
        return Ok(NativeReport::from_outcome(
            &aiperf_core::model::metrics::accumulator::AccumulatorSummary::default(),
            &outcome,
        )
        .into());
    }
    // Telemetry sidecars are side-channel producers synchronized to phase
    // barriers, not to the workload, so the graph path attaches the same
    // phase-sidecar seam the scheduled path uses: server metrics run every
    // phase; GPU and network calibration run only during profiling.
    observe_server_metrics_cancellation(sidecars, cancellation.as_ref());
    let identities = phase_identities(&request.phases, &request.authored_phase_indices);
    let phase_sidecars = request
        .phases
        .iter()
        .enumerate()
        .map(|(phase_index, phase)| {
            compose_phase_sidecars(
                phase,
                &identities[phase_index],
                phase_index + 1 == request.phases.len(),
                sidecars,
                request.sidecars.server_metrics()?,
                cancellation.clone(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let terminal_callback = replay_checkpoint
        .as_ref()
        .filter(|_| ModuloWorkerGroupPartition::from_env().is_none())
        .map(|checkpoint| {
            recorded_replay_terminal_callback(&input, checkpoint.clone(), checkpoint_path.clone())
        })
        .transpose()?;
    create_run_artifacts(&request, false)?;
    sidecars.activate_telemetry_streaming(&request.artifact_dir)?;
    sidecars.activate_live_streaming().await;
    let live_publisher = live_channels.live_publisher.as_ref().map(|inputs| {
        crate::capture::execute::live_publisher::LivePublisherHandle::new(
            inputs.events.clone(),
            clock.clone(),
            sidecars.run_utc_anchor,
            request.live_stats_interval,
            request.benchmark_id.clone(),
            inputs.sequencer.clone(),
            metrics_config.clone(),
        )
    });
    // The worker-group live session was created once by the caller, before
    // this arm binds its credit lane; never construct a second one here.
    let worker_group_live = live_channels.worker_group_live_sink.clone().map(|sink| {
        crate::capture::execute::worker_group_live::WorkerGroupLiveObserver::new(
            sink,
            crate::capture::execute::live_presentation::LiveTimeline::new(sidecars.run_utc_anchor),
            metrics_config.run_capabilities,
        )
    });
    let (record_callback, phase_observer, checkpoint_failure) = graph_live_callbacks(
        sidecars.live_sink(),
        live_publisher,
        worker_group_live.clone(),
        sidecars.request_checkpoint_capture(&request, start_ns, metrics_config.clone())?,
        clock.clone(),
        start_ns,
    );
    // A request-only replay joins each record with its call's lowered facts as
    // the record terminates, so its artifacts survive every run outcome,
    // including a fail-fast abort that leaves no partial phase output.
    let request_replay_log = request_replay_log.map(|log| Rc::new(RefCell::new(log)));
    let record_callback = match (&request_replay_log, record_callback) {
        (Some(log), live) => {
            let log = Rc::clone(log);
            let callback: aiperf_workloads::graph::phase_runtime::GraphRecordCallback =
                Rc::new(move |record, execution_phase_index| {
                    log.borrow_mut().observe(record);
                    if let Some(live) = &live {
                        live(record, execution_phase_index);
                    }
                });
            Some(callback)
        }
        (None, live) => live,
    };
    // Retained-memory census publications ride the same protocol-v2 event
    // stream as every other live event. Virtual clocks and failed UTC-anchor
    // captures cannot establish wall time, so neither constructs a bridge.
    let memory_sink: Option<
        aiperf_workloads::scheduling::memory_inventory::MemoryInventoryPublication,
    > = if clock.is_virtual() {
        None
    } else {
        live_channels
                .live_publisher
                .as_ref()
                .zip(sidecars.run_utc_anchor)
                .map(|(inputs, run_utc_anchor)| {
                    aiperf_workloads::scheduling::memory_inventory::MemoryInventoryPublication {
                        sink: Rc::new(
                            crate::capture::execute::live_presentation::LiveMemoryInventoryBridge::new(
                                crate::capture::execute::live_presentation::LiveMemoryInventoryBridgeConfig {
                                    events: inputs.events.clone(),
                                    sequencer: inputs.sequencer.clone(),
                                    benchmark_id: request.benchmark_id.clone(),
                                    clock: clock.clone(),
                                    run_utc_anchor,
                                    artifact_dir: request.artifact_dir.clone(),
                                    // The session's validated native-parent anchor, or
                                    // `None`: the census then falls back to the current
                                    // process and publishes no owned-tree row.
                                    owned_tree: inputs.owned_tree,
                                    live_sink: live_channels.worker_group_live_sink.clone(),
                                },
                            ),
                        )
                            as Rc<dyn aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink>,
                        on_demand: inputs.memory_census_trigger.clone(),
                    }
                })
    };
    crate::phase::execute::content_lifecycle::await_content_server_publication(
        &request.sidecars,
        cancellation.as_ref(),
    )
    .await?;
    // The controller-owned-routing gate for graph runs, the exact analogue of
    // the one `compose_sidecars` applies on the scheduled path and keyed on the
    // same pair: `centralized` AND a controller child. A single-process local
    // `centralized` graph run has no controller address, so
    // `connect_credit_work_source` answers `None` and this path keeps the
    // autonomous phase loop it always had.
    let controller_lane = connect_graph_credit_lane(&request, registry).await?;
    let phased = run_graph_phases(
        &request.phases,
        &request.benchmark_id,
        &request.artifact_dir,
        input.as_ref(),
        clock.clone(),
        sidecars.run_utc_anchor,
        rng_root,
        allow_dataset_wrap,
        cache_bust_enabled,
        t_star_window,
        phase_sidecars,
        &backends,
        on_failure,
        terminal_callback,
        record_callback,
        phase_observer,
        cancellation.clone(),
        controller_lane,
        memory_sink,
    )
    .await;
    // A request-only replay writes its artifacts from every record that
    // terminated, whatever the run outcome; a write failure fails the run.
    let phased = match request_replay_log.as_ref().map(|log| {
        log.borrow().write(
            &aiperf_results::report::io::artifact::DirectoryArtifacts::new(&request.artifact_dir),
        )
    }) {
        Some(Err(error)) => match phased {
            Ok(_) => Err(error),
            Err(primary) => {
                tracing::error!(error = %error, "writing request-replay artifacts after a failed run");
                Err(primary)
            }
        },
        _ => phased,
    };
    // The terminal whole-group observation lets the best-effort live lane
    // converge before the terminal partition ships, on success and failure.
    if let Some(worker_group_live) = &worker_group_live {
        worker_group_live.finish(clock.now_ns().saturating_sub(start_ns));
    }
    let (phased, partial_failure) = take_local_graph_partial(
        phased,
        ModuloWorkerGroupPartition::from_env().is_some(),
        input
            .programs
            .iter()
            .all(aiperf_core::model::graph::model::GraphTraceProgram::is_static_graph_program),
    );
    let (deferred_execution_failure, failed_phase_index) = match partial_failure {
        Some(failure) => (Some(failure.cause), Some(failure.phase_index)),
        None => (None, None),
    };
    let mut phased =
        super::compose_sidecars::finalize_abort_sidecars(phased, &request, sidecars).await?;
    if let Some(selected) = &selected_outputs {
        for shard in phased.selected_outputs.drain(..) {
            selected.absorb_shard(shard).await?;
        }
    }
    let finalized = async {
        // Under `Abort` (the graph default) the fail-fast policy latches the run on
        // the first non-cancellation failure, so a surviving failed count is a bug —
        // except trial-local tool-environment failures, the recorded containment
        // outcome: the phase completes and reports both denominators.
        // Under `Continue` failed traces are an expected, recorded outcome — the run
        // succeeds and the records carry the failures, so the assertion must not fire.
        if on_failure.is_abort() && deferred_execution_failure.is_none() {
            let unexpected = phased
                .workload
                .traces
                .iter()
                .filter_map(|trace| trace.result.as_ref().err())
                .any(aiperf_workloads::graph::errors::TraceError::is_run_unexpected);
            ensure!(
                !unexpected,
                "graph phase runtime returned failed traces without failing execution"
            );
        }
        // Recorded-agent replay artifacts are controller-owned and strict. They must
        // finish before the generic best-effort exporter tail, so a malformed timing
        // result fails the run instead of silently publishing a partial scenario.
        let replay_paths = aiperf_workloads::graph::replay::ReplayArtifactPaths {
            tool_time_path: request
                .artifacts
                .graph_tool_time_path
                .as_ref()
                .map(|path| artifact_path(&request.artifact_dir, path, "graph_tool_time_path"))
                .transpose()?,
            trace_summary_path: request
                .artifacts
                .graph_trace_summary_path
                .as_ref()
                .map(|path| artifact_path(&request.artifact_dir, path, "graph_trace_summary_path"))
                .transpose()?,
            metrics_json_path: request
                .artifacts
                .graph_replay_metrics_path
                .as_ref()
                .map(|path| artifact_path(&request.artifact_dir, path, "graph_replay_metrics_path"))
                .transpose()?,
            metrics_csv_path: request
                .artifacts
                .graph_replay_metrics_csv_path
                .as_ref()
                .map(|path| {
                    artifact_path(&request.artifact_dir, path, "graph_replay_metrics_csv_path")
                })
                .transpose()?,
            backend_metadata_path: request
                .artifacts
                .graph_replay_backend_metadata_path
                .as_ref()
                .map(|path| {
                    artifact_path(
                        &request.artifact_dir,
                        path,
                        "graph_replay_backend_metadata_path",
                    )
                })
                .transpose()?,
        };
        // A distributed child ships the foldable supplement in its terminal partition. The
        // controller is the sole final-artifact owner; writing here would publish one
        // scratch shard per worker group and race the controller's merged report.
        let mut recorded_replay_complete = None;
        if ModuloWorkerGroupPartition::from_env().is_none() {
            // Only recorded-replay terminals are replay artifacts. A
            // static-graph program (`generated_agent` and other graph sources
            // that open no driver) also folds a terminal supplement, but only
            // to carry its prefix-cache block totals to the report; it is not
            // replay evidence and must not enter a replay artifact.
            let replay_traces = phased
                .supplement
                .traces
                .iter()
                .filter(|trace| trace.driver_kind == "recorded_replay")
                .map(|trace| {
                    aiperf_workloads::graph::replay::ReplayTraceSupplement::from_graph_terminal(
                        trace,
                        recorded_replay_terminal_reason(trace),
                    )
                })
                .collect::<Vec<_>>();
            aiperf_workloads::graph::replay::write_replay_artifacts(&replay_paths, &replay_traces)
                .map_err(|error| anyhow!("writing recorded replay artifacts: {error}"))?;
            if let Some(checkpoint) = replay_checkpoint.as_ref() {
                recorded_replay_complete = Some(finalize_recorded_replay_checkpoint(
                    &mut checkpoint.borrow_mut(),
                    &input,
                    &phased.supplement.traces,
                    &checkpoint_path,
                    request
                        .artifacts
                        .graph_replay_failures_path
                        .as_ref()
                        .map(|path| request.artifact_dir.join(path)),
                    request
                        .artifacts
                        .graph_replay_provenance_path
                        .as_ref()
                        .map(|path| request.artifact_dir.join(path)),
                    request.recorded_replay_provenance.as_ref(),
                    &crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
                        request.export.genai_perf.envelope.submission.as_ref(),
                        request.recorded_replay_provenance.as_ref(),
                    ),
                    graph.cache_bust_target.replay_cache_isolation_mode(),
                )?);
            }
        }
        let phase_stats = phased.phases;
        // Graph exact-fold bounds memory independently of record count by folding each
        // record immediately. Per-record artifacts stream through `RecordArtifactLane`;
        // only an explicitly disabled exact-fold retains full records.
        // Live sinks consume each terminal record from the graph event drain before
        // this fold-and-drop pass, so they do not require retained records.
        // The dry-run dataset analysis is a per-record consumer: it reads the FULL
        // retained record set (clean + errored) to build the length, timeline, and
        // prefix-cache sections, so requesting it forces retain mode on the graph
        // path (exact-fold would drop the clean records mid-run). The shared
        // `wants_per_record_artifacts` already disqualifies it; this local guard
        // states the graph path's own requirement rather than relying on that.
        let wants_dataset_analysis = request.artifacts.dataset_analysis_path.is_some();
        let graph_exact_fold = exact_fold_enabled_by_env()
            && !wants_dataset_analysis
            && exact_fold_eligible(ExactFoldInputs {
                sketch_mode: request.metrics.sketch,
                shardable: false,
                is_distributed: ModuloWorkerGroupPartition::from_env().is_some(),
                has_accuracy: false,
                wants_adaptive_record: false,
                live_demand: None,
                wants_per_record_artifacts: wants_per_record_artifacts(&request.artifacts),
            });
        // Sketch retention (bounded memory) also folds each record into the accumulator's
        // per-(phase,tag) t-digest and drops it: `metrics_config` already carries the
        // `MetricsStorageMode::Sketch` mode (from `metrics_config()` → the sketch storage
        // branch), so `accumulator.process_record` folds-and-clears the row automatically.
        // Like exact-fold, a sketch worker group ships its folded STORE (a t-digest store), which
        // the controller merges via `merge_store_partitions` (t-digest merge). Sketch cannot
        // emit per-record artifacts (validated up front at `request.metrics.sketch`), so it
        // never builds a record lane. It is independent of the exact-fold env switch — sketch
        // MUST ship a store (raw-record shipping would defeat its bounded memory and the
        // controller would rebuild an exact accumulator), so it is gated on the sketch flag
        // alone, not `exact_fold_enabled_by_env`.
        let graph_sketch = request.metrics.sketch;
        // The fold-and-drop + ship-store path covers BOTH exact-fold and sketch. Only the
        // retain path (`AIPERF_RUNTIME_EXACT_FOLD=0`, or a fold-ineligible plan such as
        // dataset analysis) keeps the full record `Vec` and runs the batch
        // `write_graph_artifacts` tail. `graph_exact_fold` alone still gates the streaming
        // record lane (sketch has no per-record artifacts to stream).
        let graph_fold = graph_exact_fold || graph_sketch;
        tracing::debug!(
            exact_fold = graph_exact_fold,
            folded = graph_fold,
            "graph record retention path selected"
        );

        // Streaming per-record artifact lane: on the exact-fold path the fold-drop
        // pass writes each completed record's row(s) here BEFORE dropping the record, so an
        // artifact-enabled graph run streams records/raw/CSV/Parquet/outputs to disk without
        // retaining the full `Vec`. Pointed at the run/worker group `artifact_dir` — the exact dir the
        // batch `write_graph_artifacts` targets, so cross-host shipping and same-host
        // concatenation consume the lane's files directly. `None` on the retain path
        // or when no per-record artifact is requested (a metrics-only run).
        let record_lane = if graph_exact_fold {
            RecordArtifactLane::new(
                request
                    .artifacts
                    .records_path
                    .as_ref()
                    .map(|path| -> Result<aiperf_results::records::RecordArtifact> {
                        Ok(aiperf_results::records::RecordArtifact {
                            path: artifact_path(&request.artifact_dir, path, "records_path")?,
                            wall_clock: sidecars.records_wall_clock(&request, start_ns)?,
                        })
                    })
                    .transpose()?,
                request
                    .artifacts
                    .raw_path
                    .as_ref()
                    .map(|path| -> Result<aiperf_results::records::RecordArtifact> {
                        Ok(aiperf_results::records::RecordArtifact {
                            path: artifact_path(&request.artifact_dir, path, "raw_path")?,
                            wall_clock: sidecars.records_wall_clock(&request, start_ns)?,
                        })
                    })
                    .transpose()?,
                request
                    .artifacts
                    .records_csv_path
                    .as_ref()
                    .map(|path| artifact_path(&request.artifact_dir, path, "records_csv_path"))
                    .transpose()?,
                request
                    .artifacts
                    .records_parquet_path
                    .as_ref()
                    .map(|path| -> Result<aiperf_results::records::RecordArtifact> {
                        Ok(aiperf_results::records::RecordArtifact {
                            path: artifact_path(
                                &request.artifact_dir,
                                path,
                                "records_parquet_path",
                            )?,
                            wall_clock: sidecars.records_wall_clock(&request, start_ns)?,
                        })
                    })
                    .transpose()?,
                if selected_outputs.is_some() {
                    None
                } else {
                    sidecars.outputs_artifact(&request, start_ns)?
                },
                request.artifacts.trace,
                aiperf_core::model::metrics::RecordMetricPolicy::of(&metrics_config),
                request.artifacts.profile_contract.unwrap_or_default(),
            )?
        } else {
            None
        };

        let gpu_telemetry = sidecars.gpu_telemetry.as_ref();
        let network_latency = sidecars.network_latency.as_ref();
        let server_metrics = sidecars.server_metrics.as_ref();
        let mut accumulator = MetricsAccumulator::with_config(metrics_config.clone());
        // The report accumulator processes each retained run record exactly once.
        accumulator.set_warns_osl_mismatch(true);

        // The fold-and-drop pass folds every record while computing profiling span,
        // successful endpoints, warmup presence, and full-run span. Exact-fold retains
        // errored and canceled records for report error details and drops clean records;
        // retained-record execution keeps the full vector for shipping and artifacts.
        let (captured, scan) = reduce_captured_records(phased.captured, graph_fold, |record| {
            // The streaming lane consumes the exact fold's own per-record
            // projection, so it must be requested from the fold rather than
            // rebuilt by a throwaway accumulator inside the lane. The retain
            // path has no lane and keeps the plain fold.
            let values = if graph_fold && record_lane.is_some() {
                accumulator.process_record_and_project_values(&record.ingest)
            } else {
                accumulator.process_record(&record.ingest);
                None
            };
            if graph_fold {
                // Stream every record's artifact row before the fold drops it. The lane
                // sees the full record set (clean + errored), so its files match the
                // batch writer's full-Vec output; only errored records are retained for
                // report error details. The accumulator has
                // already folded this record (exact columns or the sketch t-digest), so
                // dropping the clean ones bounds memory on both fold paths.
                if let Some(lane) = &record_lane {
                    lane.write_with_record_values(record, &metrics_config, values.as_ref())?;
                }
            }
            Ok(())
        })?;
        // The full-run span (across every phase) is the elapsed span the worker
        // group ships as `epoch_ns`, matching the retain path's records
        // min-start .. max-end derivation.
        // `run_start`/`run_end` are consumed only by the `distributed`-gated
        // worker-group partition ship below, so a lean `--no-default-features`
        // build binds them and never reads them. Same allowance the scheduled
        // path takes in `online_execution.rs` for its distributed-only bindings.
        #[cfg_attr(not(feature = "distributed"), allow(unused_variables))]
        let CapturedRecordScan {
            has_warmup,
            profiling_start,
            profiling_end,
            run_start,
            run_end,
            endpoints_successful: endpoints_successful_set,
        } = scan;
        // Flush the streaming lane now that every record has been written. A no-op
        // on the retain path (`record_lane` is `None`); the batch `write_graph_artifacts`
        // tail below handles that path instead.
        if let Some(lane) = &record_lane {
            lane.finish()?;
        }

        // A graph worker group ships its terminal partition to the controller. Absent the controller
        // address (the single-process path) this is inert. Two shapes, by mode:
        // - RETAIN: ship the full captured record `Vec` — each carries a LOCAL per-worker-group
        //   `request_index` — which the controller concatenation-merges (by worker_group_id) into the
        //   single authoritative report.
        // - FOLD (exact-fold, or sketch): the fold-and-drop pass folded every record
        //   into `accumulator` and dropped the clean ones (`captured` holds only the retained
        //   errored records), so there is no full record `Vec` — ship the folded STORE instead
        //   (exact columns, or the sketch t-digest store). The controller appends every worker group's
        //   store (`merge_store_partitions`) into the merged report. The counters are exact:
        //   `issued` is the accumulator's ingested count (which survives sketch's fold-and-clear
        //   — `record_count()` is 0 for a sketch store), `errored` the retained errored count,
        //   so `completed = issued - errored`.
        //
        // As on the scheduled path, the partition is SNAPSHOT here and SHIPPED once this
        // worker group's artifact files are written: the arriving partition is the controller's
        // same-host barrier for this worker group, and `accumulator` is mutated by
        // `summarize_run_metrics` below, so its store must be cloned before that runs.
        // The shipped store is unstamped: the controller stamps it with this worker group's
        // effective (possibly host-pooled) RTT, and `summarize_run_metrics` stamps the live
        // accumulator with the group's own RTT.
        let network_rtt = resolve_worker_group_network_rtt(network_latency);
        // Project the actual phase lifecycle snapshots up front: the terminal
        // partition snapshot below ships them as this member's lifecycle carrier,
        // and the per-phase artifact bundle and the summary window both consume
        // the same projection. `from_stats` carries the real start/requests-end
        // lifecycle bounds; an unstarted phase stays unknown and never becomes a
        // placeholder entry.
        let phase_facts: Vec<PhaseWindowFact> = phase_stats
            .iter()
            .map(crate::kernel::phase_window::PhaseWindowFact::from_stats)
            .map(|fact| fact.relative_to(start_ns))
            .collect();
        #[cfg(feature = "distributed")]
        let stream_server_metrics_history = registry
            .distributed_hooks()
            .is_none_or(|hooks| hooks.stream_server_metrics_history());
        #[cfg(feature = "distributed")]
        let mut worker_group_partition_ship = registry
            .distributed_hooks()
            .map(|hooks| hooks.records_shipper_from_env())
            .transpose()?
            .flatten()
            .map(
                |shipper| -> Result<(
                    _,
                    crate::kernel::distributed_hooks::WorkerGroupPartitionPayload,
                )> {
                    use crate::kernel::distributed_hooks::WorkerGroupPartitionPayload;
                    // No `capture`/wall clock is in scope on the graph path, so derive the run span
                    // from the records themselves: last observed end minus first observed start,
                    // matching the elapsed span the scheduled path passes.
                    let epoch_ns: i64 = run_end
                        .unwrap_or(0)
                        .saturating_sub(run_start.unwrap_or(0))
                        .max(0);
                    let gpu_wire_state = gpu_telemetry
                        .map(|gpu_telemetry| gpu_telemetry.wire_state(start_ns))
                        .transpose()?
                        .unwrap_or_default();
                    let server_metrics_wire_state = server_metrics
                        .map(|run| run.wire_state(stream_server_metrics_history))
                        .transpose()?
                        .unwrap_or_default();
                    let network_rtt_ns = network_rtt.as_ref().and_then(|rtt| rtt.rtt_ns);
                    let probe_rtt_summary = network_rtt
                        .as_ref()
                        .and_then(|rtt| rtt.probe_summary.clone());
                    let spans = crate::kernel::distributed_hooks::PartitionSpans {
                        run_span_utc_ns: crate::kernel::worker_group_origin::utc_span_ns(
                            run_origin_utc_ns,
                            profiling_start.zip(profiling_end),
                        ),
                        successful_run_span_utc_ns: crate::kernel::worker_group_origin::utc_span_ns(
                            run_origin_utc_ns,
                            accumulator.column_store().successful_record_span_ns(
                                &ExportContext::phase(MetricsPhase::Profiling),
                            ),
                        ),
                        // Graph worker groups ship no completed-window fact: the
                        // terminal lifecycle carrier below is the graph run's
                        // lifecycle authority, dated by the run origin even when
                        // no profiling window completed.
                        profiling_window: None,
                    };
                    let phase_lifecycle = terminal_phase_lifecycle_from_window_facts(
                        run_origin_utc_ns,
                        &phase_facts,
                        &request.phases,
                        false,
                    )?;
                    // A graph loop's primer-only WARMUP phase is synthesized by
                    // the lowering and has no authored origin; its controller
                    // re-keys phase artifacts through the admitted origin map,
                    // which must be a bijection on the authored phases. Every
                    // other graph program keeps the identity guard.
                    if request
                        .authored_phase_indices
                        .iter()
                        .any(Option::is_none)
                    {
                        aiperf_workloads::scheduling::phase_identity::validate_terminal_phase_origins(
                            &request.phases,
                            &request.authored_phase_indices,
                        )?;
                    } else {
                        aiperf_workloads::scheduling::phase_identity::validate_terminal_phase_identity(
                            &request.phases,
                            &request.authored_phase_indices,
                        )?;
                    }
                    // Group retained terminal records on either arm. Group equality
                    // applies only to the same begun-turn population; never-begun
                    // rejections can differ between retention modes.
                    let phase_errors =
                        aiperf_results::records::writers::terminal_phase_error_groups(&captured)?;
                    let payload = if graph_fold {
                        let counters =
                            crate::kernel::heartbeat_lane::counters_from_metrics(&accumulator);
                        WorkerGroupPartitionPayload::Store {
                            store: accumulator.column_store().clone(),
                            error_summary: accumulator.error_summary().clone(),
                            gpu_telemetry: gpu_wire_state,
                            server_metrics: server_metrics_wire_state,
                            counters,
                            epoch_ns,
                            graph_supplement: Some(phased.supplement.clone()),
                            graph_allocation: Some(phased.allocation),
                            expected_replay_traces: planned_replay_traces.clone(),
                            network_rtt_ns,
                            probe_rtt_summary,
                            spans,
                            media_counters: None,
                            phase_lifecycle: Some(phase_lifecycle),
                            phase_errors: Some(phase_errors),
                            media_distributions: None,
                            branch_stats: phased.branch_stats,
                        }
                    } else {
                        let records: Vec<RecordIngest> = captured
                            .iter()
                            .map(|record| record.ingest.clone())
                            .collect();
                        WorkerGroupPartitionPayload::Records {
                            records,
                            run_capabilities: metrics_config.run_capabilities,
                            gpu_telemetry: gpu_wire_state,
                            server_metrics: server_metrics_wire_state,
                            epoch_ns,
                            graph_supplement: Some(phased.supplement.clone()),
                            graph_allocation: Some(phased.allocation),
                            expected_replay_traces: planned_replay_traces.clone(),
                            network_rtt_ns,
                            probe_rtt_summary,
                            spans,
                            media_counters: None,
                            phase_lifecycle: Some(phase_lifecycle),
                            phase_errors: Some(phase_errors),
                            media_distributions: None,
                            branch_stats: phased.branch_stats,
                        }
                    };
                    Ok((shipper, payload))
                },
            )
            .transpose()?;
        // Write the per-phase artifact bundle BEFORE `summarize_run_metrics`
        // mutates the accumulator, mirroring the scheduled sidecar ordering
        // (compose_sidecars): a worker group's export failure must precede its
        // partition completion barrier; a local failure is deferred until
        // per-record and telemetry artifacts finish.
        let (phase_records, phase_export_error) = defer_local_phase_export_outcome(
            write_phase_summary_exports_with_records(
                &request,
                &accumulator,
                PhaseExportContext {
                    prefix_cache: None,
                    // The graph engine's branch tally is run-level only.
                    branch_stats: None,
                    captured: &captured,
                    windows: &phase_facts,
                    run_origin_utc_ns,
                    incomplete_phase: failed_phase_index.zip(
                        deferred_execution_failure
                            .as_ref()
                            .map(|failure| failure.message.as_str()),
                    ),
                },
                gpu_telemetry,
                server_metrics,
                metrics_config.slice_duration_ns,
            ),
            ModuloWorkerGroupPartition::from_env(),
        )?;
        let RunMetricsSummaries {
            mut profiling_metrics,
            profiling_server_summary,
            mut warmup,
            warmup_server_summary,
            steady_state,
        } = summarize_run_metrics(
            &mut accumulator,
            gpu_telemetry,
            network_rtt.as_ref(),
            server_metrics,
            &request,
            &metrics_config,
            has_warmup,
            start_ns,
            profiling_window(&phase_facts),
            warmup_window(&phase_facts),
            profiling_active_duration_ns(&phase_facts, &request.phases),
            warmup_active_duration_ns(&phase_facts, &request.phases),
        )?;
        // Inject the theoretical prefix-cache hit ratio from the AgentX block
        // totals. The supplement carries per-subphase loader-stamped counts —
        // including warmup calls, which the profiling-only measurement vec never
        // retains — so the profiling summary takes the profiling scope and a
        // warmup summary takes the warmup scope, mirroring the oracle's
        // phase-scoped export. No blocks across all calls produces no
        // emission, preserving the non-AgentX default.
        {
            use aiperf_core::model::metrics::MetricResult;
            use aiperf_core::model::report::metric_tag::MetricTagId;
            use aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator;
            let mut acc = TheoreticalPrefixCacheAccumulator::new();
            for trace in &phased.supplement.traces {
                if let Some(blocks) = &trace.prefix_cache_blocks {
                    if let Some(warmup) = blocks.warmup {
                        acc.merge_phase_totals("warmup", warmup.hit_blocks, warmup.total_blocks);
                    }
                    if let Some(profiling) = blocks.profiling {
                        acc.merge_phase_totals(
                            "profiling",
                            profiling.hit_blocks,
                            profiling.total_blocks,
                        );
                    }
                }
            }
            if let Some((hits, total)) = acc.block_counts(Some("profiling"))
                && let Some(result) =
                    MetricResult::ratio(MetricTagId::TheoreticalPrefixCacheHit, hits, total)
            {
                profiling_metrics.insert_result(result);
            }
            if let Some(warmup_metrics) = warmup.as_mut()
                && let Some((hits, total)) = acc.block_counts(Some("warmup"))
                && let Some(result) =
                    MetricResult::ratio(MetricTagId::TheoreticalPrefixCacheHit, hits, total)
            {
                warmup_metrics.insert_result(result);
            }
        }
        // Under either fold path `captured` holds only the retained errored records (the clean
        // ones were dropped mid-run). Exact-fold already STREAMED any requested per-record
        // artifact through `record_lane` (flushed above); sketch requests none (it is
        // metrics-only by validation). So the batch writers must NOT run on the fold path (they
        // would see only the errored subset). Only the retain path
        // (`AIPERF_RUNTIME_EXACT_FOLD=0` on a non-sketch run) writes them from the full Vec here.
        if !graph_fold {
            write_graph_artifacts(
                &request,
                &captured,
                &metrics_config,
                if selected_outputs.is_some() {
                    None
                } else {
                    sidecars.outputs_artifact(&request, start_ns)?
                },
                &sidecars.records_wall_clock(&request, start_ns)?,
            )?;
            // Dataset analysis reads the full retained record set. `wants_dataset_analysis`
            // forced the retain path above, so `captured` holds every clean + errored record.
            if let Some(relative) = &request.artifacts.dataset_analysis_path {
                let base = artifact_path(&request.artifact_dir, relative, "dataset_analysis_path")?;
                let analysis_request =
                    crate::capture::dataset_analysis_writer::DatasetAnalysisRequest {
                        path: base,
                        options: aiperf_core::model::metrics::analysis::AnalysisOptions {
                            block_size: request.artifacts.dataset_analysis_block_size.unwrap_or(16),
                            explicit_cache_blocks: request.artifacts.dataset_analysis_cache_blocks,
                            per_conversation: request.artifacts.dataset_analysis_per_conversation,
                        },
                    };
                crate::capture::dataset_analysis_writer::write_dataset_analysis(
                    &analysis_request,
                    &captured,
                    &input,
                )?;
            }
        }
        sidecars.finish_telemetry_streaming().await;
        let server_metrics_report = write_sidecar_records(
            gpu_telemetry,
            network_latency,
            server_metrics,
            sidecars.gpu_records_path.as_deref(),
            sidecars.network_latency_records_path.as_deref(),
            sidecars.server_metrics_jsonl_path.as_deref(),
            sidecars.server_metrics_parquet_wire_path.as_deref(),
            profiling_server_summary.as_ref(),
            warmup_server_summary.as_ref(),
        )?;
        // Final sidecar writes can latch a terminal storage/read failure. Attach
        // the authoritative post-write verdict before any graph partition ships.
        #[cfg(feature = "distributed")]
        if let Some((_, payload)) = worker_group_partition_ship.as_mut() {
            let wire = server_metrics
                .map(|run| run.wire_state(stream_server_metrics_history))
                .transpose()?
                .unwrap_or_default();
            payload.attach_server_metrics(wire);
        }

        if let Some(selected) = &selected_outputs {
            selected.finish().await?;
        }
        // A deferred local phase-export fault is fatal here: per-record artifacts,
        // including selected outputs, telemetry streaming and sidecar records are
        // complete, but report/summary assembly and partition release must not
        // proceed on a partial phase bundle.
        if let Some(error) = phase_export_error {
            return Err(error);
        }

        // The profiling span + successful-endpoint set were accumulated over the FULL record
        // set in the fold-and-drop pass (before any drop), so they are correct on both the
        // retain and exact-fold paths — unlike a scan over `captured`, which under exact-fold
        // holds only the retained errored subset. Date fields use the accumulator's retained
        // successful span, while duration keeps the full profiling interval.
        let start_time = profiling_start;
        let end_time = profiling_end;
        let endpoints_successful = endpoints_successful_set.into_iter().collect();
        // Owned before `finalize_media_metrics` takes `sidecars` mutably.
        let server_metrics_error_summary = server_metrics
            .map(ServerMetricsRun::error_summary)
            .unwrap_or_default();
        let gpu_status = gpu_telemetry.map(GpuTelemetryRun::status);
        let gpu_span_utc_ns = gpu_telemetry
            .map(|telemetry| telemetry.phase_span_utc_ns(sidecars.run_utc_anchor))
            .transpose()?
            .flatten();
        crate::phase::execute::content_lifecycle::report_content_server_drain(
            &request.sidecars,
            cancellation.as_ref(),
        )
        .await?;
        let media_summary = sidecars.finalize_media_metrics().await?;
        let media_counters = media_summary.as_ref().map(|summary| MediaFetchCounters {
            total_fetches: summary.total_fetches,
            completed_fetches: summary.completed_fetches,
            incomplete_fetches: summary.incomplete_fetches,
            unmatched: summary.unmatched,
            negative_ttmf: summary.negative_ttmf,
        });
        // Attach finalized observed media counters to the snapshotted payload before
        // the deferred ship; only the primary's wiring produces `Some`. These counters
        // do not imply complete membership after cancellation or excusal.
        #[cfg(feature = "distributed")]
        if let Some((_, payload)) = worker_group_partition_ship.as_mut() {
            payload.attach_media_counters(media_counters);
            payload.attach_media_distributions(
                media_summary
                    .as_ref()
                    .map(|summary| summary.distributions.clone()),
            );
        }
        let media_metrics = media_summary
            .map(|summary| summary.distributions.into_metrics())
            .unwrap_or_default();
        let mut summary = ReportSummary {
            start_time,
            end_time,
            duration_s: start_time
                .zip(end_time)
                .map(|(start, end)| end.saturating_sub(start) as f64 / 1_000_000_000.0),
            was_cancelled: phase_stats.iter().any(|phase| phase.was_cancelled),
            request_report_tail_throttled: false,
            endpoints_configured,
            endpoints_successful,
            server_metrics: server_metrics_report,
            server_metrics_error_summary,
            gpu_telemetry: gpu_status,
            gpu_telemetry_start_utc_ns: gpu_span_utc_ns.map(|(start, _)| start),
            gpu_telemetry_end_utc_ns: gpu_span_utc_ns.map(|(_, end)| end),
            run_origin_utc_ns,
            incomplete_reason: None,
            admitted_zero_traces: false,
            plan_fidelity_violation: None,
            // A graph run cannot enable `--end-conversation-on-truncation`: the
            // option is rejected for DAG datasets, so no graph phase can end a
            // conversation early and the counters stay absent.
            conversations_ended_on_truncation: None,
            turns_skipped_on_truncation: None,
        };
        date_local_profiling_summary(&mut summary, &accumulator);
        let outcome = RunOutcome {
            run: prepared_graph_report_run_info(&request, phased.allocation)?,
            summary,
            warmup,
            server_metrics: profiling_server_summary
                .as_ref()
                .map(|summary| summary.sidecar_metrics().clone())
                .unwrap_or_default(),
            warmup_server_metrics: warmup_server_summary
                .as_ref()
                .map(|summary| summary.sidecar_metrics().clone())
                .unwrap_or_default(),
            media_metrics,
            media_counters,
            // Group the retained terminal records exactly as the scheduled and
            // request-replay paths do. Under the fold path `captured` holds only the
            // retained errored/cancelled records; under the retain path it holds every
            // record, and `group_record_errors` filters to the profiling-phase summary
            // population either way. Without this the run-level `errors` array stays
            // empty, so a cancelled graph run reports `error_request_count = 1` with no
            // `RequestCancellationError` group — `classify_request_outcome` then sees
            // zero cancellations and returns `all_requests_failed`, turning a cancelled
            // run into `outcome: "failed"` / exit 1 instead of `cancelled` / exit 130.
            errors: group_record_errors(&captured),
            steady_state,
            branch_stats: phased.branch_stats,
            ..RunOutcome::default()
        };
        if let Some(error) = checkpoint_failure.borrow_mut().take() {
            tracing::warn!(%error, "request checkpoint stream failed; continuing canonical graph export");
        }
        sidecars.finish_request_checkpoint().await?;
        // Seal producers before potentially slow uploads without starting the
        // native OTLP final-delivery allowance.
        #[cfg(feature = "distributed")]
        if worker_group_partition_ship.is_some()
            && let Some(native_otel) = sidecars.native_otel.as_ref()
        {
            native_otel.seal_waiting_for_report_commit();
        }
        // Cross-host worker groups ship local per-record artifacts to the controller with
        // streaming zstd. Same-host and single-process runs need no upload.
        #[cfg(feature = "distributed")]
        let artifact_upload_barrier = if let Some(hooks) = registry.distributed_hooks() {
            let mut additional_relatives =
                sidecars.telemetry_artifact_relatives(&request.artifact_dir)?;
            additional_relatives
                .extend(sidecars.media_records_artifact_relative(&request.artifact_dir)?);
            // Query the barrier before shipping so the OTLP drain knows
            // whether it must wait for the report commit; the ship stays async
            // because the Velo host operations it performs are awaited.
            let has_barrier =
                hooks.has_artifact_upload_barrier(&request.artifacts, &additional_relatives)?;
            hooks
                .ship_artifacts_if_enabled(
                    &request.artifact_dir,
                    &request.artifacts,
                    &additional_relatives,
                )
                .await?;
            has_barrier
        } else {
            false
        };
        // Local files and remote DONE must precede terminal heartbeat,
        // partition and capture publication. The arriving partition is a
        // completion barrier; publication can stop controller transport driving.
        #[cfg(feature = "distributed")]
        let otel_drain = if let Some((shipper, payload)) = worker_group_partition_ship {
            if let Some(native_otel) = sidecars.native_otel.as_ref() {
                Some((
                    native_otel,
                    shipper.ship_waiting_for_report_commit(payload).await?,
                ))
            } else {
                shipper.ship(payload)?;
                None
            }
        } else {
            None
        };
        #[cfg(feature = "distributed")]
        if let Some(sink) = live_channels.worker_group_live_sink.as_ref() {
            sink.finish_delivery();
        }
        // Keep the explicit late-write/fault gate after terminal carriage.
        #[cfg(feature = "distributed")]
        if let Some(hooks) = registry.distributed_hooks() {
            hooks.wait_for_terminal_write_test_gate(&request.artifact_dir)?;
        }
        // Uploads must precede telemetry waiting: cancellation bounds the controller's
        // entire concat/export tail, not just its wait for OTLP receipts.
        #[cfg(feature = "distributed")]
        if let Some((native_otel, mut release)) = otel_drain {
            if release
                .await_report_commit(
                    std::time::Duration::from_secs(30),
                    artifact_upload_barrier,
                )
                .await?
            {
                native_otel.release_after_report_commit().await;
                release.acknowledge_drained().await?;
            } else {
                native_otel.abort().await;
            }
        }
        let phase_starts: Vec<Option<i64>> = request
            .phases
            .iter()
            .enumerate()
            .map(|(index, _)| {
                phase_stats
                    .iter()
                    .find(|stats| stats.phase_index == index)
                    .and_then(|stats| stats.start_ns)
            })
            .collect();
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &accumulator,
            request.scenario.as_deref(),
            &request.phases,
            &request.authored_phase_indices,
            &phase_starts,
            outcome.summary.was_cancelled,
        );
        let mut report = NativeReport::from_outcome(&profiling_metrics, &outcome);
        report.profile_metric_coverage = coverage;
        report.phase_records = phase_records;
        report.errors.extend(errors);
        let plan_fidelity = accumulator.plan_fidelity();
        Ok::<_, anyhow::Error>((report, plan_fidelity, recorded_replay_complete))
    }
    .await;
    let (mut report, plan_fidelity, recorded_replay_complete) = finalized.map_err(|error| {
        if let Some(selected) = &selected_outputs {
            selected.abort();
            tracing::debug!(
                publication_status = ?selected.publication_status(),
                publication_receipt = ?selected.publication_receipt(),
                "selected publication disposition after graph finalization failure"
            );
        }
        match &deferred_execution_failure {
            Some(failure) => failure.with_secondary(error),
            None => error,
        }
    })?;
    if let Some(failure) = &deferred_execution_failure {
        report.summary.incomplete_reason = Some(failure.message.clone());
    }
    // `--plan-fidelity-gate` is a request-outcome verdict, not an execution
    // failure: the coordinator turns it into the run's outcome failure after
    // the results are exported, so it does not mark the results incomplete.
    if plan_fidelity_gate {
        report.summary.plan_fidelity_violation = plan_fidelity.violation();
        if let Some(message) = &report.summary.plan_fidelity_violation {
            tracing::error!(%message, "plan-fidelity gate failed");
        }
    }
    Ok(NativeExecutionOutcome {
        report,
        deferred_execution_failure,
        graph_sessions_started: Some(plan_fidelity.sessions_started),
        recorded_replay_complete,
    })
}

struct LocalGraphExecutionFailure {
    cause: crate::kernel::prepared_run::DeferredExecutionFailure,
    phase_index: usize,
}

fn take_local_graph_partial(
    result: Result<crate::graph::phase_runtime::GraphPhaseRunOutput>,
    is_worker_group: bool,
    is_ordinary_graph: bool,
) -> (
    Result<crate::graph::phase_runtime::GraphPhaseRunOutput>,
    Option<LocalGraphExecutionFailure>,
) {
    match result {
        Err(error) if !is_worker_group && is_ordinary_graph => {
            match error
                .downcast::<crate::graph::phase_runtime::phase_ownership::GraphPhaseRunFailure>()
            {
                Ok(failure) => {
                    let cause =
                        crate::kernel::prepared_run::DeferredExecutionFailure::new(&failure.source);
                    (
                        Ok(*failure.partial),
                        Some(LocalGraphExecutionFailure {
                            cause,
                            phase_index: failure.phase_index,
                        }),
                    )
                }
                Err(error) => (Err(error), None),
            }
        }
        result => (result, None),
    }
}

fn rng_root_for_checkpoint(seed: Option<u64>) -> RngRoot {
    RngRoot::new(seed)
}

fn spans_multiple_worker_groups(partition: Option<ModuloWorkerGroupPartition>) -> bool {
    partition.is_some_and(|partition| partition.worker_group_count() > 1)
}

/// The run's declared topology facts for the checkpoint's resume identity:
/// the binding's hardware description (when the source declared one) and
/// the cache-isolation transform identity actually applied to the wire. A
/// resumed run with different facts never joins silently.
fn replay_topology_facts(
    input: &aiperf_core::model::graph::input::GraphInputBundle,
    cache_isolation_mode: &'static str,
) -> aiperf_workloads::graph::replay::ReplayTopologyFacts {
    let annotation = |key: &str| {
        input.programs.iter().find_map(|program| {
            program
                .replay
                .as_ref()
                .and_then(|replay| replay.comparability_annotations.get(key).cloned())
        })
    };
    let text = |key: &str| annotation(key).and_then(|value| value.as_str().map(str::to_owned));
    let count = |key: &str| annotation(key).and_then(|value| value.as_u64());
    aiperf_workloads::graph::replay::ReplayTopologyFacts {
        hardware: text("topology_hardware"),
        cache_isolation_mode: Some(cache_isolation_mode.to_owned()),
        endpoint_authority: text("topology_endpoint_authority"),
        docker_daemon: text("topology_docker_daemon"),
        docker_platform: text("topology_docker_platform"),
        host_cpus: count("topology_host_cpus"),
        host_memory_bytes: count("topology_host_memory_bytes"),
        concurrency: count("topology_concurrency").and_then(|value| u32::try_from(value).ok()),
    }
}

/// Restore a recorded-replay checkpoint, or create one for a new run whose
/// label suffix is minted from the OS CSPRNG.
fn prepare_recorded_replay_checkpoint(
    input: &Arc<aiperf_core::model::graph::input::GraphInputBundle>,
    resume: bool,
    path: &std::path::Path,
    rng_root: RngRoot,
    cache_isolation_mode: &'static str,
) -> Result<Option<ReplayCheckpoint>> {
    prepare_recorded_replay_checkpoint_with(
        input,
        resume,
        path,
        rng_root,
        cache_isolation_mode,
        &mut aiperf_core::rng::os_entropy::OsEntropy,
    )
}

/// [`prepare_recorded_replay_checkpoint`] drawing a new run's label suffix
/// from `entropy`, which production supplies as the OS CSPRNG.
///
/// A new run's label is `recorded-agent-replay:<first 12 manifest digest
/// digits>:<suffix>`, where the suffix is 128 bits from `entropy` spelled as 32
/// lowercase hexadecimal digits. The label is the destructive cleanup selector
/// (`aiperf.recorded-agent.run-label`) and keys the run's cache namespace, so
/// it is random per run by decision. No two runs may share it, not even
/// concurrent runs that reuse one authored `benchmark_id` with one manifest and
/// seed, so it never derives from `benchmark_id`, the run seed, a counter or a
/// timestamp. The suffix is minted before the checkpoint that persists it is
/// written, and so before any sandbox exists. A failed mint refuses the run and
/// writes no checkpoint. A resumed run restores the persisted label verbatim
/// and never asks `entropy`; a resume whose checkpoint is missing is refused
/// rather than minted as a new run.
fn prepare_recorded_replay_checkpoint_with(
    input: &Arc<aiperf_core::model::graph::input::GraphInputBundle>,
    resume: bool,
    path: &std::path::Path,
    rng_root: RngRoot,
    cache_isolation_mode: &'static str,
    entropy: &mut impl aiperf_core::rng::os_entropy::EntropySource,
) -> Result<Option<ReplayCheckpoint>> {
    let replay = input
        .programs
        .iter()
        .filter_map(|program| program.replay.as_ref())
        .collect::<Vec<_>>();
    if replay.is_empty() {
        return Ok(None);
    }
    let mut recordings = BTreeMap::new();
    let mut profiles = BTreeMap::new();
    let mut environments = BTreeMap::new();
    for program in &input.programs {
        let Some(trace) = program.replay.as_ref() else {
            continue;
        };
        let key = format!("{}:{}", trace.identity.adapter, trace.identity.task_id);
        recordings.insert(key.clone(), trace.source_digest.clone());
        profiles.insert(
            key.clone(),
            blake3::hash(
                serde_json::to_vec(&program.profiling)
                    .map_err(|error| {
                        anyhow!("serializing effective replay request profile: {error}")
                    })?
                    .as_slice(),
            )
            .to_hex()
            .to_string(),
        );
        environments.insert(
            key,
            blake3::hash(
                serde_json::to_string(&program.environment)
                    .map_err(|error| anyhow!("serializing replay environment identity: {error}"))?
                    .as_bytes(),
            )
            .to_hex()
            .to_string(),
        );
    }
    let manifest_digest = blake3::hash(
        replay
            .iter()
            .flat_map(|trace| {
                [
                    trace.source_digest.as_bytes(),
                    trace.request_profile_identity.as_bytes(),
                ]
            })
            .flatten()
            .copied()
            .collect::<Vec<_>>()
            .as_slice(),
    )
    .to_hex()
    .to_string();
    let root_digest = blake3::hash(input.metadata.format.as_bytes())
        .to_hex()
        .to_string();
    let topology_facts = replay_topology_facts(input, cache_isolation_mode);
    if resume {
        // `--resume` is authority to continue one interrupted run: its label
        // and cache namespace are restored from the checkpoint, never minted.
        // Without that checkpoint there is no run to continue, so refuse
        // rather than silently replaying the whole corpus under a fresh
        // identity that skips no verified trial and orphans the interrupted
        // run's sandboxes from cleanup.
        match path.try_exists() {
            Ok(true) => {}
            Ok(false) => bail!(
                "recorded-agent resume has no replay checkpoint at {}: --resume continues an \
                 interrupted run from its persisted checkpoint and never starts a fresh run; \
                 point --output at the interrupted run's directory, or rerun without --resume",
                path.display()
            ),
            Err(error) => bail!(
                "recorded-agent resume could not inspect the replay checkpoint at {}: {error}",
                path.display()
            ),
        }
        let run = ReplayCheckpoint::restore_run_identity(
            path,
            root_digest,
            manifest_digest,
            recordings,
            profiles,
            environments,
        )
        .map_err(|error| anyhow!("recovering recorded replay checkpoint namespace: {error}"))?;
        return ReplayCheckpoint::read_for_resume(path, &run, &topology_facts)
            .map(Some)
            .map_err(|error| anyhow!("loading recorded replay checkpoint: {error}"));
    }
    let label_suffix = aiperf_core::rng::os_entropy::hex_from::<16>(entropy)
        .map_err(|error| anyhow!("minting the recorded replay run label: {error}"))?;
    let run_id = format!(
        "recorded-agent-replay:{}:{label_suffix}",
        manifest_digest.chars().take(12).collect::<String>(),
    );
    let namespace_identity = ReplayRunIdentity::mint(rng_root, &run_id);
    let namespace = CacheIsolationPolicy::first_message_prefix(namespace_identity)
        .namespace()
        .ok_or_else(|| anyhow!("recorded replay cache namespace was not created"))?
        .to_string();
    let run = ReplayRunIdentity::for_checkpoint_with_environment(
        run_id,
        root_digest,
        manifest_digest.clone(),
        recordings,
        profiles,
        environments,
        namespace,
    );
    let checkpoint =
        ReplayCheckpoint::new(run, manifest_digest).with_topology_facts(topology_facts);
    checkpoint
        .write_atomic(path)
        .map_err(|error| anyhow!("persisting recorded replay checkpoint before warmup: {error}"))?;
    Ok(Some(checkpoint))
}

/// The fidelity annotations a recorded-agent lowering stamped on this
/// program's comparability annotations: numerically valid measurements
/// whose fidelity deviates from faithful replay (the v1 async narrowing
/// and unknown think-time evidence). They label the run's reports; they
/// are never concealed.
fn replay_fidelity_annotations(
    replay: &aiperf_core::model::graph::driver::ReplayTraceMetadata,
) -> Vec<String> {
    const FIDELITY_KEYS: [&str; 3] = [
        "serialized_async",
        "unknown_think_time",
        "verify_incomplete",
    ];
    FIDELITY_KEYS
        .into_iter()
        .filter(|key| {
            replay
                .comparability_annotations
                .get(*key)
                .and_then(serde_json::Value::as_bool)
                == Some(true)
        })
        .map(str::to_owned)
        .collect()
}

/// Finalization's fidelity labels for one task: the lowering-time keys,
/// unioned with the divergence verdict recomputed from the terminal traces
/// in hand and with any labels the terminal callback already folded into the
/// checkpoint entry. A label once true of the task stays true — finalization
/// re-inserts the task row, and a divergent live outcome is never concealed
/// by that rewrite.
fn finalize_fidelity_annotations(
    replay: &aiperf_core::model::graph::driver::ReplayTraceMetadata,
    terminals: &[&aiperf_workloads::graph::supplement::TraceTerminalSupplement],
    existing: Option<&CompletedReplayTask>,
) -> Vec<String> {
    let mut annotations = replay_fidelity_annotations(replay);
    if terminals
        .iter()
        .any(|trace| trace.tools.iter().any(|tool| tool.diverged))
        && !annotations
            .iter()
            .any(|annotation| annotation == "diverged_tool")
    {
        annotations.push("diverged_tool".to_owned());
    }
    if let Some(existing) = existing {
        for annotation in &existing.fidelity_annotations {
            if !annotations.contains(annotation) {
                annotations.push(annotation.clone());
            }
        }
    }
    annotations
}

fn recorded_replay_terminal_callback(
    input: &Arc<aiperf_core::model::graph::input::GraphInputBundle>,
    checkpoint: Rc<RefCell<ReplayCheckpoint>>,
    checkpoint_path: std::path::PathBuf,
) -> Result<GraphTraceTerminalCallback> {
    let mut tasks = BTreeMap::new();
    for program in &input.programs {
        let Some(replay) = program.replay.as_ref() else {
            continue;
        };
        let environment_digest = blake3::hash(
            serde_json::to_string(&program.environment)
                .map_err(|error| anyhow!("serializing replay environment identity: {error}"))?
                .as_bytes(),
        )
        .to_hex()
        .to_string();
        if tasks
            .insert(
                program.profiling.trace.id.clone(),
                (
                    replay.identity.clone(),
                    replay.manifest_ordinal,
                    replay.source_digest.clone(),
                    replay.request_profile_identity.clone(),
                    environment_digest,
                    replay.expected_llm_node_count,
                    replay_fidelity_annotations(replay),
                    recorded_stop_is_verified(replay),
                ),
            )
            .is_some()
        {
            bail!(
                "recorded replay checkpoint has duplicate trace id {:?}",
                program.profiling.trace.id
            );
        }
    }
    Ok(Rc::new(move |trace| {
        let Some((
            identity,
            manifest_ordinal,
            source_digest,
            profile_digest,
            environment_digest,
            expected,
            fidelity_annotations,
            stop_verified,
        )) = tasks.get(trace.trace_id.as_str()).or_else(|| {
            aiperf_core::model::graph::model::graph_trace_instance_template_id(&trace.trace_id)
                .and_then(|template| tasks.get(template))
        })
        else {
            bail!(
                "recorded replay terminal trace {:?} has no controller checkpoint task",
                trace.trace_id
            );
        };
        let call_count = trace.calls.len() as u64;
        let mut checkpoint = checkpoint.borrow_mut();
        let merged = merge_terminal_replay_task(
            checkpoint.completed.get(identity),
            CompletedReplayTask {
                manifest_ordinal: *manifest_ordinal,
                source_digest: source_digest.clone(),
                request_profile_digest: profile_digest.clone(),
                environment_digest: environment_digest.clone(),
                successful_call_count: call_count,
                classification: if *stop_verified
                    && recorded_replay_terminal_is_successful(trace, *expected)
                {
                    ReplayTaskClassification::Successful
                } else {
                    ReplayTaskClassification::Partial
                },
                terminal_reason: recorded_replay_terminal_reason(trace),
                artifact_offset_start: 0,
                artifact_offset_end: call_count,
                // Lowering-time fidelity keys plus the runtime divergence
                // verdict: any executed command whose live outcome diverged
                // from the recorded expectation labels the trial (and, via
                // the binding-evidence union, the run) — never concealed.
                fidelity_annotations: {
                    let mut annotations = fidelity_annotations.clone();
                    if trace.tools.iter().any(|tool| tool.diverged)
                        && !annotations.iter().any(|a| a == "diverged_tool")
                    {
                        annotations.push("diverged_tool".to_owned());
                    }
                    annotations
                },
                failure_cause: trace.failure_cause,
            },
            *expected,
        )?;
        checkpoint.completed.insert(identity.clone(), merged);
        checkpoint.write_atomic(&checkpoint_path).map_err(|error| {
            anyhow!("persisting recorded replay checkpoint after terminal task cleanup: {error}")
        })
    }))
}

fn recorded_replay_terminal_is_successful(
    trace: &aiperf_workloads::graph::supplement::TraceTerminalSupplement,
    expected_call_count: u64,
) -> bool {
    recorded_replay_terminal_reason(trace).verifies_success(
        trace.completed,
        trace.calls.len() as u64,
        expected_call_count,
    )
}

fn recorded_replay_terminal_reason(
    trace: &aiperf_workloads::graph::supplement::TraceTerminalSupplement,
) -> TraceTerminalReason {
    match trace.completion {
        aiperf_workloads::graph::execution::TraceCompletion::Exhausted => {
            TraceTerminalReason::Exhausted
        }
        completion if is_recorded_submission_completion(completion) => {
            TraceTerminalReason::Submitted
        }
        aiperf_workloads::graph::execution::TraceCompletion::CompletedByNode { .. } => {
            TraceTerminalReason::UnverifiedNodeCompletion
        }
    }
}

// The artifact destinations, scenario facts, and applied transform identity
// arrive from distinct owners at the single finalization seam.
#[allow(clippy::too_many_arguments)]
fn finalize_recorded_replay_checkpoint(
    checkpoint: &mut ReplayCheckpoint,
    input: &Arc<aiperf_core::model::graph::input::GraphInputBundle>,
    traces: &[aiperf_workloads::graph::supplement::TraceTerminalSupplement],
    checkpoint_path: &std::path::Path,
    failures_path: Option<std::path::PathBuf>,
    provenance_path: Option<std::path::PathBuf>,
    scenario_facts: Option<&aiperf_workloads::plan::RecordedReplayProvenanceFacts>,
    scenario_outcome: &crate::kernel::distributed_hooks::ReplayScenarioOutcome,
    cache_isolation_mode: &'static str,
) -> Result<bool> {
    let traces = traces
        .iter()
        .map(|trace| (trace.trace_id.as_str(), trace))
        .collect::<BTreeMap<_, _>>();
    let template_trace_ids = input
        .programs
        .iter()
        .filter(|program| program.replay.is_some())
        .map(|program| program.profiling.trace.id.as_str())
        .collect::<BTreeSet<_>>();
    let mut environment_digests = BTreeMap::new();
    for program in &input.programs {
        let Some(replay) = program.replay.as_ref() else {
            continue;
        };
        let key = format!("{}:{}", replay.identity.adapter, replay.identity.task_id);
        let environment_digest = blake3::hash(
            serde_json::to_string(&program.environment)
                .map_err(|error| anyhow!("serializing replay environment identity: {error}"))?
                .as_bytes(),
        )
        .to_hex()
        .to_string();
        environment_digests.insert(key, environment_digest.clone());
        let terminals = traces
            .values()
            .filter(|trace| {
                trace.trace_id == program.profiling.trace.id
                    || (!template_trace_ids.contains(trace.trace_id.as_str())
                        && aiperf_core::model::graph::model::graph_trace_instance_template_id(
                            &trace.trace_id,
                        ) == Some(program.profiling.trace.id.as_str()))
            })
            .copied()
            .collect::<Vec<_>>();
        let projected = terminals
            .iter()
            .map(|trace| {
                ReplayTraceSupplement::from_graph_terminal(
                    trace,
                    recorded_replay_terminal_reason(trace),
                )
            })
            .collect::<Vec<_>>();
        let task_outcome = classify_replay_task(
            &ReplayTaskFacts::from_metadata(replay),
            &projected.iter().collect::<Vec<_>>(),
        );
        let call_count = task_outcome.successful_call_count;
        let fidelity_annotations = finalize_fidelity_annotations(
            replay,
            &terminals,
            checkpoint.completed.get(&replay.identity),
        );
        checkpoint.completed.insert(
            replay.identity.clone(),
            CompletedReplayTask {
                manifest_ordinal: replay.manifest_ordinal,
                source_digest: replay.source_digest.clone(),
                request_profile_digest: replay.request_profile_identity.clone(),
                environment_digest,
                successful_call_count: call_count,
                classification: task_outcome.classification,
                terminal_reason: task_outcome.terminal_reason,
                artifact_offset_start: 0,
                artifact_offset_end: call_count,
                fidelity_annotations,
                failure_cause: task_outcome.failure_cause,
            },
        );
        checkpoint.write_atomic(checkpoint_path).map_err(|error| {
            anyhow!("persisting recorded replay checkpoint after task cleanup: {error}")
        })?;
    }
    let task_outcomes = checkpoint
        .completed
        .iter()
        .map(|(task, completed)| {
            (
                task.clone(),
                ReplayTaskOutcome {
                    classification: completed.classification.clone(),
                    successful_call_count: completed.successful_call_count,
                    terminal_reason: completed.terminal_reason,
                    failure_cause: completed.failure_cause,
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let complete = task_outcomes
        .values()
        .all(|outcome| outcome.classification == ReplayTaskClassification::Successful)
        && checkpoint.completed.len() == checkpoint.run.recording_digests().len();
    checkpoint
        .write_atomic(checkpoint_path)
        .map_err(|error| anyhow!("persisting recorded replay checkpoint after cleanup: {error}"))?;
    if let Some(path) = failures_path {
        write_replay_text(&path, &render_replay_failures(&task_outcomes))?;
    }
    if let Some(path) = provenance_path {
        let (comparable, debug_overrides) =
            crate::kernel::distributed_hooks::recorded_replay_provenance_comparability(
                complete,
                scenario_outcome,
            );
        let provenance = ReplayProvenance {
            manifest_digest: scenario_facts.map_or_else(
                || checkpoint.manifest_digest.clone(),
                |facts| facts.manifest_digest.clone(),
            ),
            recording_digests: scenario_facts.map_or_else(
                || checkpoint.run.recording_digests().clone(),
                |facts| facts.recording_digests.clone(),
            ),
            request_profile_digests: scenario_facts.map_or_else(
                || checkpoint.run.request_profile_digests().clone(),
                |facts| facts.request_profile_digests.clone(),
            ),
            environment_digests: scenario_facts.map_or(environment_digests, |facts| {
                facts.environment_digests.clone()
            }),
            cache_isolation_mode: cache_isolation_mode.to_string(),
            cache_namespace: None,
            cache_namespace_digest: checkpoint.run.cache_namespace_digest(),
            endpoint: None,
            hardware_description: scenario_facts
                .and_then(|facts| facts.hardware_description.clone()),
            debug_overrides,
            comparable,
        };
        let bytes = serde_json::to_vec_pretty(&redact_replay_provenance(&provenance))
            .map_err(|error| anyhow!("serializing replay provenance: {error}"))?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| anyhow!("creating replay provenance directory: {error}"))?;
        }
        std::fs::write(&path, bytes)
            .map_err(|error| anyhow!("writing replay provenance {}: {error}", path.display()))?;
    }
    Ok(complete)
}

fn merge_terminal_replay_task(
    existing: Option<&CompletedReplayTask>,
    incoming: CompletedReplayTask,
    expected_call_count: u64,
) -> Result<CompletedReplayTask> {
    let Some(existing) = existing else {
        return Ok(incoming);
    };
    ensure!(
        existing.manifest_ordinal == incoming.manifest_ordinal
            && existing.source_digest == incoming.source_digest
            && existing.request_profile_digest == incoming.request_profile_digest
            && existing.environment_digest == incoming.environment_digest,
        "recorded replay runtime instances resolved to inconsistent checkpoint task metadata"
    );
    // Whichever terminal fact wins, the fidelity labels are the union of
    // every observed instance: a label once true of the task stays true.
    let union_annotations = |winner: &CompletedReplayTask, loser: &CompletedReplayTask| {
        let mut annotations = winner.fidelity_annotations.clone();
        for annotation in &loser.fidelity_annotations {
            if !annotations.contains(annotation) {
                annotations.push(annotation.clone());
            }
        }
        annotations
    };
    if existing.classification == ReplayTaskClassification::Successful {
        let mut merged = existing.clone();
        merged.fidelity_annotations = union_annotations(&merged, &incoming);
        return Ok(merged);
    }
    if incoming.classification == ReplayTaskClassification::Successful {
        let mut merged = incoming;
        merged.fidelity_annotations = union_annotations(&merged, existing);
        return Ok(merged);
    }
    ensure!(
        expected_call_count > 0,
        "recorded replay expected call count must be positive for partial checkpoint merging"
    );
    let mut merged = incoming;
    merged.fidelity_annotations = union_annotations(&merged, existing);
    Ok(merged)
}

fn write_replay_text(path: &std::path::Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| anyhow!("creating replay artifact directory: {error}"))?;
    }
    std::fs::write(path, contents)
        .map_err(|error| anyhow!("writing replay artifact {}: {error}", path.display()))
}

/// Build this worker group member's terminal phase lifecycle carrier from its
/// rebased phase window facts ([`PhaseWindowFact::relative_to`] already
/// applied, so the bounds sit on the same run-origin time base as the
/// member's record rows) and the member's run-origin UTC instant. The
/// controller aligns members by that origin; a `None` origin marks a virtual
/// clock, whose members already share one simulated timeline.
#[cfg(feature = "distributed")]
pub(crate) fn terminal_phase_lifecycle_from_window_facts(
    origin_utc_ns: Option<i64>,
    facts: &[PhaseWindowFact],
    configured: &[aiperf_core::protocol::protocol_dto::PhaseSpec],
    request_report_tail_throttled: bool,
) -> Result<aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts> {
    // The orchestrator returns final snapshots only for phases it created, so
    // a run cancelled before a later phase started has no snapshot for it.
    // Cover the full configured program anyway: an unstarted phase ships
    // explicit unknown bounds (never a fabricated zero-width or record-extent
    // window), keeping the carrier's coverage exactly the admitted configured
    // set the controller validates against.
    let mut phases = Vec::with_capacity(configured.len());
    for (index, spec) in configured.iter().enumerate() {
        let phase_index = u32::try_from(index)
            .context("configured phase index exceeds the terminal carrier width")?;
        if let Some(fact) = facts.iter().find(|fact| fact.phase_index == index) {
            phases.push(
                aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFact {
                    phase_index,
                    phase_id: fact.phase_id.clone(),
                    phase_kind: if fact.is_profiling {
                        aiperf_core::model::metrics::Phase::Profiling
                    } else {
                        aiperf_core::model::metrics::Phase::Warmup
                    },
                    start_ns: fact.window.start_ns,
                    sent_end_ns: fact.sent_end_ns,
                    requests_end_ns: fact.window.requests_end_ns,
                    was_cancelled: fact.was_cancelled,
                },
            );
        } else {
            let common = spec.common();
            phases.push(
                aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFact {
                    phase_index,
                    phase_id: common.name.clone(),
                    phase_kind: match common.semantic_role() {
                        aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup => {
                            aiperf_core::model::metrics::Phase::Warmup
                        }
                        aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Profiling => {
                            aiperf_core::model::metrics::Phase::Profiling
                        }
                    },
                    start_ns: None,
                    sent_end_ns: None,
                    requests_end_ns: None,
                    // Never started, so never cancelled mid-flight; the run's
                    // cancellation latch is carried by the phases that ran.
                    was_cancelled: false,
                },
            );
        }
    }
    Ok(
        aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts {
            origin_utc_ns,
            phases,
            request_report_tail_throttled,
        },
    )
}

/// The oracle's `_adjust_multi_phase_aggregate_rates`.
///
/// When a run has more than one concrete phase of a kind, the aggregate summary
/// recomputes `benchmark_duration` and every rate over the SUM of the phases'
/// own active durations (`_phase_active_duration_ns`), not over the union window
/// the per-phase export context carries. The union spans the idle gap between
/// sequentially executed phases, so dividing by it under-reports throughput.
///
/// Only the six metrics the oracle overrides are touched; every other value in
/// the summary keeps its own definition.
fn apply_multi_phase_aggregate_rates(summary: &mut AccumulatorSummary, active_duration_ns: i64) {
    let duration_sec = active_duration_ns as f64 / 1e9;
    if !duration_sec.is_finite() || duration_sec <= 0.0 {
        return;
    }
    // The oracle's `_set_metric_avg` only rewrites a result that is already
    // present, so an absent metric stays absent rather than being invented.
    let overwrite = |summary: &mut AccumulatorSummary, tag: MetricTagId, value: f64| {
        if summary.result(tag).is_some() {
            summary.insert_finite(tag, value);
        }
    };
    // `BenchmarkDuration`'s canonical unit is nanoseconds and its display unit
    // is seconds, so the override is inserted in the canonical unit.
    overwrite(
        summary,
        MetricTagId::BenchmarkDuration,
        active_duration_ns as f64,
    );
    for (rate_tag, numerator_tag) in [
        (MetricTagId::RequestThroughput, MetricTagId::RequestCount),
        (
            MetricTagId::InputTokenThroughput,
            MetricTagId::TotalInputSequenceLength,
        ),
        (
            MetricTagId::OutputTokenThroughput,
            MetricTagId::TotalOutputSequenceLength,
        ),
        (MetricTagId::Goodput, MetricTagId::GoodRequestCount),
    ] {
        if let Some(numerator) = summary.finite_value(numerator_tag) {
            overwrite(summary, rate_tag, numerator / duration_sec);
        }
    }
    if let (Some(input), Some(output)) = (
        summary.finite_value(MetricTagId::TotalInputSequenceLength),
        summary.finite_value(MetricTagId::TotalOutputSequenceLength),
    ) {
        overwrite(
            summary,
            MetricTagId::TotalTokenThroughput,
            (input + output) / duration_sec,
        );
    }
}

/// The post-capture metric summaries shared by both executors' finalize tails
/// ([`summarize_run_metrics`]): the profiling metrics export (with any GPU
/// telemetry already attached) plus the optional profiling/warmup server
/// summaries and the optional warmup metrics export.
pub(crate) struct RunMetricsSummaries {
    pub(crate) profiling_metrics: AccumulatorSummary,
    pub(crate) profiling_server_summary: Option<ServerMetricsSummary>,
    pub(crate) warmup: Option<AccumulatorSummary>,
    pub(crate) warmup_server_summary: Option<ServerMetricsSummary>,
    pub(crate) steady_state: Option<aiperf_core::model::metrics::SteadyStateOutcome>,
}

/// Apply this worker group's resolved network RTT to the accumulator, export the profiling
/// metrics (attaching GPU telemetry when present), and derive the profiling and
/// warmup server-metrics summaries plus the warmup metrics export. The two
/// callers differ only in worker group shipping, artifact writing, and outcome assembly.
/// Fails only when the accumulator already holds a different RTT for this worker group.
#[allow(clippy::too_many_arguments)]
pub(crate) fn summarize_run_metrics(
    accumulator: &mut MetricsAccumulator,
    gpu_telemetry: Option<&GpuTelemetryRun>,
    network_rtt: Option<&WorkerGroupNetworkRtt>,
    server_metrics: Option<&ServerMetricsRun>,
    request: &NativeWorkloadPlan,
    metrics_config: &MetricsConfig,
    has_warmup: bool,
    run_origin_ns: i64,
    profiling_window: PhaseWindow,
    warmup_window: PhaseWindow,
    multi_phase_active_duration_ns: Option<i64>,
    multi_phase_warmup_active_duration_ns: Option<i64>,
) -> Result<RunMetricsSummaries> {
    if let Some(network_rtt) = network_rtt {
        accumulator
            .apply_worker_group_network_rtt(network_rtt.worker_group_id, network_rtt.rtt_ns)
            .context("applying the worker group network RTT")?;
    }
    if ModuloWorkerGroupPartition::from_env().is_none() {
        use aiperf_core::model::report::oracle_log::system::NativeExecutionComplete;
        use aiperf_core::model::report::oracle_log::system::RecordsProcessing;
        use aiperf_core::model::report::oracle_log::system::SystemStage;
        use aiperf_core::model::report::oracle_log::system::SystemStateChanged;
        aiperf_core::oracle_log!(NativeExecutionComplete);
        aiperf_core::oracle_log!(SystemStateChanged {
            previous: SystemStage::Profiling,
            current: SystemStage::Processing,
        });
        aiperf_core::oracle_log!(RecordsProcessing);
    }
    let mut profiling_metrics = accumulator.export_phase_results(
        MetricsPhase::Profiling,
        profiling_window.start_ns,
        profiling_window.requests_end_ns,
    );
    // The oracle's `_adjust_multi_phase_aggregate_rates`: a run with more than
    // one concrete profiling phase reports its duration and rates over the SUM
    // of the phases' own active durations, not the union window that also spans
    // the idle gap between them. Applied before GPU telemetry so the energy
    // metrics see the same throughput the summary publishes.
    if let Some(active_duration_ns) = multi_phase_active_duration_ns {
        apply_multi_phase_aggregate_rates(&mut profiling_metrics, active_duration_ns);
    }
    // Profiling-phase concurrency target, shared by GPU-telemetry normalization
    // and steady-state windowing.
    let profiling_concurrency = request
        .phases
        .iter()
        .find(|phase| phase.common().name == "profiling")
        .and_then(PhaseSpec::concurrency);
    if let Some(gpu_telemetry) = gpu_telemetry {
        // The Python oracle's `output_tokens_per_joule` divides by `total_osl`
        // (completion + reasoning tokens), not completion tokens alone.
        let total_output_tokens =
            profiling_metrics.finite_value(MetricTagId::TotalOutputSequenceLength);
        let inputs = EnergyEfficiencyInputs {
            total_output_tokens,
            total_input_tokens: profiling_metrics
                .finite_value(MetricTagId::TotalInputSequenceLength),
            concurrency: profiling_concurrency.map(|value| value as u64),
            request_count: profiling_metrics.finite_value(MetricTagId::RequestCount),
            mean_request_latency_ms: profiling_metrics.finite_value(MetricTagId::RequestLatency),
            request_throughput: profiling_metrics.finite_value(MetricTagId::RequestThroughput),
            output_token_throughput: profiling_metrics
                .finite_value(MetricTagId::OutputTokenThroughput),
            goodput: profiling_metrics.finite_value(MetricTagId::Goodput),
        };
        gpu_telemetry
            .summarize(
                &ExportContext {
                    // Lifecycle facts share the metric store's run-origin-relative
                    // timebase; retained GPU samples still use the raw run clock.
                    start_ns: profiling_window
                        .start_ns
                        .map(|ns| ns.saturating_add(run_origin_ns)),
                    end_ns: profiling_window
                        .requests_end_ns
                        .map(|ns| ns.saturating_add(run_origin_ns)),
                    phase: Some(MetricsPhase::Profiling),
                    phase_index: None,
                },
                &inputs,
            )
            .attach_to(&mut profiling_metrics);
    }
    // Closed-loop steady-state summary over the auto-detected saturated window.
    // Internally gated: yields None unless enabled with a positive concurrency
    // target, so disabled runs are unaffected.
    let steady_state = profiling_concurrency.and_then(|target| {
        aiperf_results::metrics::steady_state_summary(
            accumulator,
            &metrics_config.steady_state,
            target,
        )
    });
    let profiling_server_summary = server_metrics.map(|server_metrics| {
        server_metrics.summarize(MetricsPhase::Profiling, metrics_config.slice_duration_ns)
    });
    // `has_warmup` was computed in the fold-and-drop pass over the full record set
    // (before any drop), so it is correct on both the retain and exact-fold paths.
    let warmup = has_warmup.then(|| {
        let mut warmup = accumulator.export_phase_results(
            MetricsPhase::Warmup,
            warmup_window.start_ns,
            warmup_window.requests_end_ns,
        );
        // The oracle applies the same multi-phase aggregate rule to a warmup
        // phase kind with more than one concrete instance.
        if let Some(active_duration_ns) = multi_phase_warmup_active_duration_ns {
            apply_multi_phase_aggregate_rates(&mut warmup, active_duration_ns);
        }
        warmup
    });
    let warmup_server_summary = server_metrics
        .filter(|_| warmup.is_some())
        .map(|server_metrics| {
            server_metrics.summarize(MetricsPhase::Warmup, metrics_config.slice_duration_ns)
        });
    if ModuloWorkerGroupPartition::from_env().is_none() {
        aiperf_core::oracle_log!(aiperf_core::model::report::oracle_log::system::RecordsFinalized);
    }
    Ok(RunMetricsSummaries {
        profiling_metrics,
        profiling_server_summary,
        warmup,
        warmup_server_summary,
        steady_state,
    })
}

pub(crate) async fn finish_write_before_shipping<T, Finish, WriteRecords, Ship>(
    finish: Finish,
    write_records: WriteRecords,
    ship: Ship,
) -> Result<T>
where
    Finish: std::future::Future<Output = ()>,
    WriteRecords: FnOnce() -> Result<T>,
    Ship: std::future::Future<Output = Result<()>>,
{
    finish.await;
    let output = write_records()?;
    ship.await?;
    Ok(output)
}

/// Write the GPU / network-latency / server-metrics record sidecars (each a no-op
/// when its producer or destination path is absent) and build the additive
/// server-metrics report metadata. Byte-identical tail shared by the
/// scheduled/accuracy and graph executors; the record paths are passed in so both
/// callers (graph inlines `sidecars.*`, scheduled pre-binds the same as locals)
/// produce identical behavior.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_sidecar_records(
    gpu_telemetry: Option<&GpuTelemetryRun>,
    network_latency: Option<&NetworkLatencyRun>,
    server_metrics: Option<&ServerMetricsRun>,
    gpu_records_path: Option<&Path>,
    network_latency_records_path: Option<&Path>,
    server_metrics_jsonl_path: Option<&Path>,
    server_metrics_parquet_wire_path: Option<&Path>,
    profiling_server_summary: Option<&ServerMetricsSummary>,
    warmup_server_summary: Option<&ServerMetricsSummary>,
) -> Result<Option<ReportServerMetricsMetadata>> {
    if let (Some(gpu_telemetry), Some(gpu_records_path)) = (gpu_telemetry, gpu_records_path) {
        gpu_telemetry.write_records_jsonl(gpu_records_path)?;
    }
    if let (Some(network_latency), Some(records_path)) =
        (network_latency, network_latency_records_path)
    {
        network_latency.write_records_jsonl(records_path)?;
    }
    if let (Some(server_metrics), Some(path)) = (server_metrics, server_metrics_jsonl_path) {
        server_metrics.write_slim_jsonl(path)?;
    }
    if let (Some(server_metrics), Some(path)) = (server_metrics, server_metrics_parquet_wire_path) {
        server_metrics.write_parquet_wire_jsonl(path)?;
    }
    let server_metrics_report = match (server_metrics, profiling_server_summary) {
        (Some(server_metrics), Some(profiling)) => {
            Some(server_metrics.report_metadata(profiling, warmup_server_summary)?)
        }
        _ => None,
    };
    Ok(server_metrics_report)
}

/// Emit the requested wide per-record Parquet sidecar beside the per-request
/// JSONL. Parquet is unconditional (an ordinary dependency of every build), so a
/// requested sidecar is always written instead of being skipped with a warning.
pub(crate) fn write_records_parquet_artifact(
    request: &NativeWorkloadPlan,
    captured: &[CapturedRecord],
    metrics_config: &MetricsConfig,
    records_wall_clock: &OutputsWallClock,
) -> Result<()> {
    let Some(parquet_path) = &request.artifacts.records_parquet_path else {
        return Ok(());
    };
    let path = artifact_path(&request.artifact_dir, parquet_path, "records_parquet_path")?;
    aiperf_results::records::write_records_parquet(
        &path,
        captured,
        metrics_config,
        request.artifacts.trace,
        records_wall_clock,
    )?;
    Ok(())
}

/// Emit the optional per-record CSV sidecar beside the per-request JSONL; the
/// writer is hand-rolled over `std::io`.
pub(crate) fn write_records_csv_artifact(
    request: &NativeWorkloadPlan,
    captured: &[CapturedRecord],
    metrics_config: &MetricsConfig,
) -> Result<()> {
    let Some(csv_path) = &request.artifacts.records_csv_path else {
        return Ok(());
    };
    let path = artifact_path(&request.artifact_dir, csv_path, "records_csv_path")?;
    write_records_csv(&path, captured, metrics_config, request.artifacts.trace)
}

pub(crate) fn write_graph_artifacts(
    request: &NativeWorkloadPlan,
    captured: &[CapturedRecord],
    metrics_config: &MetricsConfig,
    outputs: Option<OutputsArtifact>,
    records_wall_clock: &OutputsWallClock,
) -> Result<()> {
    if let Some(records_path) = &request.artifacts.records_path {
        let path = artifact_path(&request.artifact_dir, records_path, "records_path")?;
        write_records_jsonl(
            &path,
            captured,
            metrics_config,
            request.artifacts.trace,
            records_wall_clock,
        )?;
    }
    write_records_parquet_artifact(request, captured, metrics_config, records_wall_clock)?;
    write_records_csv_artifact(request, captured, metrics_config)?;
    if let Some(raw_path) = &request.artifacts.raw_path {
        let path = artifact_path(&request.artifact_dir, raw_path, "raw_path")?;
        write_raw_records_jsonl(
            &path,
            captured,
            request.artifacts.profile_contract.unwrap_or_default(),
            records_wall_clock,
        )?;
    }
    if let Some(outputs) = outputs {
        write_outputs_json(&outputs.path, captured, metrics_config, &outputs.wall_clock)?;
    }
    Ok(())
}

pub(crate) async fn prepare_static_accuracy(
    request: &NativeWorkloadPlan,
) -> Result<Option<PreparedAccuracy>> {
    let NativeDatasetPlan::StaticAccuracy(spec) = &request.dataset else {
        return Ok(None);
    };
    let model = request
        .models
        .items
        .first()
        .map(|item| item.name.as_str())
        .ok_or_else(|| anyhow!("at least one model is required"))?;
    let tokenizer = build_tokenizer(&request.tokenizer)?;
    let mut evaluator = spec.evaluator_factory.spawn(&spec.process).await?;
    let preparation = async {
        let evaluator_config = EvaluatorLoadConfig {
            tasks: spec.tasks.clone(),
            n_shots: spec.n_shots,
            enable_cot: spec.enable_cot,
            system_prompt: spec.system_prompt.clone(),
            max_problems: None,
            max_tokens: None,
            seed: request.random_seed.unwrap_or(0),
        };
        let (loaded, problems) = if let Some(prepared) = &spec.prepared {
            let loaded = evaluator.import_prepared(prepared).await?;
            let problems = prepared
                .items
                .iter()
                .map(|item| item.problem.clone())
                .collect();
            (loaded, problems)
        } else {
            load_evaluator_problems_with_grader(
                evaluator.as_mut(),
                &spec.benchmark,
                &evaluator_config,
                spec.grader.as_deref(),
            )
            .await?
        };
        let dataset =
            AccuracyDataset::from_evaluator_problems(model, problems, tokenizer.as_ref())?;
        let processor = Rc::new(dataset.record_processor());
        Ok::<_, anyhow::Error>((loaded, dataset, processor))
    }
    .await;
    match preparation {
        Ok((loaded, dataset, processor)) => Ok(Some(PreparedAccuracy {
            evaluator,
            loaded,
            dataset,
            processor,
            tokenizer,
            verbose: spec.verbose,
        })),
        Err(error) => {
            let shutdown = evaluator.shutdown().await.map_err(anyhow::Error::from);
            finish_with_shutdown(Err(error), shutdown, "accuracy evaluator")
        }
    }
}

pub(crate) async fn finish_accuracy_lifecycle<T>(
    result: Result<T>,
    accuracy: Option<&mut PreparedAccuracy>,
) -> Result<T> {
    let shutdown = match accuracy {
        Some(accuracy) => accuracy
            .evaluator
            .shutdown()
            .await
            .map_err(anyhow::Error::from),
        None => Ok(()),
    };
    finish_with_shutdown(result, shutdown, "accuracy evaluator")
}

#[cfg(test)]
mod phase_window_tests {
    use crate::kernel::phase_window::{
        PhaseWindow, PhaseWindowFact, merge_phase_window_facts, profiling_window,
    };

    fn fact(phase_index: usize, is_profiling: bool, start: i64, end: i64) -> PhaseWindowFact {
        PhaseWindowFact {
            phase_index,
            phase_id: format!("phase-{phase_index}"),
            is_profiling,
            window: PhaseWindow {
                start_ns: Some(start),
                requests_end_ns: Some(end),
            },
            sent_end_ns: None,
            was_cancelled: false,
        }
    }

    /// One configured phase of an explicit semantic role.
    fn configured_phase(name: &str, kind: &str) -> aiperf_core::protocol::protocol_dto::PhaseSpec {
        serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": name,
            "kind": kind,
            "exclude_from_results": false,
            "concurrency": 1,
        }))
        .unwrap()
    }

    fn profiling_phases(count: usize) -> Vec<aiperf_core::protocol::protocol_dto::PhaseSpec> {
        (0..count)
            .map(|index| configured_phase(&format!("profile-{index}"), "profiling"))
            .collect()
    }

    fn warmup_phases(count: usize) -> Vec<aiperf_core::protocol::protocol_dto::PhaseSpec> {
        (0..count)
            .map(|index| configured_phase(&format!("warmup-{index}"), "warmup"))
            .collect()
    }

    /// Shards of one phase union to earliest start / latest end; warmup never
    /// widens the profiling window; an open bound stays open.
    #[test]
    fn shard_windows_union_per_phase_and_profiling_skips_warmup() {
        let mut merged = vec![fact(0, false, 0, 50), fact(1, true, 100, 900)];
        merge_phase_window_facts(
            &mut merged,
            vec![fact(0, false, 5, 60), fact(1, true, 90, 950)],
        );
        assert_eq!(
            merged[1].window,
            PhaseWindow {
                start_ns: Some(90),
                requests_end_ns: Some(950)
            }
        );
        assert_eq!(profiling_window(&merged), merged[1].window);
        let open = PhaseWindow {
            start_ns: Some(1),
            requests_end_ns: None,
        };
        assert_eq!(open.union(merged[1].window).requests_end_ns, None);
        assert_eq!(
            profiling_window(&[]),
            crate::kernel::phase_window::PhaseWindow::default()
        );
    }

    #[test]
    fn undateable_profiling_facts_stay_open_for_gpu_export_refusal() {
        let unknown = PhaseWindowFact {
            window: PhaseWindow::default(),
            ..fact(0, true, 0, 0)
        };
        assert_eq!(profiling_window(&[unknown]), PhaseWindow::default());

        let missing_end = PhaseWindowFact {
            window: PhaseWindow {
                start_ns: Some(200),
                requests_end_ns: None,
            },
            ..fact(1, true, 0, 0)
        };
        assert_eq!(
            profiling_window(&[fact(0, true, 100, 300), missing_end]),
            PhaseWindow {
                start_ns: Some(100),
                requests_end_ns: None,
            }
        );

        let missing_start = PhaseWindowFact {
            window: PhaseWindow {
                start_ns: None,
                requests_end_ns: Some(400),
            },
            ..fact(1, true, 0, 0)
        };
        assert_eq!(
            profiling_window(&[fact(0, true, 100, 300), missing_start]),
            PhaseWindow {
                start_ns: None,
                requests_end_ns: Some(400),
            }
        );
    }

    /// The oracle's multi-phase rate denominator sums each profiling phase's own
    /// active duration and excludes the idle gap between them; a single
    /// profiling phase keeps the ordinary window, so the override stays off.
    #[test]
    fn multi_phase_active_duration_sums_phases_and_skips_the_inter_phase_gap() {
        use crate::kernel::phase_window::profiling_active_duration_ns;

        // Phase 0 [100, 400) = 300ns; phase 1 [1000, 1200) = 200ns; the gap
        // [400, 1000) must not be counted.
        let facts = vec![fact(0, true, 100, 400), fact(1, true, 1_000, 1_200)];
        assert_eq!(
            profiling_active_duration_ns(&facts, &profiling_phases(2)),
            Some(500)
        );
        // The union window would have been 1100ns.
        assert_eq!(profiling_window(&facts).requests_end_ns, Some(1_200));

        // One configured profiling phase: the single-phase path is untouched.
        let single = vec![fact(0, false, 0, 50), fact(1, true, 100, 900)];
        assert_eq!(
            profiling_active_duration_ns(&single, &profiling_phases(1)),
            None
        );

        // Warmup instances never contribute to the profiling denominator.
        let warmup_heavy = vec![
            fact(0, false, 0, 50),
            fact(1, true, 100, 400),
            fact(2, true, 1_000, 1_200),
        ];
        assert_eq!(
            profiling_active_duration_ns(&warmup_heavy, &profiling_phases(2)),
            Some(500)
        );

        // A phase with an unknown bound contributes nothing; zero total is None.
        let unknown = vec![
            fact(0, true, 100, 400),
            PhaseWindowFact {
                phase_index: 1,
                phase_id: "phase-1".to_string(),
                is_profiling: true,
                window: PhaseWindow {
                    start_ns: Some(1_000),
                    requests_end_ns: None,
                },
                sent_end_ns: None,
                was_cancelled: false,
            },
        ];
        assert_eq!(
            profiling_active_duration_ns(&unknown, &profiling_phases(2)),
            Some(300)
        );

        // The warmup kind uses the same rule and never counts profiling phases.
        use crate::kernel::phase_window::warmup_active_duration_ns;
        let two_warmups = vec![
            fact(0, false, 0, 50),
            fact(1, false, 200, 500),
            fact(2, true, 1_000, 1_200),
        ];
        assert_eq!(
            warmup_active_duration_ns(&two_warmups, &warmup_phases(2)),
            Some(350)
        );
        assert_eq!(
            profiling_active_duration_ns(&two_warmups, &warmup_phases(2)),
            None
        );
    }

    /// A run that configured two profiling phases but was cancelled during the
    /// first observes only one phase fact. The oracle's
    /// `_has_multiple_phase_instances` counts CONFIGURED phases
    /// (`records_manager.py:515`), so the override still applies, and
    /// `_phase_active_duration_ns` divides by the one observed phase's
    /// lifecycle duration — not by its narrower record span.
    #[test]
    fn cancelled_run_uses_configured_phase_count_and_the_observed_lifecycle_duration() {
        use crate::kernel::phase_window::profiling_active_duration_ns;
        use aiperf_core::model::metrics::AccumulatorSummary;
        use aiperf_core::model::report::metric_tag::MetricTagId;

        let configured = profiling_phases(2);
        // Only phase 0 started. Its lifecycle ran [0, 500_000_000) but the
        // first request landed at 100_000_000, so the record span is
        // [100_000_000, 500_000_000) = 400ms and the lifecycle is 500ms.
        let observed = vec![fact(0, true, 0, 500_000_000)];
        assert_eq!(
            profiling_active_duration_ns(&observed, &configured),
            Some(500_000_000)
        );

        let mut summary = AccumulatorSummary::new();
        summary.insert_finite(MetricTagId::BenchmarkDuration, 400_000_000.0);
        summary.insert_finite(MetricTagId::RequestCount, 16.0);
        summary.insert_finite(MetricTagId::TotalInputSequenceLength, 8_800.0);
        summary.insert_finite(MetricTagId::TotalOutputSequenceLength, 2_400.0);
        summary.insert_finite(MetricTagId::GoodRequestCount, 16.0);
        summary.insert_finite(MetricTagId::RequestThroughput, 40.0);
        summary.insert_finite(MetricTagId::InputTokenThroughput, 1.0);
        summary.insert_finite(MetricTagId::OutputTokenThroughput, 1.0);
        summary.insert_finite(MetricTagId::TotalTokenThroughput, 1.0);
        summary.insert_finite(MetricTagId::Goodput, 1.0);

        let duration = profiling_active_duration_ns(&observed, &configured).unwrap();
        super::apply_multi_phase_aggregate_rates(&mut summary, duration);

        // The override inserts the lifecycle duration in nanoseconds; the
        // summary reads `BenchmarkDuration` back in its seconds display unit,
        // exactly as the parity test above observes.
        assert_eq!(
            summary.finite_value(MetricTagId::BenchmarkDuration),
            Some(0.5)
        );
        // 16 requests over 0.5s of lifecycle time, not 40/s over the 0.4s
        // record span.
        assert_eq!(
            summary.finite_value(MetricTagId::RequestThroughput),
            Some(32.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::InputTokenThroughput),
            Some(17_600.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::OutputTokenThroughput),
            Some(4_800.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalTokenThroughput),
            Some(22_400.0)
        );
        assert_eq!(summary.finite_value(MetricTagId::Goodput), Some(32.0));
    }

    /// The aggregate override rewrites exactly the oracle's six metrics over the
    /// summed active duration, leaving every other summary value alone.
    #[test]
    fn multi_phase_aggregate_rates_divide_by_the_summed_active_duration() {
        use aiperf_core::model::metrics::AccumulatorSummary;
        use aiperf_core::model::report::metric_tag::MetricTagId;

        let mut summary = AccumulatorSummary::new();
        summary.insert_finite(MetricTagId::BenchmarkDuration, 1.0);
        summary.insert_finite(MetricTagId::RequestCount, 16.0);
        summary.insert_finite(MetricTagId::TotalInputSequenceLength, 8_800.0);
        summary.insert_finite(MetricTagId::TotalOutputSequenceLength, 2_400.0);
        summary.insert_finite(MetricTagId::GoodRequestCount, 16.0);
        summary.insert_finite(MetricTagId::RequestThroughput, 16.0);
        summary.insert_finite(MetricTagId::InputTokenThroughput, 1.0);
        summary.insert_finite(MetricTagId::OutputTokenThroughput, 1.0);
        summary.insert_finite(MetricTagId::TotalTokenThroughput, 1.0);
        summary.insert_finite(MetricTagId::Goodput, 1.0);
        summary.insert_finite(MetricTagId::RequestLatency, 12.5);

        // A metric the oracle does not override must round-trip unchanged.
        let latency_before = summary.finite_value(MetricTagId::RequestLatency);

        super::apply_multi_phase_aggregate_rates(&mut summary, 500_000_000);

        assert_eq!(
            summary.finite_value(MetricTagId::BenchmarkDuration),
            Some(0.5)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::RequestThroughput),
            Some(32.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::InputTokenThroughput),
            Some(17_600.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::OutputTokenThroughput),
            Some(4_800.0)
        );
        assert_eq!(
            summary.finite_value(MetricTagId::TotalTokenThroughput),
            Some(22_400.0)
        );
        assert_eq!(summary.finite_value(MetricTagId::Goodput), Some(32.0));
        // A metric the oracle does not override keeps its own value.
        assert_eq!(
            summary.finite_value(MetricTagId::RequestLatency),
            latency_before
        );
    }

    /// A run cancelled before a later phase started has no returned snapshot
    /// for it: the carrier still covers the full configured program with
    /// explicit unknown bounds, never a fabricated window — and the result
    /// must pass the acceptance validation the controller applies.
    #[cfg(feature = "distributed")]
    #[test]
    fn terminal_phase_lifecycle_covers_never_started_phases_with_unknown_bounds() {
        use crate::runtime::execute::entrypoints::terminal_phase_lifecycle_from_window_facts;

        let configured: Vec<aiperf_core::protocol::protocol_dto::PhaseSpec> = vec![
            serde_json::from_value(serde_json::json!({
                "type": "concurrency",
                "name": "warmup",
                "exclude_from_results": true,
                "concurrency": 1,
            }))
            .unwrap(),
            serde_json::from_value(serde_json::json!({
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "concurrency": 1,
            }))
            .unwrap(),
        ];
        // Only phase 0 has a returned snapshot (phase 1 never started): a VALID
        // started fact — matching configured identity, causal prefix bounds
        // (start 0 <= sent 25 <= drained 50).
        let mut started = fact(0, false, 0, 50);
        started.phase_id = "warmup".to_owned();
        started.sent_end_ns = Some(25);
        let carrier = terminal_phase_lifecycle_from_window_facts(
            Some(1_000_000),
            &[started],
            &configured,
            false,
        )
        .unwrap();
        assert_eq!(carrier.origin_utc_ns, Some(1_000_000));
        assert_eq!(carrier.phases.len(), 2);
        assert_eq!(carrier.phases[0].phase_id, "warmup");
        assert_eq!(carrier.phases[0].start_ns, Some(0));
        assert_eq!(carrier.phases[1].phase_id, "profiling");
        assert_eq!(
            carrier.phases[1].phase_kind,
            aiperf_core::model::metrics::Phase::Profiling
        );
        assert_eq!(carrier.phases[1].start_ns, None);
        assert_eq!(carrier.phases[1].sent_end_ns, None);
        assert_eq!(carrier.phases[1].requests_end_ns, None);
        assert!(!carrier.phases[1].was_cancelled);

        // Acceptance: the full carrier validates against the admitted
        // configured identities; a forged identity or a causality-prefix
        // violation is refused.
        let identities = crate::kernel::distributed_hooks::configured_phase_identities(&configured);
        aiperf_core::model::metrics::phase_lifecycle::validate_terminal_phase_lifecycle(
            &carrier,
            &identities,
        )
        .expect("the producer's full-coverage carrier must be accepted");
        let mut forged = carrier.clone();
        forged.phases[0].phase_id = "hurricane".to_owned();
        assert!(matches!(
            aiperf_core::model::metrics::phase_lifecycle::validate_terminal_phase_lifecycle(
                &forged,
                &identities
            ),
            Err(
                aiperf_core::model::metrics::phase_lifecycle::PhaseLifecycleError::IdentityMismatch {
                    index: 0,
                    ..
                }
            )
        ));
        let mut acausal = carrier.clone();
        acausal.phases[0].sent_end_ns = None;
        assert!(matches!(
            aiperf_core::model::metrics::phase_lifecycle::validate_terminal_phase_lifecycle(
                &acausal,
                &identities
            ),
            Err(
                aiperf_core::model::metrics::phase_lifecycle::PhaseLifecycleError::ImpossibleBounds { .. }
            )
        ));
    }
}

/// Execute a protocol-v2 plan through a transport-selected request executor.
///
/// The workload resolves the transport's turn-placement factory by
/// `transport_id` (HTTP vs gRPC `RequestExecutorFactory`) and passes it here
/// with an optional readiness plan (present only for transports that expose a
/// readiness control plane). The graph placement and its `transport_kind` arm
/// are resolved from the shared factories, so both scheduled and graph plans run
/// over either transport through one entry point. Graph input, if present, is
/// already fully prepared: once the workload has returned a canonical
/// `GraphInputBundle`, the harness cannot reinterpret the authored source again.
#[allow(clippy::too_many_arguments)]
pub fn execute_prepared_native_plan_uncommitted_selected(
    plan: NativeWorkloadPlan,
    request_executor: Arc<dyn RequestExecutorFactory>,
    factories: &ExecutionFactories,
    registry: &AIPerfRegistry,
    readiness: Option<Box<dyn PreparedOnlineReadiness>>,
    transaction: &mut dyn crate::runtime::registry::PreparedRunTransaction,
    report_facts: ReportPairRunFacts,
    run_metadata: BTreeMap<String, String>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
) -> Result<crate::runtime::registry::PreparedRunReceipt> {
    let docker_preflight_runtime_factory =
        crate::runtime::application::NativeDockerPreflightRuntimeFactory;
    execute_prepared_native_plan_uncommitted_with_runtime_factories(
        plan,
        NativeExecutionDependencies {
            transport_factory: request_executor,
            graph_placement: factories.graph(),
            trace_driver: factories.trace_driver_handle(),
            endpoint_control_http: factories.endpoint_control_http_handle(),
            registry,
            sidecar_factory: &BuiltinNativeSidecarResourceFactory,
            docker_preflight_runtime_factory: &docker_preflight_runtime_factory,
            readiness: readiness.map(|readiness| (readiness, factories.readiness_transport())),
            cancellation,
            live_publisher,
            results_root,
        },
        transaction,
        report_facts,
        run_metadata,
    )
}

#[cfg(test)]
mod tests;
