// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-phase sidecar composition and the inner native execution driver.

use crate::capture::server_metrics::ServerMetricsRun;
use crate::kernel::shutdown::finish_with_shutdown;
use crate::kernel::{
    output_worker::RecordLanePaths, profile_metric_coverage::evaluate_profile_metric_coverage,
};
#[cfg(test)]
use aiperf_core::clock::Clock;
#[cfg(test)]
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::config::{failure::OnFailure, model::DispatchMode};
#[cfg(test)]
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::distributed::ModuloWorkerGroupPartition;
use aiperf_core::model::distributed::WorkerGroupPartition;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
#[cfg(test)]
use aiperf_core::model::metrics::MetricsConfig;
#[cfg(any(test, feature = "distributed"))]
use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::metrics::{
    ExportContext, MediaFetchCounters, NativeReport, Phase as MetricsPhase, RunOutcome,
};
use aiperf_core::model::report::oracle_log::dataset::DatasetConfigured;
use aiperf_core::model::report::oracle_log::dataset::InputsJsonGenerated;
use aiperf_core::model::report::oracle_log::dataset::InputsJsonGenerating;
use aiperf_core::model::report::{
    metric_tag::MetricTagId,
    report_output::{ReportRunInfo, ReportSummary},
};
#[cfg(test)]
use aiperf_core::protocol::protocol_dto::MetricsSpec;
use aiperf_core::protocol::protocol_dto::{PhaseSpec, ServerMetricsSpec};
use aiperf_core::rng::RngRoot;
use aiperf_results::accuracy::accuracy_report_errors;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::records::{
    OutputsArtifact, group_record_errors, tolerate_unconfirmed_inputs_publication,
    write_inputs_json, write_outputs_json, write_raw_records_jsonl, write_records_jsonl,
};
use aiperf_results::report::model::exporter::Exporter;
use aiperf_workloads::multiturn::RunScopedSampler;
#[cfg(test)]
use aiperf_workloads::plan::CanonicalSidecarPlan;
use aiperf_workloads::scheduling::ancillary::RunUrlCursor;
use aiperf_workloads::scheduling::{
    endpoint_plan::{
        DEFAULT_ENDPOINT_PROFILE_ID, default_prepared_endpoint_profile, is_fixed_schedule,
    },
    phase_identity::PhaseIdentity,
    phase_identity::phase_identities,
    phase_identity::phase_identity_from_spec,
    phase_sidecar::ScheduledPhaseSidecar,
};
use aiperf_workloads::timing::{NoopPhaseObserver, PhaseKind, PhaseObserver};
use anyhow::Context;
use anyhow::{Result, anyhow, bail, ensure};
use std::sync::Arc;
use std::{collections::HashMap, rc::Rc};
use {
    crate::capture::accuracy::CapturedResponse, crate::capture::accuracy::grade_accuracy_captures,
    crate::capture::execute::capture::CapturePhaseProcessor,
    crate::capture::execute::capture_service::CaptureService,
    crate::capture::execute::capture_service::CaptureServiceRequest,
    crate::capture::execute::capture_service::PreparedCaptureService,
    crate::capture::execute::capture_service::RunCapturePolicy,
    crate::capture::execute::capture_service::cleanup_failed_capture_service,
    crate::capture::execute::capture_service::processors::ShardRecords,
    crate::capture::gpu_telemetry::GpuTelemetryRun,
    crate::capture::network_latency::resolve_worker_group_network_rtt,
    crate::phase::execute::dataset_build::PreparedNativeConversationSourceFactory,
    crate::phase::execute::dataset_build::artifact_path,
    crate::phase::execute::dataset_build::build_agent_phase_plan,
    crate::phase::execute::dataset_build::build_native_scheduled_phase_plan_with_source_factory,
    crate::phase::execute::dataset_build::dataset_default_output_tokens,
    crate::phase::execute::dataset_build::metrics_config,
    crate::phase::execute::dataset_build::user_centric_phase_scope,
    crate::phase::execute::plan::ExactFoldInputs, crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::NativeWorkloadPlan,
    crate::phase::execute::plan::build_up_front_input_sessions,
    crate::phase::execute::plan::exact_fold_eligible,
    crate::phase::execute::plan::exact_fold_enabled_by_env,
    crate::phase::execute::plan::native_scheduled_resources,
    crate::phase::execute::plan::wants_per_record_artifacts,
    crate::phase::execute::ramp_adaptive::build_model_tokenizers,
    crate::phase::execute::ramp_adaptive::build_tokenizer,
    crate::phase::execute::ramp_adaptive::record_model_token_accounting,
    crate::phase::execute::sharding::ShardedShared,
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::RequestExecutorFactory,
    crate::runtime::execute::entrypoints::PreparedAccuracy,
    crate::runtime::execute::entrypoints::RunMetricsSummaries,
    crate::runtime::execute::entrypoints::finish_write_before_shipping,
    crate::runtime::execute::entrypoints::summarize_run_metrics,
    crate::runtime::execute::entrypoints::write_records_csv_artifact,
    crate::runtime::execute::entrypoints::write_records_parquet_artifact,
    crate::runtime::execute::entrypoints::write_sidecar_records,
    crate::runtime::execute::sidecars::PreparedNativeSidecarResources,
    crate::runtime::execute::sidecars::content_server_media_base,
    crate::runtime::execute::sidecars::create_run_artifacts,
    crate::runtime::execute::sidecars::oracle_display_path,
    crate::runtime::extensions::AIPerfRegistry,
    aiperf_workloads::adaptive::AdaptiveTerminalRecordSource,
    aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory,
    aiperf_workloads::scheduled_phase::policy::metrics_phase,
    aiperf_workloads::scheduled_phase::policy::phase_seamless_to_next,
};
use {
    crate::capture::execute::prefix_cache::PrefixCacheLookup,
    crate::capture::execute::prefix_cache::PrefixCacheTotals,
};
use {
    crate::phase::execute::dataset_build::NativeConversationSourceFactory,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
};

/// Install the run's cancellation token on real collectors before either the
/// scheduled or graph entrypoint composes distributed warmup participants.
pub(crate) fn observe_server_metrics_cancellation(
    sidecars: &PreparedNativeSidecarResources,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
) {
    if let (Some(server_metrics), Some(cancellation)) =
        (sidecars.server_metrics.as_ref(), cancellation)
    {
        server_metrics.observe_cancellation(cancellation.clone());
    }
}

/// Compose the server-metrics lifecycle shared by every dispatch mode. Sharded
/// execution gives only this collector per-phase boundaries; its other
/// side-channel collectors retain their established whole-run windows.
fn compose_server_metrics_phase_sidecars(
    phase: &PhaseSpec,
    identity: &PhaseIdentity,
    is_final_phase: bool,
    sidecars: &PreparedNativeSidecarResources,
    server_metrics_spec: Option<&ServerMetricsSpec>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<Vec<Rc<dyn ScheduledPhaseSidecar>>> {
    let mut phase_sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>> = Vec::new();
    if let Some(server_metrics) = sidecars.server_metrics.as_ref() {
        phase_sidecars.push(server_metrics.sidecar(identity.clone(), is_final_phase));
    }
    if server_metrics_spec.is_some()
        && phase.common().is_warmup()
        && ModuloWorkerGroupPartition::from_env().is_some()
        && crate::kernel::distributed_hooks::global_distributed_hooks().is_some()
    {
        if let Some(server_metrics) = sidecars.server_metrics.as_ref() {
            phase_sidecars.push(
                server_metrics.distributed_warmup_boundary_sidecar(identity.phase_name.clone()),
            );
        } else if let Some(spec) = server_metrics_spec {
            phase_sidecars.push(crate::capture::server_metrics::distributed_warmup_boundary_sidecar_without_collectors(
                identity.phase_name.clone(),
                spec,
                sidecars.clock.clone(),
                cancellation,
            )?);
        }
    }
    Ok(phase_sidecars)
}

/// Compose the phase-scoped side-channel sidecars for one scheduled/graph phase:
/// server metrics and GPU telemetry run every phase; network-latency calibration
/// runs only during profiling. Shared verbatim by the graph phase-plan builder,
/// the single-thread scheduled arm of [`execute_native_inner`], and the
/// `Centralized` arm (whose issuer runs every phase on this reactor).
pub(crate) fn compose_phase_sidecars(
    phase: &PhaseSpec,
    identity: &PhaseIdentity,
    is_final_phase: bool,
    sidecars: &PreparedNativeSidecarResources,
    server_metrics_spec: Option<&ServerMetricsSpec>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<Vec<Rc<dyn ScheduledPhaseSidecar>>> {
    let mut phase_sidecars = compose_server_metrics_phase_sidecars(
        phase,
        identity,
        is_final_phase,
        sidecars,
        server_metrics_spec,
        cancellation,
    )?;
    if let Some(gpu_telemetry) = sidecars.gpu_telemetry.as_ref() {
        phase_sidecars.push(gpu_telemetry.sidecar());
    }
    if !phase.common().exclude_from_results {
        if let Some(network_latency) = sidecars.network_latency.as_ref()
            && let Some(sidecar) = network_latency.sidecar()
        {
            phase_sidecars.push(sidecar);
        }
        if let Some(server_profiler) = sidecars.server_profiler.as_ref() {
            phase_sidecars.push(crate::capture::server_profiler::sidecar(
                server_profiler.clone(),
                phase.common().name.clone(),
            ));
        }
    }
    Ok(phase_sidecars)
}

/// Compose one thread-sharded phase's side-channel sidecars: its server-metrics
/// lifecycle plus, for a phase counted in the results, network-latency
/// calibration and the server profiler. Both are phase-scoped here exactly as
/// in the single-graph path ([`compose_phase_sidecars`]): a warmup phase is
/// never probed or profiled, and each later profiling phase is probed again and
/// restarts the profiler under its own phase name.
fn compose_sharded_phase_sidecars(
    phase: &PhaseSpec,
    identity: &PhaseIdentity,
    is_final_phase: bool,
    sidecars: &PreparedNativeSidecarResources,
    server_metrics_spec: Option<&ServerMetricsSpec>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<Vec<Rc<dyn ScheduledPhaseSidecar>>> {
    let mut phase_sidecars = compose_server_metrics_phase_sidecars(
        phase,
        identity,
        is_final_phase,
        sidecars,
        server_metrics_spec,
        cancellation,
    )?;
    if !phase.common().exclude_from_results {
        if let Some(network_latency) = sidecars.network_latency.as_ref()
            && let Some(sidecar) = network_latency.sidecar()
        {
            phase_sidecars.push(sidecar);
        }
        if let Some(server_profiler) = sidecars.server_profiler.as_ref() {
            phase_sidecars.push(crate::capture::server_profiler::sidecar(
                server_profiler.clone(),
                phase.common().name.clone(),
            ));
        }
    }
    Ok(phase_sidecars)
}

/// Compose the single whole-run lifecycle used by thread-sharded GPU
/// collection. Network calibration and the server profiler are phase-scoped
/// (see [`compose_sharded_phase_sidecars`]), and server metrics is deliberately
/// absent: its warmup and final boundaries require the per-phase sets above.
fn compose_sharded_run_window_sidecars(
    sidecars: &PreparedNativeSidecarResources,
) -> Vec<Rc<dyn ScheduledPhaseSidecar>> {
    sidecars
        .gpu_telemetry
        .as_ref()
        .map(|gpu_telemetry| gpu_telemetry.run_window_sidecar())
        .into_iter()
        .collect()
}

// Scheduled and hosted graph lowering can retain the local tokenizer opened for
// input preparation. Server-tokenizer plans, restored/archive plans and native
// graph, accuracy and agent lowerings load from their spec instead. Announcements
// are a log contract, not a load, so both paths retain them.
fn response_tokenizer<A, N>(
    request: &aiperf_workloads::plan::CanonicalWorkloadPlan<A, N>,
) -> Result<Arc<dyn aiperf_core::model::exchange::TextTokenizer>> {
    match request.prepared_tokenizer.clone() {
        Some(tokenizer) => {
            use aiperf_core::model::report::oracle_log::tokenizer::ResponseTokenizerPreparing;
            use aiperf_core::model::report::oracle_log::tokenizer::ResponseTokenizerReady;
            aiperf_core::oracle_log!(ResponseTokenizerPreparing);
            aiperf_core::oracle_log!(ResponseTokenizerReady);
            Ok(tokenizer)
        }
        None => build_tokenizer(&request.tokenizer),
    }
}

/// Return the resident-corpus facts used by both local draw-base paths. Static
/// accuracy uses the evaluator's view, not an absent linear-dataset fallback.
fn scheduled_draw_base_view_inputs(
    dataset: &NativeDatasetPlan,
    view: &aiperf_workloads::dataset::ResidentDatasetView,
) -> (Option<Vec<u32>>, Option<u64>, bool) {
    let has_view = matches!(
        dataset,
        NativeDatasetPlan::PreparedLinear(_) | NativeDatasetPlan::StaticAccuracy(_)
    );
    (
        has_view.then(|| view.sampleable_turn_counts()),
        has_view.then(|| view.sampleable_positions().count() as u64),
        has_view && view.sampling_strategy() == "sequential",
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_native_inner(
    request: NativeWorkloadPlan,
    mut accuracy: Option<&mut PreparedAccuracy>,
    sidecars: &mut PreparedNativeSidecarResources,
    transport_factory: Arc<dyn RequestExecutorFactory>,
    registry: &AIPerfRegistry,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    // This process's one worker-group live session, created once by the
    // caller and shared by every engine arm; `None` outside a distributed
    // worker-group launch.
    worker_group_live_sink: Option<
        Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
    >,
) -> Result<NativeReport> {
    #[cfg(not(feature = "distributed"))]
    ensure!(
        std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV).is_none()
            && std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV).is_none(),
        "worker-group execution ({} or {}) requires the distributed feature",
        aiperf_core::model::distributed::WORKER_GROUP_ID_ENV,
        aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV
    );
    #[cfg(feature = "distributed")]
    let worker_group_live_delivery = worker_group_live_sink.clone();
    // Keep direct callers behind the same pre-publication admission boundary.
    crate::kernel::worker_group_origin::ensure_shared_origin_compatible(
        sidecars.clock.is_virtual(),
    )?;
    aiperf_workloads::input::execution_input::note_limited_cpu_budget();
    let worker_group_partition = ModuloWorkerGroupPartition::from_env();
    observe_server_metrics_cancellation(sidecars, cancellation.as_ref());
    let live_sink = sidecars.live_sink();
    let rng_root = RngRoot::new(request.random_seed);
    if request.dataset.is_graph() {
        bail!("scheduled execution received a direct graph dataset plan");
    }
    // Resolved once from the dataset configuration and shared by the
    // single-thread conversation-source factory and the sharded threads, so
    // every workload sees the same truncation policy.
    let end_conversation_on_truncation = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(input) => input.end_conversation_on_truncation,
        _ => false,
    };
    let dataset_rng_root = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => dataset
            .random_seed
            .map_or(rng_root, |seed| RngRoot::new(Some(seed))),
        NativeDatasetPlan::StaticAccuracy(_) | NativeDatasetPlan::Agent(_) => rng_root,
        NativeDatasetPlan::Graph(_) => {
            anyhow::bail!("non-scheduled datasets are rejected before scheduled execution")
        }
    };
    // Publication readiness barrier: first dispatch requires the non-excused
    // groups to have composed the corpus and the primary to have persisted and
    // started listening. This group reports Ready after plan lowering and sidecar
    // preparation, then awaits the controller's Ready/excused membership release.
    // Publisher exclusion before release, a send failure or run cancellation
    // fails closed instead of dispatching against an unready server.
    crate::phase::execute::content_lifecycle::await_content_server_publication(
        &request.sidecars,
        cancellation.as_ref(),
    )
    .await?;
    let metrics_config = metrics_config(
        &request.metrics,
        request.endpoint.use_server_token_count(),
        request
            .endpoint
            .run_capabilities(is_fixed_schedule(&request.phases), registry.endpoints())?,
        request.export.visibility,
        request.live_sweeps,
        // The oracle's `cfg.accuracy.enabled`: prepared static-accuracy state
        // exists exactly when the run authored an accuracy benchmark.
        accuracy.is_some(),
    )?;
    let model_names = request
        .models
        .items
        .iter()
        .map(|item| item.name.clone())
        .collect::<Vec<_>>();
    let primary_model = model_names
        .first()
        .cloned()
        .ok_or_else(|| anyhow!("at least one model is required"))?;
    // The run-level agent inputs: the task plan plus the default endpoint
    // profile's envelope and prepared binding under the run's model.
    let agent_inputs = match &request.dataset {
        NativeDatasetPlan::Agent(plan) => {
            let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
                profiles,
            ) = &request.endpoint;
            let profile = default_prepared_endpoint_profile(profiles)?;
            let table_factory = NativePreparedEndpointTableFactory::new(
                registry.endpoints().clone(),
                profiles.clone(),
            );
            Some(crate::phase::agent::workload::AgentRunInputs::new(
                plan.as_ref().clone(),
                crate::phase::agent::session_runner::SessionEnvelope::from_endpoint_profile(
                    profile,
                    registry.endpoints(),
                    primary_model.clone(),
                )
                .context("resolving the agent endpoint headers")?,
                table_factory.reference(DEFAULT_ENDPOINT_PROFILE_ID)?,
                profile.config.urls.clone(),
                request
                    .phases
                    .iter()
                    .map(|phase| phase.common().requests)
                    .collect(),
                request.artifact_dir.clone(),
            )?)
        }
        _ => None,
    };
    let tokenizer = match accuracy.as_ref() {
        Some(accuracy) => accuracy.tokenizer.clone(),
        None => response_tokenizer(&request)?,
    };
    super::entrypoints::announce_runtime_configured(sidecars.real_clock_anchor);
    // A multi-model run tokenizes each request with the tokenizer of the wire
    // model it names, matching the oracle's per-model tokenizer table. The map
    // is empty whenever one tokenizer serves the whole run, so a single-model
    // run keeps the exact single-tokenizer accounting. Server-side token
    // counting discards client accounting entirely, so no extra tokenizer is
    // resolved or loaded in that mode (the oracle skips tokenizer validation
    // and loading there too).
    let model_tokenizers = if request.endpoint.use_server_token_count() {
        std::collections::BTreeMap::new()
    } else {
        build_model_tokenizers(&request.tokenizer, &tokenizer)?
    };
    let token_accounting = record_model_token_accounting(
        tokenizer.clone(),
        model_tokenizers,
        request.tokenizer.apply_chat_template,
    );
    let request_materializer = request.transport.as_ref().map_or_else(
        || {
            Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer)
                as Arc<dyn aiperf_workloads::dataset::RequestMaterializer>
        },
        |transport| transport.request_materializer(),
    );
    let (endpoint_urls, transport_config, prepared_endpoints, source_factory): NativeEndpointExecutionParts<'_> = {
        let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) = &request.endpoint;
        let profile = default_prepared_endpoint_profile(profiles)?;
        let table_factory = Arc::new(NativePreparedEndpointTableFactory::new(
            registry.endpoints().clone(),
            profiles.clone(),
        ));
        let endpoint_resolver = match &request.dataset {
            NativeDatasetPlan::PreparedLinear(dataset) => {
                crate::phase::execute::plan::resident_dataset_source_resolver(
                    dataset.resident_endpoint_binding.as_ref(),
                    table_factory.as_ref(),
                )?
            }
            NativeDatasetPlan::StaticAccuracy(_) | NativeDatasetPlan::Agent(_) => {
                table_factory.coordinator_resolver()?
            }
            NativeDatasetPlan::Graph(_) => {
                anyhow::bail!("non-scheduled datasets are rejected before scheduled execution")
            }
        };
        (
            profile.config.urls.clone(),
            crate::request::turn_execution::ExecutionTransportPolicy {
                total_timeout_ns: profile.client.total_timeout_ns,
                ssl_verify: profile.client.ssl_verify,
                max_connect_retries: profile.client.max_connect_retries,
                connect_retry_backoff_ns: profile.client.connect_retry_backoff_ns,
                uds_path: profile.client.uds_path.clone(),
                proxy: profile.client.proxy.clone(),
                connection_reuse: profile.connection_reuse,
                session_header: profile.session_header.clone(),
                session_affinity_default: aiperf_workloads::agentx::scenario::http_session_affinity_default(
                    request.scenario.as_deref(),
                    request
                        .phases
                        .iter()
                        .any(|phase| matches!(phase, PhaseSpec::AgenticReplay { .. })),
                ),
                raw_capture: request.artifacts.raw_path.is_some(),
                trace_export: request.artifacts.trace,
            },
            Some(table_factory),
            Box::new(PreparedNativeConversationSourceFactory {
                endpoint_resolver,
                samplers: registry.samplers(),
                materializer: request_materializer.clone(),
                defer_grpc_operations: transport_factory.requires_grpc_operation_materializer(),
                ignore_trace_delays: request.ignore_trace_delays,
                end_conversation_on_truncation,
                cache_bust_media_uuids: matches!(
                    &request.dataset,
                    NativeDatasetPlan::PreparedLinear(dataset) if dataset.cache_bust_media_uuids
                ),
                // Coordinator and worker-group-entry paths read the process-global partition.
                worker_group_partition: None,
                // This factory serves the single-thread scheduled arm and the
                // up-front `inputs.json` generation, neither of which is ever
                // credit-driven: controller-owned routing builds its own
                // whole-corpus factory inside `execute_scheduled_pipeline`.
                whole_corpus_positions: false,
                // One sampler for the whole run: this factory is built here,
                // above the phase loop, so every phase draws from the cursor
                // the previous phase left behind instead of rebuilding it.
                run_sampler: RunScopedSampler::new(),
            }),
        )
    };
    let view = if let Some(accuracy) = accuracy.as_ref() {
        aiperf_workloads::dataset::ResidentDatasetView::full(accuracy.dataset.dataset().clone())
    } else {
        match &request.dataset {
            NativeDatasetPlan::PreparedLinear(dataset) => dataset.full_view(),
            NativeDatasetPlan::StaticAccuracy(_) => {
                bail!("evaluator dataset plan requires an accuracy evaluator")
            }
            // Agent runs admit sessions over their task corpus, not a resident
            // dataset; the shared scheduled plumbing gets an empty view no
            // agent phase reads.
            NativeDatasetPlan::Agent(_) => {
                crate::phase::agent::workload::empty_agent_dataset_view()?
            }
            NativeDatasetPlan::Graph(_) => {
                anyhow::bail!("non-scheduled datasets are rejected before scheduled execution")
            }
        }
    };
    // The scheduled census covers the run's resident dataset: the prepared
    // linear corpus, or the evaluator's dataset for accuracy runs. Agent runs
    // admit sessions over a task corpus, not a resident dataset — the census
    // coverage says so rather than claiming one.
    let census_dataset: Option<Arc<aiperf_workloads::dataset::Dataset>> = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => Some(dataset.dataset.clone()),
        NativeDatasetPlan::StaticAccuracy(_) => accuracy
            .as_ref()
            .map(|accuracy| accuracy.dataset.dataset().clone()),
        NativeDatasetPlan::Agent(_) => None,
        NativeDatasetPlan::Graph(_) => {
            anyhow::bail!("non-scheduled datasets are rejected before scheduled execution")
        }
    };
    // The scheduled engine's census publication mirrors the graph path's
    // bridge: same event writer, sequencer, anchor, and worker-group carrier.
    // Scheduled runs service admission/final only; a `capture_memory_inventory`
    // command there rejects as unavailable (`on_demand: None`).
    let memory = if sidecars.clock.is_virtual() {
        None
    } else {
        live_publisher
                .as_ref()
                .zip(sidecars.run_utc_anchor)
                .map(|(inputs, run_utc_anchor)| {
                    aiperf_workloads::input::dataset_input::ScheduledMemoryCensus {
                    publication: aiperf_workloads::scheduling::memory_inventory::MemoryInventoryPublication {
                        sink: Rc::new(
                            crate::capture::execute::live_presentation::LiveMemoryInventoryBridge::new(
                                crate::capture::execute::live_presentation::LiveMemoryInventoryBridgeConfig {
                                    events: inputs.events.clone(),
                                    sequencer: inputs.sequencer.clone(),
                                    benchmark_id: request.benchmark_id.clone(),
                                    clock: sidecars.clock.clone(),
                                    run_utc_anchor,
                                    artifact_dir: request.artifact_dir.clone(),
                                    owned_tree: inputs.owned_tree,
                                    live_sink: worker_group_live_sink.clone(),
                                },
                            ),
                        )
                            as Rc<dyn aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink>,
                        on_demand: None,
                    },
                    dataset: census_dataset,
                }
                })
    };
    // The oracle dataset manager's corpus summary (`dataset/dataset_manager.py`).
    // Agent runs admit over a task corpus, not this view, and stay quiet.
    if !matches!(&request.dataset, NativeDatasetPlan::Agent(_)) {
        let turns: usize = view
            .selected_positions()
            .filter_map(|position| view.metadata_at(position))
            .map(|metadata| metadata.turns.len())
            .sum();
        aiperf_core::oracle_log!(DatasetConfigured {
            sampling_strategy: view.sampling_strategy(),
            conversations: view.selected_positions().len(),
            turns,
        });
    }
    let resident_endpoint_binding = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => dataset.resident_endpoint_binding.clone(),
        NativeDatasetPlan::StaticAccuracy(_) | NativeDatasetPlan::Agent(_) => None,
        NativeDatasetPlan::Graph(_) => {
            anyhow::bail!("non-scheduled datasets are rejected before scheduled execution")
        }
    };
    // Side-channel subagent join-gate specs (empty for every non-agentic run),
    // carried alongside the composed dataset and threaded into the agentic phase
    // plan below.
    let (cache_bust_target, scheduled_cache_bust_target) = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => {
            (dataset.agentic_cache_bust_target, dataset.cache_bust_target)
        }
        _ => (None, None),
    };
    #[cfg(feature = "distributed")]
    let needs_marker_agreement = scheduled_cache_bust_target.is_some_and(|target| {
        target != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None
    }) && matches!(request.dispatch_mode, DispatchMode::Independent)
        && worker_group_partition.is_some();
    let agentic_trees = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => dataset.agentic_trees.clone(),
        _ => std::sync::Arc::default(),
    };
    let prefix_cache_lookup = PrefixCacheLookup::from_trees(agentic_trees.clone())?;
    let prefix_cache_totals;
    let agentic_lanes = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => dataset.agentic_lanes.clone(),
        _ => std::sync::Arc::default(),
    };
    // Cross-phase warmup handoff carrier, threaded into both agentic phase
    // instances. The legacy agentic lowerer creates the typed carrier
    // unconditionally (ordinary primer warmup hands the realized instance
    // graph to profiling too); every other dataset kind carries the empty
    // carrier no phase ever downcasts.
    let warmup_handoff = match &request.dataset {
        NativeDatasetPlan::PreparedLinear(dataset) => dataset.warmup_handoff.clone(),
        _ => aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
    };
    let default_output_tokens = if accuracy.is_some() {
        dataset_default_output_tokens(&view)?
    } else {
        match &request.dataset {
            NativeDatasetPlan::PreparedLinear(dataset) => dataset.default_output_tokens,
            NativeDatasetPlan::StaticAccuracy(_) => {
                anyhow::bail!("an accuracy evaluator requires an accuracy dataset")
            }
            // Agent sessions carry their own per-call output bound
            // (`agent.sampling.max_output_tokens`).
            NativeDatasetPlan::Agent(_) => 0,
            NativeDatasetPlan::Graph(_) => {
                anyhow::bail!("non-scheduled datasets are rejected before scheduled execution")
            }
        }
    };
    let co_located_credit_materializer = if transport_factory.requires_grpc_operation_materializer()
    {
        let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
            &request.endpoint;
        let table_factory =
            NativePreparedEndpointTableFactory::new(registry.endpoints().clone(), profiles.clone());
        Some(
            crate::phase::centralized::native_credit_materializer_factory(
                view.clone(),
                primary_model.clone(),
                request_materializer.clone(),
                tokenizer.clone(),
                default_output_tokens,
                matches!(
                    &request.dataset,
                    NativeDatasetPlan::PreparedLinear(dataset) if dataset.cache_bust_media_uuids
                ),
                resident_endpoint_binding.clone(),
                &table_factory,
            )?,
        )
    } else {
        None
    };

    let real_clock_anchor = sidecars.real_clock_anchor;
    let clock = sidecars.clock.clone();
    // An adaptive phase needs each completed turn's finished worker record fed
    // into its window sampler; the online dispatcher records per-token facts
    // worker-locally, so the coordinator sampler is otherwise starved.
    let wants_adaptive_record = request
        .phases
        .iter()
        .any(|phase| phase.common().adaptive_scale.is_some());

    // `workers == 1` uses the coordinator reactor. Multiple workers partition every
    // scheduled phase shape: request-bounded phases by budget and trace-driven
    // `user_centric`/`fixed_schedule` phases per conversation — INCLUDING static
    // accuracy: its per-record capture is pure `Send` data (a `problem_id` lookup
    // pushing a `CapturedResponse`), so each shard owns a capture processor over the
    // shared read-only associations and the disjoint captures concatenate at the
    // coordinator, which grades once on the main thread (the `!Send` Python evaluator
    // never crosses the spawn boundary). Co-located transports do not cross a
    // per-request thread boundary.
    // Sketch storage mode streams each record into a bounded accumulator and drops
    // it. The thread-per-core sharded path folds per shard — each worker owns its
    // own sketch accumulator, merged accumulator-to-accumulator at the join — so a
    // sketch run shards exactly like an exact run and coordinator memory stays
    // O(shards × sketch) rather than O(records). `sketch_mode` still gates the
    // finalize (fold vs ingest) and the distributed record-shipping guard below.
    let sketch_mode = matches!(
        metrics_config.storage_mode,
        aiperf_core::model::metrics::MetricsStorageMode::Sketch { .. }
    );
    // Every scheduled phase shape is shardable: rate-based phases partition the
    // request budget (`slice_phase_for_thread`), and the trace-driven
    // `user_centric`/`fixed_schedule` phases partition per conversation (each worker
    // owns a disjoint conversation subset via the injected two-level partition — the
    // enumeration filter in `NativeDatasetConversationSource` plus the partitioned
    // sampler). Static accuracy shards too: the `!Send` evaluator/grader stays on the
    // main thread, but the per-record CAPTURE is pure `Send` data, so each shard owns
    // a capture `AccuracyRecordProcessor` over the shared associations and the
    // disjoint captures concatenate at the coordinator for a single main-thread grade.
    // A controller child under `Centralized` executes the credits its
    // controller issues, which only the single-issuer pipeline
    // (`run_centralized`) can bind, at any local width: a lone worker hosts its
    // credits on this reactor through the same credit protocol.
    let is_controller_owned = matches!(request.dispatch_mode, DispatchMode::Centralized)
        && worker_group_partition.is_some();
    let shardable = request.workers > 1 || is_controller_owned;
    // Both arms converge on the same `captured` records + phase facts the
    // once-per-worker-group report tail below folds, so that tail stays written exactly once.
    // The accumulator that tail exports is created once here and populated inside the
    // branch that runs: the single-thread finalize folds/ingests into it directly (so
    // sketch mode drops records as it goes), the sharded arm ingests its merged shard
    // records. Created before the branch so both arms share the one instance.
    let mut accumulator = MetricsAccumulator::with_config(metrics_config.clone());
    // The report accumulator processes each retained run record exactly once.
    accumulator.set_warns_osl_mismatch(true);
    // Exact-fold folds each completed record into the exact accumulator and
    // drops the heavy per-record data mid-run. Computed once here like
    // `sketch_mode`: the single-thread arm reads it to build the capture and pick
    // the finalize, the sharded arm threads it onto `ShardedShared` so each shard
    // folds into its own store and streams its per-shard artifact lane, and the
    // distributed-shipping guard reads it below. `shardable` is recorded on
    // `ExactFoldInputs` for call-site clarity only and does not gate eligibility.
    // Heartbeat presence is probed from the env rather than the (file-truncating)
    // lane so this stays a pre-branch decision.
    // Python exports all loaded conversations, independent of which phases
    // dispatch them. Only the detected dataset type controls omission; live-reply
    // turns are formatted individually rather than projected from reply-spliced
    // wire bodies.
    let mut request = request;
    // Agent runs have no resident dataset to project into inputs.json.
    if matches!(&request.dataset, NativeDatasetPlan::PreparedLinear(dataset) if dataset.skip_inputs_json)
        || matches!(&request.dataset, NativeDatasetPlan::Agent(_))
    {
        request.artifacts.inputs_path = None;
    }
    let request = request;
    let drops_agentic_overflow_records =
        aiperf_workloads::agentx::scenario::scenario_drops_agentic_overflow_records(
            request.scenario.as_deref(),
        );
    let exact_fold = exact_fold_enabled_by_env()
        && exact_fold_eligible(ExactFoldInputs {
            sketch_mode,
            shardable,
            is_distributed: worker_group_partition.is_some(),
            has_accuracy: accuracy.is_some(),
            wants_adaptive_record,
            live_demand: None,
            wants_per_record_artifacts: wants_per_record_artifacts(&request.artifacts),
        });
    // Expose the selected memory path for operational diagnostics. On the
    // IN-PROCESS paths (single-worker and the sharded worker-group fold),
    // artifact bytes do not depend on this choice: error groups order by
    // completion either way. On DISTRIBUTED
    // cross-process runs the summary error-group ORDER does depend on it —
    // the fold path merges each worker group's thread-pinned first-seen
    // groups (completion order within each worker thread, concatenated in
    // fixed thread then worker-group order), which matches the group's
    // completion order only for single-thread groups, and the retained path
    // rebuilds groups in dispatch-slot order (the group set
    // and counts are identical — a labeled divergence). The oracle's ErrorTracker orders first-seen (tracker-update
    // order) including across its own distributed workers, so native's
    // per-group/controller merge ordering is an explicit departure from that
    // centralized first-seen order — qualified, not oracle-free: there is no
    // exact grouping-API counterpart, and the oracle pins no end_ns tie rule.
    tracing::debug!(
        exact_fold,
        shardable,
        sketch_mode,
        "record retention path selected"
    );
    // Static-accuracy terminal captures, collected by whichever arm runs: the
    // single-thread arm drains its one processor; the sharded arm concatenates the
    // per-shard captures. Graded once at finalize (order-independent by problem id).
    // Empty for a non-accuracy run.
    let mut accuracy_captures: Vec<CapturedResponse> = Vec::new();
    let branch_stats: crate::capture::execute::branch_stats::PhaseBranchSnapshots;
    // Each phase's lifecycle window, from whichever arm runs (single-thread
    // reports or merged shard outcomes); bounds the phase summaries.
    let phase_windows: Vec<crate::kernel::phase_window::PhaseWindowFact>;
    let run_utc_anchor = sidecars.run_utc_anchor;
    if let (Some(gpu_telemetry), Some(inputs)) =
        (sidecars.gpu_telemetry.as_ref(), live_publisher.as_ref())
    {
        gpu_telemetry.attach_live(crate::capture::gpu_telemetry::GpuLivePublisher::new(
            inputs,
            request.benchmark_id.clone(),
            run_utc_anchor,
            request.live_stats_interval,
        ));
    }
    let selected_output_capture;
    // Read the controller's authored-name map above the capture split. The
    // `!shardable` arm re-reads it below rather than reusing this value; the two
    // reads cannot disagree because the `OnceLock` install precedes execution and
    // the environment is immutable. Both arms retain the map without a lossy
    // metric-role projection. Names survive worker-group partitioning and thread
    // slicing unchanged. A nonempty carrier is authoritative: local budgets cannot
    // reconstruct its run-global bases.
    let capture_phase_ordinal_bases =
        crate::kernel::distributed_hooks::phase_ordinal_bases_from_env();
    let report_tail_throttled;
    let (captured, input_sessions, was_cancelled, has_warmup, start_ns, truncation_early_ends) =
        if !shardable {
            // The `!shardable` branch is reached only for a single-process
            // `workers == 1` run (any dataset, including static accuracy). All
            // `workers > 1` runs — accuracy included — shard above the transport, so
            // this branch's transport is always co-located on the coordinator
            // reactor; there is no per-request cross-thread transport hop. Under
            // `Centralized` this one issuer still routes every turn as a credit: the
            // dispatcher hosts the co-located sink's credits on this reactor, so
            // the run speaks the same credit protocol it does at any width.
            let routes_credits = matches!(request.dispatch_mode, DispatchMode::Centralized);
            let execution_backend = transport_factory.build(ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: clock.clone(),
                real_clock_anchor,
                base_urls: endpoint_urls.clone(),
                model: primary_model.clone(),
                transport: transport_config,
                prepared_endpoints,
                // Byte-native gRPC materializes through the co-located session
                // binding before the scheduled turn is reduced.
                credit_materializer: co_located_credit_materializer.clone(),
                virtual_worker_width: request.virtual_worker_width,
                // `workers == 1`: the co-located sink runs on the coordinator's own
                // reactor, so there is no distinct worker to name and the export's
                // one-worker `rust-0` is the truthful identity.
                worker_labels: None,
                // See the matching comment in `sharding.rs`: under
                // `use_server_token_count` the client-tokenized counts are
                // computed and then discarded by `into_record`, so withholding the
                // accounting here lets the sink's `Option` guard skip that work.
                token_accounting: (!metrics_config.use_server_token_count)
                    .then(|| token_accounting.clone()),
                // Tag published media URLs at dispatch when a content server serves
                // this run; `None` keeps media inline and untouched.
                content_server_base: content_server_media_base(&request)?,
            })?;
            let start_ns = crate::kernel::worker_group_origin::run_origin_now_ns(&clock)?;
            selected_output_capture = sidecars.selected_outputs(
                &request,
                start_ns,
                metrics_config.clone(),
                aiperf_results::records::selected_outputs::FragmentPresence::Present,
            )?;
            // The worker-group live session was created once by the caller and is
            // shared by every engine arm; never construct a second one here.
            let worker_group_live = worker_group_live_sink.clone().map(|sink| {
                crate::capture::execute::worker_group_live::WorkerGroupLiveObserver::new(
                    sink,
                    crate::capture::execute::live_presentation::LiveTimeline::new(run_utc_anchor),
                    metrics_config.run_capabilities,
                )
            });
            if let (Some(gpu_telemetry), Some(observer)) =
                (sidecars.gpu_telemetry.as_ref(), worker_group_live.as_ref())
            {
                attach_worker_group_gpu_live(
                    gpu_telemetry,
                    observer.sink(),
                    run_utc_anchor,
                    &request,
                );
            }
            // Streaming per-record artifact lane: only the exact-fold path, which
            // drops each record mid-run, needs it — the retain path still uses the batch
            // writers in the tail. Built here so it truncates its files before dispatch;
            // returns `None` when exact-fold is off or no records/raw/CSV artifact is
            // requested. Its parent dirs are created eagerly (before `create_run_artifacts`
            // in the async block), matching the batch writers' own dir creation.
            let lane_paths = if exact_fold {
                RecordLanePaths {
                    records: request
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
                    raw: request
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
                    records_csv: request
                        .artifacts
                        .records_csv_path
                        .as_ref()
                        .map(|path| artifact_path(&request.artifact_dir, path, "records_csv_path"))
                        .transpose()?,
                    records_parquet: request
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
                    // outputs.json streams through the lane at completion.
                    outputs: if selected_output_capture.is_some() {
                        None
                    } else {
                        sidecars.outputs_artifact(&request, start_ns)?
                    },
                    include_trace: request.artifacts.trace,
                }
            } else {
                crate::kernel::output_worker::RecordLanePaths::default()
            };
            let request_checkpoint =
                sidecars.request_checkpoint_capture(&request, start_ns, metrics_config.clone())?;
            // outputs.json streams through the lane, so exact-fold folds
            // and drops the model output text at completion rather than retaining it.
            let PreparedCaptureService {
                capture,
                dispatcher,
                reports,
            } = match CaptureService::build(CaptureServiceRequest {
                request_checkpoint,
                output_worker: sidecars.output_worker.clone(),
                selected_outputs: selected_output_capture.clone(),
                profile_contract: request.artifacts.profile_contract.unwrap_or_default(),
                clock: clock.clone(),
                origin_ns: start_ns,
                metrics_config: metrics_config.clone(),
                policy: RunCapturePolicy {
                    is_raw_enabled: request.artifacts.raw_path.is_some(),
                    // Every live fan-out consumer reads the retained path's live
                    // copy; without one, an adaptive run (never exact-fold) starves
                    // the duplex live publisher and the worker-group live sink.
                    needs_live_record: live_sink.is_some()
                        || live_publisher.is_some()
                        || worker_group_live.is_some(),
                    needs_adaptive_record: wants_adaptive_record,
                    is_exact_fold: exact_fold,
                    drops_agentic_overflow_records,
                },
                // Worker group processes select the autonomous issuer from the
                // environment; single-process execution uses direct issuance.
                issuance: crate::kernel::distributed_hooks::issuance_authority_from_env(),
                phase_ordinal_bases: capture_phase_ordinal_bases.clone(),
                lane_paths,
                execution_backend: execution_backend.clone(),
                model: primary_model.clone(),
                // `workers == 1` has no distinct worker thread to name.
                worker_label: None,
                prefix_cache_lookup: prefix_cache_lookup.clone(),
            }) {
                Ok(prepared) => prepared,
                Err(error) => {
                    return cleanup_failed_capture_service(
                        &execution_backend,
                        selected_output_capture.as_ref(),
                        error,
                    )
                    .await;
                }
            };
            if let Some(accuracy) = &accuracy {
                capture.attach_accuracy_processor(accuracy.processor.clone());
            }
            let execution_result = async {
            execution_backend.set_run_origin(start_ns)?;
            // Build one worker-local observer per execution worker from the single
            // resolved metrics configuration; token accumulation moves off the
            // coordinator onto each worker's core.
            reports.start()?;

            let mut shared_resources = native_scheduled_resources(&request.phases);
            shared_resources.marker_frontiers =
                aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(
                    request.phases.len(),
                    1,
                    cancellation.clone(),
                );
            #[cfg(feature = "distributed")]
            if needs_marker_agreement {
                let partition =
                    worker_group_partition.context("marker agreement has no admitted partition")?;
                let agreement = registry
                    .distributed_hooks()
                    .context("marker agreement hook is unavailable")?
                    .resolve_marker_floors(
                        &request.benchmark_id,
                        1,
                        cancellation
                            .clone()
                            .context("marker agreement has no run cancellation")?,
                    )
                    .await?;
                shared_resources.marker_frontiers.configure_common(
                    agreement,
                    partition.worker_group_count(),
                    partition.worker_group_id(),
                    1,
                )?;
            }
            shared_resources.run_utc_anchor = run_utc_anchor;
            // Engine-local adaptive phases run here (`workers == 1`); publish
            // their measurement windows on the same reliable event channel.
            shared_resources.adaptive_live = live_publisher.as_ref().map(|inputs| {
                crate::phase::execute::adaptive_live::AdaptiveLivePublisher::new(
                    inputs.events.clone(),
                    inputs.sequencer.clone(),
                    request.benchmark_id.clone(),
                )
            });
            let on_failure = OnFailure::scheduled_or_default(request.failure_policy);
            // User-centric, fixed-schedule, and agentic-replay phases warn and
            // stay resilient when `abort` is requested; request-rate/concurrency
            // scheduled phases are the only phases that honor it.
            if on_failure.is_abort()
                && request.phases.iter().any(|phase| {
                    matches!(
                        phase,
                        PhaseSpec::UserCentric { .. }
                            | PhaseSpec::FixedSchedule { .. }
                            | PhaseSpec::AgenticReplay { .. }
                    )
                })
            {
                tracing::warn!(
                    "failure_policy=abort is honored only for request-rate/concurrency scheduled \
                 phases; user_centric and fixed_schedule phases in this run stay resilient"
                );
            }

            let mut plans = Vec::with_capacity(request.phases.len());
            let (worker_group_id, worker_groups) = worker_group_partition
                .map(|partition| (partition.worker_group_id(), partition.worker_group_count()))
                .unwrap_or((0, 1));
            let url_cursor = RunUrlCursor::new(endpoint_urls.len(), worker_group_id as usize);
            // The dataset draw frontier is the per-phase count of prior
            // sampler-consuming draws: a controller child's env carries the
            // controller's bases; a lone process computes them from its
            // (global == local) phase budgets, excluding fixed-schedule
            // budgets, which replay a trace without advancing the sampler.
            // A position-addressed shard then enters each phase at
            // `base + worker_group_id`, continuing the single issuer's cursor
            // across the boundary.
            let env_draw_bases =
                aiperf_core::model::distributed::phase_draw_bases_from_env();
            let phase_draw_bases = if env_draw_bases.is_empty() {
                let stops = request
                    .phases
                    .iter()
                    .map(crate::phase::sharded_scheduled::PhaseDrawStop::from)
                    .collect::<Vec<_>>();
                // A lone process counts only sampler-consuming phases: an
                // authored fixed schedule replays its trace and never advances
                // the sampler, so its budget stays out of the draw base.
                let (turn_counts, full_pass_count, turn_order_known) =
                    scheduled_draw_base_view_inputs(&request.dataset, &view);
                crate::phase::sharded_scheduled::compute_phase_draw_bases(
                    &stops,
                    turn_counts.as_deref(),
                    full_pass_count,
                    turn_order_known,
                )?
            } else {
                env_draw_bases
            };
            let mut profiling_index = 0usize;
            // The lone worker of this worker group is grid position
            // `worker_group_id` of `worker_groups`.
            let agent_services = agent_inputs
                .as_ref()
                .map(|inputs| {
                    crate::phase::agent::workload::AgentWorkerServices::build(
                        inputs,
                        worker_group_id as usize,
                        worker_groups as usize,
                        &clock,
                    )
                })
                .transpose()?;
            // This is the single-thread (`workers == 1`) execution path, so the
            // duplex `--execute-v2` session's shared, process-wide
            // `Arc<Sequencer>` can be handed directly to a `LivePublisherHandle`
            // built on this same thread without any cross-thread aggregation
            // concern. The thread-per-core sharded path (`sharding.rs`) does NOT
            // do this -- see the comment at its own `LiveFanout::new` call site.
            let live_publisher_handle = live_publisher.as_ref().map(|inputs| {
                crate::capture::execute::live_publisher::LivePublisherHandle::new(
                    inputs.events.clone(),
                    clock.clone(),
                    run_utc_anchor,
                    request.live_stats_interval,
                    request.benchmark_id.clone(),
                    inputs.sequencer.clone(),
                    metrics_config.clone(),
                )
            });
            // Build the live fan-out once for this run: all consumers in one table.
            let fanout: Option<Rc<crate::capture::execute::live_fanout::LiveFanout>> =
                if live_sink.is_some()
                    || live_publisher_handle.is_some()
                    || worker_group_live.is_some()
                {
                    Some(Rc::new(
                        crate::capture::execute::live_fanout::LiveFanout::new(
                            live_sink.clone(),
                            None, // record_lane — exact-fold only, constructed below
                            None, // adaptive — fed through AdaptiveSamplerRecordProcessor
                            live_publisher_handle,
                            // shard_live — the thread-per-core sharded path's live-metrics
                            // slot; this is the single-thread (`workers == 1`) path, which
                            // uses `live_publisher_handle` directly instead.
                            None,
                            worker_group_live.clone(),
                            clock.clone(),
                            start_ns,
                        ),
                    ))
                } else {
                    None
                };
            for (phase_index, phase) in request.phases.iter().enumerate() {
                let profiling_idx = if phase.common().exclude_from_results {
                    None
                } else {
                    let idx = profiling_index;
                    profiling_index += 1;
                    Some(idx)
                };
                let mut plan = if let Some(services) = agent_services.as_ref() {
                    build_agent_phase_plan(
                        phase_index,
                        request.authored_phase_indices[phase_index],
                        phase,
                        phase_seamless_to_next(&request.phases, phase_index),
                        rng_root,
                        rng_root,
                        clock.clone(),
                        start_ns,
                        &endpoint_urls,
                        &shared_resources,
                        services,
                        None,
                    )?
                } else {
                    build_native_scheduled_phase_plan_with_source_factory(
                        phase_index,
                        profiling_idx,
                        request.authored_phase_indices[phase_index],
                        phase,
                        phase_seamless_to_next(&request.phases, phase_index),
                        &view,
                        &primary_model,
                        default_output_tokens,
                        dataset_rng_root,
                        rng_root,
                        // Single-issuer path: cancellation draws from the run
                        // root itself, matching the oracle's global-root stream
                        // (the per-shard split lives only in execute::sharding).
                        rng_root,
                        source_factory.as_ref(),
                        tokenizer.clone(),
                        clock.clone(),
                        start_ns,
                        &request.benchmark_id,
                        &request.artifact_dir,
                        &endpoint_urls,
                        &shared_resources,
                        wants_adaptive_record
                            .then(|| capture.clone() as Rc<dyn AdaptiveTerminalRecordSource>),
                        on_failure,
                        cache_bust_target,
                        scheduled_cache_bust_target,
                        agentic_trees.clone(),
                        agentic_lanes.clone(),
                        warmup_handoff.clone(),
                        // The unsharded path materializes on its single co-located
                        // sink; there is no worker to defer to.
                        false,
                        phase_draw_bases
                            .get(phase.common().name.as_str())
                            .copied()
                            .unwrap_or(0) as u64,
                        None,
                        // Single-thread path: one issuer per process. A worker
                        // group process at `workers == 1` still scopes its
                        // user-centric ids to its own residue class, matching
                        // the process-global partition the source draws from.
                        worker_group_partition.unwrap_or_default(),
                        // Single-issuer path: every user-centric phase of the
                        // run still gets its own residue of the phase axis, so
                        // a second user-centric phase cannot re-issue the
                        // first phase's session correlation ids.
                        user_centric_phase_scope(&request.phases, phase_index),
                    )?
                };
                plan.ancillary.url_selector = url_cursor
                    .as_ref()
                    .map(|cursor| Box::new(cursor.clone()) as Box<dyn aiperf_workloads::timing::UrlSelector>);
                let identity = phase_identity_from_spec(
                    phase,
                    phase_index,
                    request.authored_phase_indices[phase_index],
                    profiling_idx,
                );
                let record_processor: Rc<dyn TurnRecordProcessor> =
                    Rc::new(CapturePhaseProcessor {
                        capture: capture.clone(),
                        phase: metrics_phase(phase)?,
                        // The processor owns one copy; the phase's sidecars take
                        // the same identity below.
                        identity: identity.clone(),
                        has_credit_timestamp: plan.workload.has_credit_timestamps(),
                        fanout: fanout.clone(),
                    });
                let mut record_processors = vec![record_processor];
                if !phase.common().exclude_from_results
                    && let Some(accuracy) = accuracy.as_ref()
                {
                    let processor: Rc<dyn TurnRecordProcessor> = accuracy.processor.clone();
                    record_processors.push(processor);
                }
                plan = plan.with_record_processors(record_processors);
                let phase_sidecars = compose_phase_sidecars(
                    phase,
                    &identity,
                    phase_index + 1 == request.phases.len(),
                    sidecars,
                    request.sidecars.server_metrics()?,
                    cancellation.clone(),
                )?;
                // Extend, never replace: an agent phase already carries its
                // environment sidecar.
                plan.sidecars.extend(phase_sidecars);
                // The coordinator's per-run `CollectorObserver`/`NativeMetricsObserver`
                // retention is dead work on the runner path: the native-v2 report is
                // rebuilt from the drained per-worker records, and the only value the
                // coordinator report supplies is per-turn `issued_offset_ns`, which
                // comes from the runtime's own `DetailedSchedule` (gated separately by
                // timing-record capture), not from these observers. Drop the discarded
                // full-record retention and keep the coordinator native metrics
                // aggregate-only so we do not accumulate a per-request record graph
                // that is never read.
                plan = plan
                    .with_performance_record_capture(false)
                    .with_native_metric_record_dimensions(false)
                    // The only value read off the phase's per-turn timing rows
                    // is `(uuid, issued_offset_ns)`; the conversation and
                    // session identities are copied per request and never read.
                    .with_timing_record_identities(false)
                    .with_credit_dispatch(routes_credits);
                plans.push(plan);
            }

            create_run_artifacts(&request, true)?;
            sidecars.activate_telemetry_streaming(&request.artifact_dir)?;
            sidecars.activate_live_streaming().await;

            let observer: Rc<dyn PhaseObserver> = match &fanout {
                Some(fanout) => fanout.clone(),
                None => Rc::new(NoopPhaseObserver),
            };
            let phased =
                aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases_with_cancellation(
                    plans,
                    clock.clone(),
                    dispatcher,
                    observer,
                    aiperf_results::metrics::native_report_observer_factory(),
                    cancellation.clone(),
                    memory,
                )
                .await;
            let phased = finalize_abort_sidecars(phased, &request, sidecars).await?;
            // Cancelled warmup has no profiling report, but still owns records
            // that must pass through ordinary reporting and finalization.
            ensure!(
                phased
                    .reports
                    .iter()
                    .any(|report| report.kind == PhaseKind::Profiling)
                    || phased.phases.iter().any(|phase| phase.was_cancelled),
                "phase runtime completed without a profiling report"
            );
            Ok(phased)
        }
        .await;
            // Drain each worker observer's records before shutting the workers down; on
            // the failure path the report is discarded, so an empty drain is fine.
            // Fold-and-drop modes (sketch or exact-fold) already folded and dropped every
            // completed record as it streamed (the worker moved each out of its observer),
            // so skip the drain — materializing that Vec would reintroduce the O(records)
            // peak.
            let sealed = reports.seal_reports().await;
            if let Some(worker_group_live) = &worker_group_live {
                worker_group_live.finish(clock.now_ns().saturating_sub(start_ns));
            }
            let execution_result =
                finish_with_shutdown(execution_result, sealed, "scheduled report seal");
            let folds_records = sketch_mode || exact_fold;
            let drained = if execution_result.is_ok() && !folds_records {
                execution_backend.drain_records(capture.clock.now_ns())
            } else {
                Ok(Vec::new())
            };
            let shutdown = execution_backend.shutdown().await;
            // Native output is a separate obligation: always await its real finish,
            // including when execution failed, before returning or shipping artifacts.
            let native_output = capture.finish_record_lane().await;
            let execution_result =
                finish_with_shutdown(execution_result, shutdown, "execution backend");
            let execution_result = finish_with_shutdown(
                execution_result,
                native_output.map(|_| ()),
                "ordinary output",
            );
            let phased = match execution_result {
                Ok(phased) => phased,
                Err(error) => {
                    let selected_result = if let Some(selected) = &selected_output_capture {
                        selected.abort();
                        match selected.close_shard() {
                            Ok(pending) => pending.drain().await.map(|_| ()).map_err(Into::into),
                            Err(error) => Err(error.into()),
                        }
                    } else {
                        Ok(())
                    };
                    return finish_with_shutdown(Err(error), selected_result, "selected output");
                }
            };
            let drained = drained?;
            let issued_times = phased
                .reports
                .iter()
                .flat_map(|report| report.report.turns.iter())
                .map(|turn| (turn.uuid, turn.issued_offset_ns))
                .collect::<HashMap<_, _>>();
            // Single-thread finalize: a fold-and-drop mode folded each record into the
            // capture's streaming accumulator as the run streamed and dropped it (only
            // errored records retained for error grouping); merge that into the report
            // `accumulator`. Sketch merges a bounded t-digest partition; exact-fold merges
            // a dense EXACT accumulator whose rows already sit at their absolute
            // `request_index` slots, so the merged report is byte-identical to the retain
            // path's dispatch-order re-ingest. The retain path keeps the full record Vec
            // and ingests it.
            let captured = if folds_records {
                // All accepted native rows have their actual finish receipt above.
                let (streamed, errored) = capture.take_streamed();
                accumulator.merge(&streamed).map_err(|error| {
                    anyhow!("merging streamed fold-and-drop accumulator: {error}")
                })?;
                errored
            } else {
                let captured = capture.finish(&issued_times, drained)?;
                for record in &captured {
                    accumulator.process_record(&record.ingest);
                }
                captured
            };
            prefix_cache_totals = capture.prefix_cache_totals(&captured)?;
            // inputs.json is a projection of the resident dataset, formatted through the
            // same session materializer dispatch uses. Generating it here — rather than
            // harvesting each dispatched turn's canonical payload off the reply path —
            // keeps the request body from crossing the execution hop on every request,
            // where under `Centralized` it lands on the single coordinator thread.
            let input_sessions = if request.artifacts.inputs_path.is_some() {
                build_up_front_input_sessions(
                    &view,
                    source_factory.as_ref(),
                    &primary_model,
                    default_output_tokens,
                    rng_root,
                    tokenizer.clone(),
                )?
            } else {
                Vec::new()
            };
            let was_cancelled = phased.phases.iter().any(|phase| phase.was_cancelled);
            let has_warmup = phased
                .reports
                .iter()
                .any(|report| report.kind == PhaseKind::Warmup);
            // Drain the single-thread accuracy processor (the one registered on the
            // profiling phase above); `Vec::new` for a non-accuracy run. Graded at finalize.
            if let Some(accuracy) = accuracy.as_ref() {
                accuracy_captures = accuracy.processor.take_captures()?;
            }
            phase_windows = phased
                .phases
                .iter()
                .map(crate::kernel::phase_window::PhaseWindowFact::from_stats)
                .collect();
            branch_stats =
                crate::capture::execute::branch_stats::PhaseBranchSnapshots::from_reports(
                    &phased.reports,
                )?;
            report_tail_throttled = execution_backend.report_tail_throttled();
            (
                captured,
                input_sessions,
                was_cancelled,
                has_warmup,
                start_ns,
                crate::runtime::execute::truncation_early_end_counts(
                    &phased.phases,
                    end_conversation_on_truncation,
                ),
            )
        } else {
            // `shardable` means workers > 1, or a controller child at any width. A
            // static-accuracy run shards
            // too: each shard captures its own terminal responses over the shared
            // associations, concatenated into `accuracy_captures` for a single main-thread
            // grade.
            // `exact_fold` may be true here (a metrics-only sharded run selects it); each
            // worker capture then folds into its own exact accumulator with a LOCAL-dense
            // fold ordinal, and the coordinator merges those dense stores via `append_store`
            // below. Consumers requiring retained records keep `exact_fold` false.
            // Once-per-worker-group on the main thread, before the worker threads spawn.
            create_run_artifacts(&request, true)?;
            // Normalize before constructing origins or spawning workers. With no
            // embedding source, one real-clock coordinator listener owns signals;
            // its guard covers sharded phase execution and phase finalization.
            let (cancellation, _signal_guard) =
                crate::phase::sharded_scheduled::prepare_sharded_cancellation(
                    clock.is_virtual(),
                    // Clone: the caller's cancellation authority stays usable by the
                    // common post-execution drain report below; the normalized
                    // sharded token shares the same underlying cancellation state.
                    cancellation.clone(),
                )?;
            // The normalized source may be newly owned here (no embedding source).
            if let (Some(server_metrics), Some(cancellation)) =
                (sidecars.server_metrics.as_ref(), cancellation.as_ref())
            {
                server_metrics.observe_cancellation(cancellation.clone());
            }
            sidecars.activate_telemetry_streaming(&request.artifact_dir)?;
            sidecars.activate_live_streaming().await;
            let start_ns = crate::kernel::worker_group_origin::run_origin_now_ns(&clock)?;
            selected_output_capture = sidecars.selected_outputs(
                &request,
                start_ns,
                metrics_config.clone(),
                aiperf_results::records::selected_outputs::FragmentPresence::Absent,
            )?;
            // The shared worker-group live session arrives as the
            // `worker_group_live_sink` parameter (created once by the caller).
            if let (Some(gpu_telemetry), Some(sink)) = (
                sidecars.gpu_telemetry.as_ref(),
                worker_group_live_sink.as_ref(),
            ) {
                attach_worker_group_gpu_live(gpu_telemetry, sink.clone(), run_utc_anchor, &request);
            }
            let worker_group_live = matches!(request.dispatch_mode, DispatchMode::Centralized)
                .then(|| {
                    worker_group_live_sink.as_ref().map(|sink| {
                        crate::capture::execute::worker_group_live::WorkerGroupLiveObserver::new(
                            sink.clone(),
                            crate::capture::execute::live_presentation::LiveTimeline::new(
                                run_utc_anchor,
                            ),
                            metrics_config.run_capabilities,
                        )
                    })
                })
                .flatten();
            // The two-level grid: this process is worker group `worker_group_id` of `worker_groups`
            // (`AIPERF_WORKER_GROUP_ID`/`_COUNT`, default the lone `(0, 1)`), sub-divided into
            // `workers` thread-per-core workers.
            let (worker_group_id, worker_groups) = worker_group_partition
                .map(|partition| (partition.worker_group_id(), partition.worker_group_count()))
                .unwrap_or((0, 1));
            // A controller child already carries the global phase ordinal bases in the
            // env; a lone process computes them from its (global == local) phase
            // budgets so profiling ordinals never collide with warmup's `[0, W)` block.
            // The bases were resolved once above the shard split, so this arm and
            // the `!shardable` arm cannot disagree about them.
            let env_bases = capture_phase_ordinal_bases;
            let env_draw_bases = aiperf_core::model::distributed::phase_draw_bases_from_env();
            let phase_ordinal_bases = if env_bases.is_empty() {
                crate::phase::sharded_scheduled::compute_phase_ordinal_bases(&request.phases)?
            } else {
                env_bases
            };
            let phase_draw_bases = if env_draw_bases.is_empty() {
                let stops = request
                    .phases
                    .iter()
                    .map(crate::phase::sharded_scheduled::PhaseDrawStop::from)
                    .collect::<Vec<_>>();
                // The draw frontier counts only sampler-consuming phases: an
                // authored fixed schedule replays its trace and never advances
                // the sampler.
                let (turn_counts, full_pass_count, turn_order_known) =
                    scheduled_draw_base_view_inputs(&request.dataset, &view);
                crate::phase::sharded_scheduled::compute_phase_draw_bases(
                    &stops,
                    turn_counts.as_deref(),
                    full_pass_count,
                    turn_order_known,
                )?
            } else {
                env_draw_bases
            };
            // Worker threads share a concrete prepared-endpoint table factory and each
            // derives its own `Rc` resolver.
            let table_factory = {
                let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
                    profiles,
                ) = &request.endpoint;
                Arc::new(NativePreparedEndpointTableFactory::new(
                    registry.endpoints().clone(),
                    profiles.clone(),
                ))
            };
            // Built once per worker group, on the main thread, before any worker thread
            // spawns (worker threads are spawned only after `run_sharded_scheduled`
            // receives this already-fully-built `Arc<ShardedShared>`), from the
            // worker-group-local (not-yet-thread-sliced) phase specs: the number of
            // worker threads this run spawns.
            let effective_workers = crate::phase::sharded_scheduled::admitting_workers(
                &request.phases,
                request.workers as u32,
                worker_groups,
                request.dispatch_mode,
            );
            // Cross-shard live-metrics channel (`super::sharded_live`): built only when
            // this run carries a duplex live-metrics consumer at all. The sender half is
            // cloned into `ShardedShared` for every shard thread; the receiver half is
            // handed to `run_sharded_scheduled`'s coordinator loop below for
            // `Independent` dispatch, and to
            // `drive_centralized_live` (beside the single issuer loop) for a
            // local `Centralized` run with a live publisher.
            let is_stall_sampling_enabled = !clock.is_virtual()
                && aiperf_workloads::timing::phase::progress_stall_config()?.timeout_ns > 0
                && matches!(request.dispatch_mode, DispatchMode::Independent);
            let (live_heartbeat_tx, live_heartbeat_rx) = if live_publisher.is_some()
                || is_stall_sampling_enabled
                || worker_group_live_sink.is_some()
            {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };
            // Lifecycle diagnostics have a separate, transition-only channel:
            // their correctness must not depend on a live UI consumer or cadence.
            let (diagnostics_tx, diagnostics_rx) =
                if matches!(request.dispatch_mode, DispatchMode::Centralized) {
                    (None, None)
                } else {
                    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                    (Some(tx), Some(rx))
                };
            #[cfg(feature = "otel")]
        let native_otel_workers = sidecars
            .native_otel
            .as_ref()
            .map(crate::capture::execute::otel_stream::NativeOtelLiveStreamingRun::take_worker_producers)
            .transpose()?
            .map(Arc::new);
            #[cfg(feature = "mlflow")]
            let native_mlflow_phase_aggregator = sidecars
                .native_mlflow
                .as_ref()
                .map(crate::capture::execute::mlflow_stream::NativeMlflowLiveRun::phase_aggregator);
            // `effective_workers` (from `admitting_workers` above) is the spawned
            // thread count: it clamps to the smallest statically-thread-split cap
            // (e.g. `UserCentric::users`) run-wide BEFORE any worker thread spawns, so
            // a run authoring fewer users than `workers` spawns exactly that many
            // threads instead of over-subscribing through `slice_phase_for_thread`'s
            // per-thread floor. See `admitting_workers`'s doc for the full rationale.
            let mut fixed_schedule_origins = std::collections::HashMap::new();
            if matches!(request.dispatch_mode, DispatchMode::Independent) {
                for (phase_index, phase) in request.phases.iter().enumerate() {
                    if let PhaseSpec::FixedSchedule {
                        auto_offset,
                        start_offset,
                        end_offset,
                        ..
                    } = phase
                    {
                        let phase_view =
                            view.filter_first_turn_window(*start_offset, *end_offset)?;
                        let schedule_zero_ms = if *auto_offset {
                            let mut zero: Option<f64> = None;
                            for position in phase_view.sampleable_positions() {
                                let Some(first_turn) = phase_view
                                    .conversation_at(position)
                                    .and_then(|conversation| conversation.turns.first())
                                else {
                                    continue;
                                };
                                let Some(timestamp) = first_turn.timestamp_ms else {
                                    bail!("fixed-schedule first turn missing timestamp_ms");
                                };
                                ensure!(
                                    timestamp.is_finite(),
                                    "fixed-schedule first turn has non-finite timestamp_ms"
                                );
                                zero =
                                    Some(zero.map_or(timestamp, |current| current.min(timestamp)));
                            }
                            Some(zero.ok_or_else(|| anyhow!("no fixed-schedule conversations"))?)
                        } else {
                            None
                        };
                        fixed_schedule_origins.insert(
                            phase_index,
                            aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin::new(
                                effective_workers as usize,
                                schedule_zero_ms,
                                cancellation.clone(),
                            ),
                        );
                    }
                }
            }
            let marker_frontiers =
                aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(
                    request.phases.len(),
                    if matches!(request.dispatch_mode, DispatchMode::Centralized) {
                        1
                    } else {
                        effective_workers as usize
                    },
                    cancellation.clone(),
                );
            #[cfg(feature = "distributed")]
            if needs_marker_agreement {
                let partition =
                    worker_group_partition.context("marker agreement has no admitted partition")?;
                let agreement = registry
                    .distributed_hooks()
                    .context("marker agreement hook is unavailable")?
                    .resolve_marker_floors(
                        &request.benchmark_id,
                        effective_workers,
                        cancellation
                            .clone()
                            .context("marker agreement has no run cancellation")?,
                    )
                    .await?;
                marker_frontiers.configure_common(
                    agreement,
                    partition.worker_group_count(),
                    partition.worker_group_id(),
                    effective_workers,
                )?;
            }
            let shared = Arc::new(ShardedShared {
                output_worker: sidecars
                    .output_worker
                    .clone()
                    .context("scheduled shards lack their run-owned output worker")?,
                connect_backoff_notice: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                cancellation: cancellation.clone(),
                diagnostics_tx,
                fixed_schedule_origins,
                marker_frontiers,
                transport_factory: transport_factory.clone(),
                table_factory,
                resident_endpoint_binding,
                samplers: registry.samplers().clone(),
                dataset: view.clone(),
                cache_bust_target,
                scheduled_cache_bust_target,
                cache_bust_media_uuids: matches!(
                    &request.dataset,
                    NativeDatasetPlan::PreparedLinear(dataset) if dataset.cache_bust_media_uuids
                ),
                agentic_trees: agentic_trees.clone(),
                prefix_cache_lookup: prefix_cache_lookup.clone(),
                agentic_lanes: agentic_lanes.clone(),
                warmup_handoff: warmup_handoff.clone(),
                agent: agent_inputs.clone(),
                primary_model: primary_model.clone(),
                metrics_config: metrics_config.clone(),
                request_checkpoint: sidecars.request_checkpoint_capture(
                    &request,
                    start_ns,
                    metrics_config.clone(),
                )?,
                live_stats_interval: request.live_stats_interval,
                tokenizer: tokenizer.clone(),
                token_accounting: token_accounting.clone(),
                endpoint_urls: endpoint_urls.clone(),
                transport_config: transport_config.clone(),
                request_materializer,
                default_output_tokens,
                dataset_rng_root,
                rng_root,
                phases: request.phases.clone(),
                authored_phase_indices: request.authored_phase_indices.clone(),
                benchmark_id: request.benchmark_id.clone(),
                artifact_dir: request.artifact_dir.clone(),
                raw_enabled: request.artifacts.raw_path.is_some(),
                drops_agentic_overflow_records,
                // per-shard artifact lanes: the shards stream these when exact-fold
                // is selected; the coordinator concatenates them at finalize.
                profile_contract: request.artifacts.profile_contract.unwrap_or_default(),
                records_path: request.artifacts.records_path.clone(),
                raw_path: request.artifacts.raw_path.clone(),
                records_csv_path: request.artifacts.records_csv_path.clone(),
                records_parquet_path: request.artifacts.records_parquet_path.clone(),
                // Relative path: each shard maps it under its own `.shard-<id>/` dir.
                // `outputs_artifact` is `Some` exactly when `outputs_path` is.
                outputs: if selected_output_capture.is_some() {
                    None
                } else {
                    request
                        .artifacts
                        .outputs_path
                        .clone()
                        .zip(sidecars.outputs_artifact(&request, start_ns)?)
                        .map(|(path, resolved)| OutputsArtifact {
                            path,
                            wall_clock: resolved.wall_clock,
                        })
                },
                selected_outputs: selected_output_capture
                    .as_ref()
                    .map(|capture| capture.worker_input()),
                include_trace: request.artifacts.trace,
                // The records lane's rich `trace_data` projection shares the run's
                // one anchor; Virtual when the clock is virtual or records+trace is
                // not requested (the projection is then never read).
                records_wall_clock: sidecars.records_wall_clock(&request, start_ns)?,
                wants_adaptive_record,
                content_server_base: content_server_media_base(&request)?,
                #[cfg(feature = "otel")]
                native_otel_workers,
                #[cfg(feature = "mlflow")]
                native_mlflow_phase_aggregator,
                // Static-accuracy associations, shared read-only across the shards; each
                // builds its own capture processor over them.
                accuracy_associations: accuracy
                    .as_ref()
                    .map(|accuracy| accuracy.dataset.associations()),
                exact_fold,
                on_failure: OnFailure::scheduled_or_default(request.failure_policy),
                real_clock_anchor,
                start_ns,
                worker_group_id,
                worker_groups,
                workers: effective_workers,
                phase_ordinal_bases,
                phase_draw_bases,
                dispatch_mode: request.dispatch_mode,
                ignore_trace_delays: request.ignore_trace_delays,
                end_conversation_on_truncation,
                live_heartbeat_tx,
                has_live_presentation: live_publisher.is_some(),
                worker_group_live: worker_group_live.clone(),
            });
            // The side-channel sidecars, built on the main thread (a worker thread
            // never scrapes telemetry). `Centralized` attaches each full phase set
            // directly. `Independent` proxies server-metrics, network-latency,
            // and server-profiler phase boundaries to this reactor; GPU
            // collection retains its whole-run ownership and cannot overlap
            // stateful phases.
            let phase_count = request.phases.len();
            let identities = phase_identities(&request.phases, &request.authored_phase_indices);
            let phase_sidecars = |sharded: bool| -> Result<
                aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets,
            > {
                request
                    .phases
                    .iter()
                    .enumerate()
                    .map(|(phase_index, phase)| {
                        if sharded {
                            compose_sharded_phase_sidecars(
                                phase,
                                &identities[phase_index],
                                phase_index + 1 == phase_count,
                                sidecars,
                                request.sidecars.server_metrics()?,
                                cancellation.clone(),
                            )
                        } else {
                            compose_phase_sidecars(
                                phase,
                                &identities[phase_index],
                                phase_index + 1 == phase_count,
                                sidecars,
                                request.sidecars.server_metrics()?,
                                cancellation.clone(),
                            )
                        }
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new)
            };
            // `Centralized` runs one issuer loop over `W` worker threads, routing
            // each request as a credit returned out of band;
            // `Independent` runs `W` independent per-thread scheduling loops.
            let has_native_lane = exact_fold
                && (request.artifacts.records_path.is_some()
                    || request.artifacts.raw_path.is_some()
                    || request.artifacts.records_csv_path.is_some()
                    || request.artifacts.records_parquet_path.is_some()
                    || (selected_output_capture.is_none()
                        && request.artifacts.outputs_path.is_some()));
            let mut output_width = if matches!(request.dispatch_mode, DispatchMode::Centralized) {
                1
            } else {
                effective_workers as usize
            };
            let outcome = match request.dispatch_mode {
                DispatchMode::Centralized => {
                    let live_interval = shared.live_stats_interval;
                    // The controller-owned-routing gate. `connect_credit_work_source`
                    // answers `None` for anything that is not a controller child —
                    // a single-process local `centralized` run has no controller
                    // address, so it keeps `run_centralized`'s existing path
                    // exactly. It is called ONLY in this arm, so no other dispatch
                    // mode can reach the credit lane even by accident.
                    #[cfg(feature = "distributed")]
                    let credit_source = match registry.distributed_hooks() {
                        Some(hooks) => hooks
                            .connect_credit_work_source(effective_workers)
                            .await
                            .context("connecting this worker group's controller credit lane")?,
                        None => None,
                    };
                    #[cfg(not(feature = "distributed"))]
                    let credit_source: Option<
                        Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>,
                    > = None;
                    if credit_source.is_some() {
                        // The request budget THIS worker group was handed, summed
                        // over its phases. Under controller-owned routing the
                        // controller ships the authored budget unsliced (it owns the
                        // schedule, so it residue-partitions no envelope), so this
                        // reports the whole run's budget on every group — the one
                        // cross-process signal distinguishing the shipped envelope
                        // from a per-group residue share, which nothing here would
                        // otherwise read.
                        let envelope_requests: u64 = request
                            .phases
                            .iter()
                            .filter_map(|phase| phase.common().requests)
                            .sum();
                        tracing::info!(
                            worker_group_id,
                            worker_groups,
                            workers = effective_workers,
                            envelope_requests,
                            "executing controller-issued credits instead of an autonomous phase loop"
                        );
                    }
                    let phase_sidecars = phase_sidecars(false)?;
                    let prepared =
                        crate::phase::centralized::prepare_centralized(&shared, clock.clone())?;
                    output_width = prepared.output_width(clock.as_ref());
                    if has_native_lane
                        && let Err(error) = sidecars
                            .shard_artifacts
                            .reserve(&request.artifact_dir, output_width)
                    {
                        return finish_with_shutdown(
                            Err(error),
                            prepared.shutdown().await,
                            "centralized artifact admission",
                        );
                    }
                    let processor_live = (output_width > 1)
                        .then(|| {
                            worker_group_live
                                .clone()
                                .map(|observer| (observer, output_width, start_ns))
                        })
                        .flatten();
                    let live = live_heartbeat_rx.map(|rx| {
                        crate::capture::execute::sharded_live::ShardedLiveInputs::new(
                            rx,
                            live_publisher.as_ref().map(|inputs| {
                                let presentation =
                                    crate::capture::execute::sharded_live::ShardedPresentation::new(
                                        output_width,
                                        inputs.events.clone(),
                                        inputs.sequencer.clone(),
                                        request.benchmark_id.clone(),
                                        run_utc_anchor,
                                    );
                                if output_width > 1 {
                                    presentation.with_centralized_phases()
                                } else {
                                    presentation
                                }
                            }),
                            None,
                            crate::capture::execute::live_presentation::LiveTimeline::new(
                                run_utc_anchor,
                            ),
                        )
                    });
                    tracing::debug!(
                        admitted_capture_width = prepared.output_width(clock.as_ref()),
                        "admitted centralized backend"
                    );
                    let run = crate::phase::centralized::run_centralized(
                        shared,
                        prepared,
                        phase_sidecars,
                        clock.clone(),
                        credit_source,
                    );
                    match live {
                        Some(live) => {
                            let (done_tx, done_rx) = tokio::sync::oneshot::channel();
                            let run = async move {
                                let outcome = run.await;
                                let _ = done_tx.send(());
                                outcome
                            };
                            let driver = crate::phase::sharded_scheduled::drive_centralized_live(
                                live_interval,
                                clock.clone(),
                                live,
                                done_rx,
                                processor_live,
                            );
                            tokio::join!(run, driver).0
                        }
                        None => run.await,
                    }
                }
                DispatchMode::Independent => {
                    tracing::info!(
                        worker_group_id,
                        worker_groups,
                        workers = effective_workers,
                        "executing worker-local autonomous phase loop"
                    );
                    let phase_sidecars = phase_sidecars(true)?;
                    if has_native_lane {
                        sidecars
                            .shard_artifacts
                            .reserve(&request.artifact_dir, output_width)?;
                    }
                    // Aggregate heartbeats also feed the watchdog when no live
                    // presentation publisher is attached.
                    let live = live_heartbeat_rx.map(|rx| {
                        let inputs = crate::capture::execute::sharded_live::ShardedLiveInputs::new(
                            rx,
                            live_publisher.as_ref().map(|inputs| {
                                crate::capture::execute::sharded_live::ShardedPresentation::new(
                                    effective_workers as usize,
                                    inputs.events.clone(),
                                    inputs.sequencer.clone(),
                                    request.benchmark_id.clone(),
                                    run_utc_anchor,
                                )
                            }),
                            worker_group_live_sink,
                            crate::capture::execute::live_presentation::LiveTimeline::new(
                                run_utc_anchor,
                            ),
                        );
                        // The coordinator's results-first scheduling hook is a
                        // test-support seam; production builds have no such field
                        // and use the constructor's default.
                        #[cfg(any(test, feature = "test-util"))]
                        let inputs = inputs.with_force_results_first(
                            crate::capture::execute::sharded_live::force_results_first_for_tests(),
                        );
                        inputs
                    });
                    crate::phase::sharded_scheduled::run_sharded_scheduled(
                        shared,
                        compose_sharded_run_window_sidecars(sidecars),
                        phase_sidecars,
                        clock.clone(),
                        live,
                        diagnostics_rx,
                    )
                    .await
                }
            };
            if let Some(worker_group_live) = &worker_group_live {
                worker_group_live.finish(clock.now_ns().saturating_sub(start_ns));
            }
            let outcome = finalize_abort_sidecars(outcome, &request, sidecars).await?;
            // Census and concatenation use the actual admitted capture owners.
            crate::kernel::selected_outputs::finish_output_census(
                output_width,
                selected_output_capture.as_deref(),
                outcome.selected_outputs,
                &outcome.native_output_receipts,
                has_native_lane,
            )
            .await?;
            // Concatenate the per-shard static-accuracy captures (empty for a non-accuracy
            // run); graded once at finalize. Moved out before the record match below.
            accuracy_captures = outcome.accuracy_captures;
            phase_windows = outcome.phase_windows;
            prefix_cache_totals = outcome.prefix_cache_totals;
            branch_stats = outcome.branch_stats;
            // Retain-path shards return the full record Vec to ingest into the report
            // accumulator; fold-and-drop shards (sketch or exact-fold) already
            // folded into per-shard accumulators that merge_shards combined via
            // `append_store`, so adopt that owned report accumulator and keep only the
            // errored records for error grouping. Peak coordinator memory is bounded by the
            // mode: O(records) on the retain path (per-record artifacts need them),
            // O(shards × accumulator) for both fold modes.
            let captured = consume_shard_records(outcome.records, &mut accumulator);
            // an exact-fold sharded run streamed each shard's records/raw/CSV/
            // parquet/outputs into per-shard temp files; fuse them into the single final
            // artifact now that every shard has finished. The outer run removes the
            // reserved directories only after the ordinary output writer joins. The
            // finalize tail below skips the batch writers under `exact_fold`, so this is the
            // sole writer of those artifacts on the sharded exact-fold path.
            if exact_fold {
                // Only `effective_workers` shard temp dirs were actually created (the
                // `admitting_workers` clamp narrows the SPAWNED thread count below
                // `request.workers` whenever a static cap is smaller) — concatenating
                // over the unclamped `request.workers` would look for `.shard-<id>`
                // dirs that never existed.
                let mut merged_artifacts = request.artifacts.clone();
                if selected_output_capture.is_some() {
                    merged_artifacts.outputs_path = None;
                }
                // Real-clock runs offload this synchronous file I/O (tens of GB
                // under `--export-level raw`) to the blocking pool. A virtual clock
                // drives progress on this reactor and cannot wake a blocking-pool
                // join, so finalise inline just like OutputWorker::start_for_clock.
                let artifact_dir = request.artifact_dir.clone();
                if clock.is_virtual() {
                    crate::capture::shard_artifacts::concatenate_shard_artifacts(
                        &artifact_dir,
                        &merged_artifacts,
                        output_width,
                        &sidecars.shard_artifacts,
                    )?;
                } else {
                    let merge_directories = sidecars.shard_artifacts.try_clone()?;
                    tokio::task::spawn_blocking(move || {
                        crate::capture::shard_artifacts::concatenate_shard_artifacts(
                            &artifact_dir,
                            &merged_artifacts,
                            output_width,
                            &merge_directories,
                        )
                    })
                    .await
                    .context("joining the shard artifact merge")??;
                }
            }
            // Generated once at the coordinator from the resident dataset, exactly as on
            // the unsharded path above: no shard captures request payloads during dispatch.
            let input_sessions = if request.artifacts.inputs_path.is_some() {
                build_up_front_input_sessions(
                    &view,
                    source_factory.as_ref(),
                    &primary_model,
                    default_output_tokens,
                    rng_root,
                    tokenizer.clone(),
                )?
            } else {
                Vec::new()
            };
            report_tail_throttled = outcome.report_tail_throttled;
            (
                captured,
                input_sessions,
                outcome.was_cancelled,
                outcome.has_warmup,
                start_ns,
                if end_conversation_on_truncation {
                    (
                        Some(outcome.sessions_ended_on_truncation),
                        Some(outcome.turns_skipped_on_truncation),
                    )
                } else {
                    (None, None)
                },
            )
        };
    // Drain barrier on both execution arms (single-thread and sharded), after
    // this group's execution and before its terminal partition ship. This group
    // reports; only the primary awaits Ready/excused membership. A successful
    // all-group drain covers in-flight inference and backend fetches before their
    // responses. Excusal or cooperative cancellation permits observed partial
    // finalization and shipment without establishing complete membership.
    crate::phase::execute::content_lifecycle::report_content_server_drain(
        &request.sidecars,
        cancellation.as_ref(),
    )
    .await?;
    // Lifecycle stats read the raw run clock; the metric store is relative to
    // the run origin `start_ns`.
    let phase_windows: Vec<crate::kernel::phase_window::PhaseWindowFact> = phase_windows
        .into_iter()
        .map(|fact| fact.relative_to(start_ns))
        .collect();
    // A worker group ships its terminal partition to the controller. Absent the controller
    // address (the single-process path) this is inert. Two shapes, by mode:
    // - RETAIN: ship the full captured record `Vec` — each record carries the dense
    //   global dispatch ordinal the autonomous issuer stamped — which the controller
    //   merges in global order into the single authoritative report (byte-exact).
    // - FOLD-AND-DROP (exact-fold OR sketch): the worker group folded every record into
    //   `accumulator` and dropped it (`captured` holds only the retained errored
    //   records), so there is no full record `Vec` — ship the folded STORE instead. The
    //   controller appends every worker group's store (`merge_store_partitions`), which for a
    //   sketch store merges the per-`(phase, tag)` t-digests in pinned worker-group
    //   order (the store retains no rows; the merge is deterministic at that
    //   order and approximately associative across orders) and for an
    //   exact-fold store appends the dense rows — both a
    //   within-tolerance summary, the same bar as the in-process sharded merge.
    //   Counters: `errored` is the retained errored subset; `issued` is the folded
    //   record total. For exact-fold that is the store's `record_count()`, but a sketch
    //   store clears each row after harvesting (`record_count() == 0`), so the surviving
    //   `ingested_count()` is the true total. `completed = issued - errored`.
    //
    // The partition is SNAPSHOT here but SHIPPED after this worker group's artifact files are
    // written (see the deferred ship below). The partition arriving at the controller is
    // the controller's only same-host barrier for this worker group, so shipping it before the
    // local writes lets the controller concatenate/merge `worker-group-{id}` while a file is
    // still missing — observed as a distributed `inputs.json` short by one worker group's slice.
    // Snapshotting (rather than moving the whole block) keeps the shipped bytes and
    // `epoch_ns` byte-identical to the pre-defer behavior: `epoch_ns` is stamped at this
    // point in the finalize, and `accumulator` is mutated by `summarize_run_metrics`
    // below, so its store must be cloned before that runs.
    //
    // This worker group's network RTT is resolved once, here, and used twice: shipped
    // beside the payload (with its probe summary, so the controller can pool groups that
    // share a host and stamp every shipped row with the group's effective RTT) and, in
    // `summarize_run_metrics`, applied to the live accumulator. Neither the shipped store
    // nor the live accumulator is stamped before `write_phase_summary_exports_with_records`, so
    // single-process output is unchanged.
    let network_rtt = resolve_worker_group_network_rtt(sidecars.network_latency.as_ref());
    let run_origin_utc_ns =
        crate::kernel::worker_group_origin::run_origin_utc_ns(run_utc_anchor, start_ns);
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
                let epoch_ns: i64 = clock.now_ns().saturating_sub(start_ns);
                let network_rtt_ns = network_rtt.as_ref().and_then(|rtt| rtt.rtt_ns);
                let probe_rtt_summary = network_rtt
                    .as_ref()
                    .and_then(|rtt| rtt.probe_summary.clone());
                let profiling_context = ExportContext::phase(MetricsPhase::Profiling);
                let spans = crate::kernel::distributed_hooks::PartitionSpans {
                    run_span_utc_ns: crate::kernel::worker_group_origin::utc_span_ns(
                        run_origin_utc_ns,
                        accumulator
                            .column_store()
                            .record_span_ns(&profiling_context),
                    ),
                    successful_run_span_utc_ns:
                        crate::kernel::worker_group_origin::utc_span_ns(
                            run_origin_utc_ns,
                            accumulator
                                .column_store()
                                .successful_record_span_ns(&profiling_context),
                        ),
                    profiling_window: crate::kernel::phase_window::profiling_window(
                        &phase_windows,
                    )
                    .bounds()
                    .map(|window_ns| {
                        crate::kernel::distributed_hooks::ProfilingWindow {
                            window_ns,
                            origin_utc_ns: run_origin_utc_ns,
                        }
                    }),
                };
                let gpu_telemetry = sidecars
                    .gpu_telemetry
                    .as_ref()
                    .map(|gpu_telemetry| gpu_telemetry.wire_state(start_ns))
                    .transpose()?
                    .unwrap_or_default();
                let server_metrics = sidecars
                    .server_metrics
                    .as_ref()
                    .map(|run| run.wire_state(stream_server_metrics_history))
                    .transpose()?
                    .unwrap_or_default();
                // The terminal lifecycle carrier ships the same rebased facts
                // the local bundle writer consumes, dated by this member's run
                // origin even when no completed profiling window exists
                // (warmup-only or cancelled-before-profiling runs).
                let phase_lifecycle =
                    crate::runtime::execute::entrypoints::terminal_phase_lifecycle_from_window_facts(
                        run_origin_utc_ns,
                        &phase_windows,
                        &request.phases,
                        report_tail_throttled,
                    )?;
                // Origin guard: lifecycle facts ship in execution order and
                // error groups by authored origin. Only a lowering-synthesized
                // phase — legacy agentic replay's warmup barrier, or the graph
                // loop's primer-only WARMUP — has no origin: its controller
                // re-keys phase artifacts through the admitted origin map,
                // which must be a bijection on the authored phases. Every
                // other scheduled program keeps the identity guard, a hard
                // diagnostic rather than a renumber.
                let synthesized_phase = request.authored_phase_indices.iter().any(Option::is_none)
                    || request
                        .phases
                        .iter()
                        .any(|phase| matches!(phase, PhaseSpec::AgenticReplay { .. }));
                if synthesized_phase {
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
                let payload = if exact_fold || sketch_mode {
                    let counters =
                        crate::kernel::heartbeat_lane::counters_from_metrics(&accumulator);
                    WorkerGroupPartitionPayload::Store {
                        store: accumulator.column_store().clone(),
                        error_summary: accumulator.error_summary().clone(),
                        gpu_telemetry,
                        server_metrics,
                        counters,
                        epoch_ns,
                        graph_supplement: None,
                        graph_allocation: None,
                        expected_replay_traces: std::collections::BTreeSet::new(),
                        network_rtt_ns,
                        probe_rtt_summary,
                        spans,
                        media_counters: None,
                        phase_lifecycle: Some(phase_lifecycle),
                        phase_errors: Some(phase_errors),
                        media_distributions: None,
                        branch_stats: branch_stats.run_summary()?,
                    }
                } else {
                    let records: Vec<RecordIngest> = captured
                        .iter()
                        .map(|record| record.ingest.clone())
                        .collect();
                    WorkerGroupPartitionPayload::Records {
                        records,
                        run_capabilities: metrics_config.run_capabilities,
                        gpu_telemetry,
                        server_metrics,
                        epoch_ns,
                        graph_supplement: None,
                        graph_allocation: None,
                        expected_replay_traces: std::collections::BTreeSet::new(),
                        network_rtt_ns,
                        probe_rtt_summary,
                        spans,
                        media_counters: None,
                        phase_lifecycle: Some(phase_lifecycle),
                        phase_errors: Some(phase_errors),
                        media_distributions: None,
                        branch_stats: branch_stats.run_summary()?,
                    }
                };
                Ok((shipper, payload))
            },
        )
        .transpose()?;
    // Finalize the media drain BEFORE the terminal partition ship and artifact
    // upload below: the partition is the same-host completion barrier and the
    // upload the cross-host one, so both must observe a fully flushed
    // `media_records.jsonl` (the graph/request-replay entrypoints already
    // order it this way). The content-server gate orders normal in-flight
    // inference completion; cancellation/excusal retains only observed transfers,
    // not promised fetches from missing work. It also precedes the shared immutable
    // `sidecars` borrows the summarize/export calls below hold across the
    // ship, which a later `&mut` finalize would conflict with.
    let media_summary = sidecars.finalize_media_metrics().await?;
    let media_counters = media_summary.as_ref().map(|summary| MediaFetchCounters {
        total_fetches: summary.total_fetches,
        completed_fetches: summary.completed_fetches,
        incomplete_fetches: summary.incomplete_fetches,
        unmatched: summary.unmatched,
        negative_ttmf: summary.negative_ttmf,
    });
    // Attach the finalized drain counters to the snapshotted payload: the
    // snapshot precedes the drain teardown (its epoch and borrowed wire state
    // are already fixed), and the accuracy wrap and deferred ship below carry
    // the field through. Only the primary worker group's wiring ever produces
    // `Some`.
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
    // Project before summarize_run_metrics mutates the accumulator. Worker
    // partitions must fail before shipping their controller completion barrier;
    // only local runs can defer this error until per-record writes finish.
    let (phase_records, phase_export_error) = defer_local_phase_export_outcome(
        write_phase_summary_exports_with_records(
            &request,
            &accumulator,
            PhaseExportContext {
                prefix_cache: prefix_cache_lookup.as_ref().map(|_| &prefix_cache_totals),
                branch_stats: Some(&branch_stats),
                captured: &captured,
                windows: &phase_windows,
                run_origin_utc_ns,
                incomplete_phase: None,
            },
            sidecars.gpu_telemetry.as_ref(),
            sidecars.server_metrics.as_ref(),
            metrics_config.slice_duration_ns,
        ),
        worker_group_partition,
    )?;
    let gpu_telemetry = sidecars.gpu_telemetry.as_ref();
    let network_latency = sidecars.network_latency.as_ref();
    let server_metrics = sidecars.server_metrics.as_ref();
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
        crate::kernel::phase_window::profiling_window(&phase_windows),
        crate::kernel::phase_window::warmup_window(&phase_windows),
        crate::kernel::phase_window::profiling_active_duration_ns(&phase_windows, &request.phases),
        crate::kernel::phase_window::warmup_active_duration_ns(&phase_windows, &request.phases),
    )?;
    prefix_cache_totals.inject_summary(MetricsPhase::Profiling, &mut profiling_metrics);
    if let Some(warmup) = warmup.as_mut() {
        prefix_cache_totals.inject_summary(MetricsPhase::Warmup, warmup);
    }
    let phase_starts = profile_metric_phase_starts(request.phases.len(), &phase_windows);
    let (profile_metric_coverage, profile_metric_coverage_errors) =
        evaluate_profile_metric_coverage(
            &accumulator,
            request.scenario.as_deref(),
            &request.phases,
            &request.authored_phase_indices,
            &phase_starts,
            was_cancelled,
        );
    // The exact-fold path already streamed records.jsonl / raw.jsonl / the per-record
    // CSV AND the columnar Parquet sidecar row-by-row through the artifact lane (and
    // flushed it at the finalize), so `captured` here holds only the retained errored
    // records — running the batch writers over it would truncate the streamed files to
    // the errored subset. Skip all four streamed batch writers under exact-fold; the
    // retain path (and every non-folding mode) still writes them here. outputs.json
    // also streamed through the lane under exact-fold, so its batch writer is
    // skipped too — `captured` holds only the retained errored records. inputs.json is
    // NOT skipped: under exact-fold `input_sessions` holds the up-front, dataset-derived
    // export, so the writer below emits the same bytes the capture path would.
    if !exact_fold {
        if let Some(records_path) = &request.artifacts.records_path {
            let records_path = artifact_path(&request.artifact_dir, records_path, "records_path")?;
            write_records_jsonl(
                &records_path,
                &captured,
                &metrics_config,
                request.artifacts.trace,
                &sidecars.records_wall_clock(&request, start_ns)?,
            )?;
        }
        write_records_csv_artifact(&request, &captured, &metrics_config)?;
        if let Some(raw_path) = &request.artifacts.raw_path {
            let raw_path = artifact_path(&request.artifact_dir, raw_path, "raw_path")?;
            write_raw_records_jsonl(
                &raw_path,
                &captured,
                request.artifacts.profile_contract.unwrap_or_default(),
                &sidecars.records_wall_clock(&request, start_ns)?,
            )?;
        }
        write_records_parquet_artifact(
            &request,
            &captured,
            &metrics_config,
            &sidecars.records_wall_clock(&request, start_ns)?,
        )?;
        if selected_output_capture.is_none()
            && let Some(outputs) = sidecars.outputs_artifact(&request, start_ns)?
        {
            write_outputs_json(
                &outputs.path,
                &captured,
                &metrics_config,
                &outputs.wall_clock,
            )?;
        }
        // Dataset analysis (`--dry-run`) reads the full retained record set. Requesting
        // it forces the retain path via `wants_per_record_artifacts`, so `exact_fold` is
        // disabled and `captured` holds every clean + errored record here. Sketch mode
        // folds and drops records, leaving only the errored subset, so skip it there
        // rather than emit an analysis of the errors alone.
        if !sketch_mode && let Some(relative) = &request.artifacts.dataset_analysis_path {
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
            crate::capture::dataset_analysis_writer::write_dataset_analysis_from_records(
                &analysis_request,
                &captured,
            )?;
        }
    }
    if let Some(selected) = selected_output_capture {
        selected.finish().await?;
    }
    if let Some(inputs_path) = &request.artifacts.inputs_path {
        let inputs_path = artifact_path(&request.artifact_dir, inputs_path, "inputs_path")?;
        // The oracle dataset manager's inputs.json notices; the duration covers
        // the write.
        aiperf_core::oracle_log!(InputsJsonGenerating {
            path: &oracle_display_path(&inputs_path),
        });
        let started = std::time::Instant::now();
        // A directory-sync failure after the rename leaves the complete
        // document at `inputs_path`; degrade to a labelled warning rather than
        // failing an otherwise-successful run over unconfirmed namespace
        // durability.
        write_inputs_json(&inputs_path, &input_sessions).or_else(|error| {
            tolerate_unconfirmed_inputs_publication(error, "single-process inputs.json export")
        })?;
        aiperf_core::oracle_log!(InputsJsonGenerated {
            seconds: started.elapsed().as_secs_f64(),
        });
    }
    let accuracy_evaluation = if let Some(accuracy) = accuracy.as_mut() {
        // Grade the collected captures once on the main thread: the single-thread
        // arm's drained processor OR the concatenated per-shard captures. Grading is
        // keyed by problem id, so the merged (order-independent) set gives the same
        // tally regardless of worker count.
        let task_universe = accuracy.dataset.task_universe();
        // Reuse the outputs projection of the run's single captured UTC anchor,
        // independent of whether ordinary record/outputs artifacts are enabled.
        let export_utc_anchor = match run_utc_anchor
            .as_ref()
            .map(|anchor| {
                aiperf_results::records::OutputsWallClock::at_run_origin(anchor, start_ns)
            })
            .transpose()?
        {
            Some(aiperf_results::records::OutputsWallClock::Anchored(anchor)) => Some(anchor),
            None | Some(aiperf_results::records::OutputsWallClock::Virtual) => None,
        };
        crate::capture::accuracy::join_accuracy_request_metadata(
            &mut accuracy_captures,
            &captured,
        )?;
        let evaluation = grade_accuracy_captures(
            std::mem::take(&mut accuracy_captures),
            accuracy.evaluator.as_mut(),
            &accuracy.loaded,
            &profiling_metrics,
            accuracy.verbose,
            &task_universe,
            crate::capture::accuracy::AccuracyFinalizeContext {
                run_origin_anchor: export_utc_anchor.as_ref(),
                allows_empty_partition: worker_group_partition.is_some(),
            },
        )
        .await?;
        Some((evaluation, task_universe))
    } else {
        None
    };
    #[cfg(feature = "distributed")]
    let mut worker_group_partition_ship = worker_group_partition_ship
        .map(|(shipper, payload)| -> Result<_> {
            let payload = match accuracy_evaluation.as_ref() {
                Some((evaluation, tasks)) => {
                    crate::kernel::distributed_hooks::WorkerGroupPartitionPayload::Accuracy {
                        partition: Box::new(payload),
                        accuracy: Box::new(
                            aiperf_core::model::metrics::accuracy::AccuracyPartition {
                                records: crate::capture::accuracy::run_relative_accuracy_records(
                                    &evaluation.records,
                                    start_ns,
                                )?,
                                export_records: evaluation.export_records.clone(),
                                tasks: tasks.clone(),
                                evaluator: evaluation.evaluator_report.clone(),
                                run_origin_utc_ns,
                            },
                        ),
                    }
                }
                None => payload,
            };
            Ok((shipper, payload))
        })
        .transpose()?;
    let server_metrics_report = finish_write_before_shipping(
        sidecars.finish_telemetry_streaming(),
        || {
            write_sidecar_records(
                gpu_telemetry,
                network_latency,
                server_metrics,
                sidecars.gpu_records_path.as_deref(),
                sidecars.network_latency_records_path.as_deref(),
                sidecars.server_metrics_jsonl_path.as_deref(),
                sidecars.server_metrics_parquet_wire_path.as_deref(),
                profiling_server_summary.as_ref(),
                warmup_server_summary.as_ref(),
            )
        },
        async {
            #[cfg(feature = "distributed")]
            if let Some((_, payload)) = worker_group_partition_ship.as_mut() {
                let wire = server_metrics
                    .as_ref()
                    .map(|run| run.wire_state(stream_server_metrics_history))
                    .transpose()?
                    .unwrap_or_default();
                payload.attach_server_metrics(wire);
            }
            sidecars.finish_request_checkpoint().await?;
            // Seal producers before potentially slow uploads without starting
            // the native OTLP final-delivery allowance.
            #[cfg(feature = "distributed")]
            if worker_group_partition_ship.is_some()
                && let Some(native_otel) = sidecars.native_otel.as_ref()
            {
                native_otel.seal_waiting_for_report_commit();
            }
            #[cfg(feature = "distributed")]
            let artifact_upload_barrier = if let Some(hooks) = registry.distributed_hooks() {
                let mut additional_relatives =
                    sidecars.telemetry_artifact_relatives(&request.artifact_dir)?;
                additional_relatives
                    .extend(sidecars.media_records_artifact_relative(&request.artifact_dir)?);
                // The barrier is queried before the ship so the OTLP drain
                // below knows whether it must wait for the report commit; the
                // ship itself stays async because the Velo host operations it
                // performs are awaited rather than blocking a thread.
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
            // partition and capture publication: that terminal can stop the
            // controller from driving replacement work and artifact transport.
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
            if let Some(sink) = worker_group_live_delivery.as_ref() {
                sink.finish_delivery();
            }
            // The trusted late-write/fault gate is post-partition, not part of
            // the pre-terminal upload barrier.
            #[cfg(feature = "distributed")]
            if let Some(hooks) = registry.distributed_hooks() {
                hooks.wait_for_terminal_write_test_gate(&request.artifact_dir)?;
            }
            // Artifact upload is part of the controller's bounded cancel export
            // tail; the independent OTLP drain must not delay it.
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
            Ok(())
        },
    )
    .await?;
    // Local phase-export faults remain fatal, before report/summary exports
    // and GPU-span finalization (the media drain was already finalized before
    // the ship above so its artifact is complete even on this path). An
    // intervening error wins; the saved phase fault was already warned so it
    // cannot disappear from diagnostics.
    if let Some(error) = phase_export_error {
        return Err(error);
    }
    let gpu_status = gpu_telemetry.map(GpuTelemetryRun::status);
    let gpu_span_utc_ns = gpu_telemetry
        .map(|telemetry| telemetry.phase_span_utc_ns(run_utc_anchor))
        .transpose()?
        .flatten();
    // Run-level profiling counters: the sum over every profiling phase
    // (Python AIPerf's `records_manager.py`).
    let branch_stats = branch_stats.run_summary()?;
    let mut outcome = RunOutcome {
        run: ReportRunInfo {
            mode: Some("online".into()),
            model: Some(primary_model),
            requested_workers: Some(request.requested_workers),
            executed_workers: Some(request.workers),
            worker_reduction_reasons: request
                .worker_reduction_reasons
                .iter()
                .map(|reason| reason.to_string())
                .collect(),
        },
        summary: ReportSummary {
            endpoints_configured: endpoint_urls,
            server_metrics: server_metrics_report,
            server_metrics_error_summary: server_metrics
                .map(ServerMetricsRun::error_summary)
                .unwrap_or_default(),
            gpu_telemetry: gpu_status,
            gpu_telemetry_start_utc_ns: gpu_span_utc_ns.map(|(start, _)| start),
            gpu_telemetry_end_utc_ns: gpu_span_utc_ns.map(|(_, end)| end),
            // Propagate external cancellation alongside partial results. Sharded
            // runs OR this across every worker thread.
            was_cancelled,
            request_report_tail_throttled: report_tail_throttled,
            run_origin_utc_ns,
            // The oracle's `_truncation_early_end_counts`: the profiling phase's
            // early-end counters, omitted entirely when the option is off.
            conversations_ended_on_truncation: truncation_early_ends.0,
            turns_skipped_on_truncation: truncation_early_ends.1,
            ..ReportSummary::default()
        },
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
        errors: group_record_errors(&captured),
        steady_state,
        branch_stats,
        ..RunOutcome::default()
    };
    let mut accuracy_export_records = None;
    if let Some((evaluation, _)) = accuracy_evaluation {
        accuracy_export_records = evaluation.export_records;
        outcome.run.mode = Some("accuracy".to_string());
        outcome.accuracy = Some(evaluation.accuracy);
        outcome.accuracy_records = evaluation.records;
        outcome.evaluator = Some(evaluation.evaluator_report);
        outcome.errors = accuracy_report_errors(&evaluation.failures);
    }
    let mut report = NativeReport::from_outcome(&profiling_metrics, &outcome);
    report.profile_metric_coverage = profile_metric_coverage;
    report.errors.extend(profile_metric_coverage_errors);
    report.accuracy_export_records = accuracy_export_records;
    report.phase_records = phase_records;
    Ok(report)
}

pub(super) async fn finalize_abort_sidecars<T>(
    result: Result<T>,
    request: &NativeWorkloadPlan,
    sidecars: &mut PreparedNativeSidecarResources,
) -> Result<T> {
    let Err(error) = result else {
        return result;
    };
    if error
        .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
        .is_none()
    {
        return Err(error);
    }
    // Abort diagnostics are not an authoritative request report. Preserve the
    // sidecar domain after its final scrape without inventing request results.
    sidecars.finish_telemetry_streaming().await;
    let profiling = sidecars
        .server_metrics
        .as_ref()
        .map(|server| server.summarize(MetricsPhase::Profiling, None));
    let warmup = sidecars
        .server_metrics
        .as_ref()
        .map(|server| server.summarize(MetricsPhase::Warmup, None));
    if let (Some(run), Some(path)) = (
        sidecars.gpu_telemetry.as_ref(),
        sidecars.gpu_records_path.as_deref(),
    ) && let Err(failure) = run.write_records_jsonl(path)
    {
        tracing::warn!(error = %failure, "abort GPU artifact finalization failed");
    }
    if let (Some(run), Some(path)) = (
        sidecars.network_latency.as_ref(),
        sidecars.network_latency_records_path.as_deref(),
    ) && let Err(failure) = run.write_records_jsonl(path)
    {
        tracing::warn!(error = %failure, "abort network artifact finalization failed");
    }
    if let Some(server) = sidecars.server_metrics.as_ref() {
        for (path, parquet) in [
            (sidecars.server_metrics_jsonl_path.as_deref(), false),
            (sidecars.server_metrics_parquet_wire_path.as_deref(), true),
        ] {
            if let Some(path) = path {
                let write = if parquet {
                    server.write_parquet_wire_jsonl(path)
                } else {
                    server.write_slim_jsonl(path)
                };
                if let Err(failure) = write {
                    tracing::warn!(error = %failure, "abort server records finalization failed");
                }
            }
        }
        if let Some(profiling) = profiling.as_ref() {
            let report = NativeReport::from_outcome(
                &Default::default(),
                &RunOutcome {
                    summary: ReportSummary {
                        was_cancelled: true,
                        server_metrics: Some(server.report_metadata(profiling, warmup.as_ref())?),
                        ..Default::default()
                    },
                    server_metrics: profiling.sidecar_metrics().clone(),
                    warmup_server_metrics: warmup
                        .as_ref()
                        .map(|summary| summary.sidecar_metrics().clone())
                        .unwrap_or_default(),
                    ..Default::default()
                },
            );
            if let Err(failure) = aiperf_results::export::server_metrics::ServerMetricsExporter
                .export(&report, &request.artifact_dir, &request.export)
            {
                tracing::warn!(error = %failure, "abort server summary finalization failed");
            }
        }
    }
    if request.export.parquet.enabled
        && !request.export.parquet.preserve_wire
        && let Some(wire_path) = sidecars.server_metrics_parquet_wire_path.as_deref()
    {
        aiperf_results::report::io::server_metrics_parquet_wire::remove_server_metrics_parquet_wire(
            wire_path, false,
        );
    }
    Err(error)
}

/// Ingest retained shard rows or adopt their complete folded metrics owner.
fn consume_shard_records(
    records: ShardRecords,
    accumulator: &mut MetricsAccumulator,
) -> Vec<CapturedRecord> {
    match records {
        crate::capture::execute::capture_service::processors::ShardRecords::Retained(records) => {
            for record in &records {
                accumulator.process_record(&record.ingest);
            }
            records
        }
        crate::capture::execute::capture_service::processors::ShardRecords::Folded {
            accumulator: folded,
            errored,
        } => {
            // The caller's report accumulator is pristine; the folded owner
            // already has the same resolved configuration and warning policy.
            *accumulator = *folded;
            errored
        }
    }
}

/// Select execution-indexed coverage starts from run-origin-relative lifecycle windows.
fn profile_metric_phase_starts(
    phase_count: usize,
    windows: &[crate::kernel::phase_window::PhaseWindowFact],
) -> Vec<Option<i64>> {
    (0..phase_count)
        .map(|index| {
            windows
                .iter()
                .find(|fact| fact.phase_index == index)
                .and_then(|fact| fact.window.start_ns)
        })
        .collect()
}

/// Finalized record and lifecycle facts consumed together by phase exports.
pub(crate) struct PhaseExportContext<'a> {
    /// Scheduled AgentX original-turn totals; graph owns its separate supplement.
    pub(crate) prefix_cache: Option<&'a PrefixCacheTotals>,
    /// Scheduled per-execution-phase branch counters for each phase summary.
    pub(crate) branch_stats:
        Option<&'a crate::capture::execute::branch_stats::PhaseBranchSnapshots>,
    pub(crate) captured: &'a [CapturedRecord],
    pub(crate) windows: &'a [crate::kernel::phase_window::PhaseWindowFact],
    pub(crate) run_origin_utc_ns: Option<i64>,
    /// Only this actually failed phase inherits the local execution cause.
    pub(crate) incomplete_phase: Option<(usize, &'a str)>,
}

#[cfg(test)]
thread_local! {
    static PHASE_METRICS_EXPORTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Per-phase artifacts under `phases/<name>/` and the post-run
/// `phase_manifest.json`, as the oracle's `_export_phase_metric_artifacts`
/// writes them. This adapter projects only consumed phase summaries into the
/// shared value contract ([`aiperf_results::export::phase_bundle`]); the renderer owns
/// manifest cleanup, per-phase failure isolation, and the fail-closed aggregate.
/// Compute the native phase records and write their artifacts from one input
/// snapshot. The returned records need no status-time artifact reads.
pub(crate) fn write_phase_summary_exports_with_records(
    request: &NativeWorkloadPlan,
    accumulator: &MetricsAccumulator,
    context: PhaseExportContext<'_>,
    gpu_telemetry: Option<&GpuTelemetryRun>,
    server_metrics: Option<&crate::capture::server_metrics::ServerMetricsRun>,
    slice_duration_ns: Option<i64>,
) -> Result<(
    Option<Vec<aiperf_core::model::metrics::PhaseProfileResults>>,
    Option<anyhow::Error>,
)> {
    let PhaseExportContext {
        prefix_cache,
        branch_stats,
        captured,
        windows: phase_windows,
        run_origin_utc_ns,
        incomplete_phase,
    } = context;
    if tracing::enabled!(target: "aiperf_runtime::phase_lifecycle", tracing::Level::DEBUG) {
        let partition = ModuloWorkerGroupPartition::from_env();
        for (phase_index, phase) in request.phases.iter().enumerate() {
            let fact = phase_windows
                .iter()
                .find(|fact| fact.phase_index == phase_index);
            // Preserve the exact member-local lifecycle facts, including absent
            // and zero bounds, before artifact-only authored/singleton filtering.
            tracing::debug!(
                target: "aiperf_runtime::phase_lifecycle",
                execution_phase_index = phase_index,
                authored_phase_index = ?request.authored_phase_indices[phase_index],
                phase_id = %phase.common().name,
                phase_kind = ?phase.common().semantic_role(),
                scope = if partition.is_some() { "worker_group_member" } else { "local" },
                worker_group_id = ?partition.map(|member| member.worker_group_id()),
                worker_group_count = ?partition.map(|member| member.worker_group_count()),
                time_basis = "run_origin_relative_ns",
                run_origin_utc_ns = ?run_origin_utc_ns,
                fact_present = fact.is_some(),
                start_ns = ?fact.and_then(|fact| fact.window.start_ns),
                sent_end_ns = ?fact.and_then(|fact| fact.sent_end_ns),
                requests_end_ns = ?fact.and_then(|fact| fact.window.requests_end_ns),
                was_cancelled = ?fact.map(|fact| fact.was_cancelled),
                "phase_lifecycle_report"
            );
        }
    }
    // Oracle parity (`_build_phase_profile_results`): only CONCRETE
    // phases (an actual measured start) produce bundle inputs — a run cancelled
    // before a later configured phase started writes only what ran, never a
    // fabricated later-phase entry.
    let is_concrete = |phase_index: usize| {
        phase_windows
            .iter()
            .any(|fact| fact.phase_index == phase_index && fact.window.start_ns.is_some())
    };
    let bundle_config = aiperf_results::export::phase_bundle::PhaseBundleConfig {
        visibility: request.export.visibility,
        metrics_json_enabled: request.export.genai_perf.enabled && request.export.genai_perf.json,
        stem: request.export.genai_perf.stem.clone(),
        envelope: request.export.genai_perf.envelope.clone(),
        run_origin_utc_ns,
        benchmark_id: request.benchmark_id.clone(),
        // Local failures qualify actual phase inputs, not the whole topology.
        incomplete_reason: None,
    };
    let eligible_count = request
        .phases
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            is_concrete(*index) && request.authored_phase_indices[*index].is_some()
        })
        .take(2)
        .count();
    if eligible_count <= 1 {
        // Match the renderer's authored/concrete singleton rule before reducing
        // metrics or telemetry that have no consumer. It still owns cleanup and
        // must propagate failure to remove a stale setup manifest.
        return aiperf_results::export::phase_bundle::write_phase_bundle(
            &request.artifact_dir,
            &[],
            &bundle_config,
        )
        .map(|()| (None, None));
    }
    // Phase windows are relative to the metric store's run origin; the
    // oracle's per-phase artifacts carry wall-clock epoch ns. A virtual clock
    // has no epoch anchor, so leave those absolute bounds absent instead of
    // relabelling run-relative values.
    let wall_ns = |relative: Option<i64>| match run_origin_utc_ns {
        Some(origin) => relative.map(|ns| origin.saturating_add(ns)),
        None => None,
    };
    // Accumulator merges follow pinned shard order, not completion order. Both
    // retention modes keep every terminal error, so reconstruct phase groups
    // once from their retention-invariant completion keys before either export.
    let mut phase_errors = aiperf_results::records::group_record_errors_by_phase(captured);
    let mut inputs = Vec::new();
    let mut profiling_index = 0usize;
    for (phase_index, phase) in request.phases.iter().enumerate() {
        if !is_concrete(phase_index) {
            continue;
        }
        // Per-phase artifacts exist for authored phases only: a
        // lowering-synthesized phase (the legacy agentic warmup barrier) has
        // no authored ordinal, so it never becomes a bundle input — matching
        // the oracle's authored-only envelope (`_iter_concrete_phase_stats`
        // drops no-ordinal entries BEFORE its singleton gate; the shared
        // bundle renderer's suppression therefore counts these authored-only
        // inputs). Execution stats and windows below still key on the
        // execution `phase_index`.
        let Some(authored_index) = request.authored_phase_indices[phase_index] else {
            continue;
        };
        let phase_id = phase.common().name.as_str();
        let fact = phase_windows
            .iter()
            .find(|fact| fact.phase_index == phase_index);
        let window = fact.map(|fact| fact.window).unwrap_or_default();
        let was_cancelled = fact.is_some_and(|fact| fact.was_cancelled);
        let metrics_phase = metrics_phase(phase)?;
        // Records ingest under the AUTHORED phase index (capture.rs), and the
        // metrics store masks on exactly that key — the query must use it too,
        // or a non-identity origin map reads a different phase's rows. Phase
        // windows and GPU summaries stay on the execution index.
        #[cfg(test)]
        PHASE_METRICS_EXPORTS.with(|calls| calls.set(calls.get() + 1));
        let mut native_metrics = accumulator.export_results(&ExportContext {
            start_ns: window.start_ns,
            end_ns: window.requests_end_ns,
            phase: Some(metrics_phase),
            phase_index: Some(authored_index),
        });
        if let Some(prefix_cache) = prefix_cache {
            prefix_cache.inject_authored(authored_index, metrics_phase, &mut native_metrics);
        }
        if let Some(gpu) = gpu_telemetry {
            let gpu_inputs = aiperf_results::gpu_telemetry::EnergyEfficiencyInputs {
                total_output_tokens: native_metrics
                    .finite_value(MetricTagId::TotalOutputSequenceLength),
                total_input_tokens: native_metrics
                    .finite_value(MetricTagId::TotalInputSequenceLength),
                concurrency: phase.concurrency().map(|value| value as u64),
                request_count: native_metrics.finite_value(MetricTagId::RequestCount),
                mean_request_latency_ms: native_metrics.finite_value(MetricTagId::RequestLatency),
                request_throughput: native_metrics.finite_value(MetricTagId::RequestThroughput),
                output_token_throughput: native_metrics
                    .finite_value(MetricTagId::OutputTokenThroughput),
                goodput: native_metrics.finite_value(MetricTagId::Goodput),
            };
            if let Some(summary) = gpu.summarize_phase(phase_index, &gpu_inputs) {
                summary.attach_to(&mut native_metrics);
            }
        }
        let is_profiling = metrics_phase == MetricsPhase::Profiling;
        let header = aiperf_results::export::server_metrics::PhaseExportHeader {
            phase_index: authored_index,
            profiling_index: is_profiling.then(|| {
                profiling_index += 1;
                profiling_index - 1
            }),
            phase_name: phase_id.to_string(),
            phase_kind: if is_profiling { "profiling" } else { "warmup" }.to_string(),
            start_ns: wall_ns(window.start_ns),
            end_ns: wall_ns(window.requests_end_ns),
            was_cancelled,
        };
        let server_metrics_export = match server_metrics {
            Some(server_metrics) => server_metrics
                .phase_export(metrics_phase, slice_duration_ns)?
                .map(|(summary, metadata)| (summary.sidecar_metrics().clone(), metadata)),
            None => None,
        };
        inputs.push(aiperf_results::export::phase_bundle::PhaseBundleInput {
            header,
            metrics: native_metrics,
            // Record errors are keyed by AUTHORED phase index at ingest.
            errors: phase_errors.remove(&authored_index).unwrap_or_default(),
            server_metrics: server_metrics_export,
            telemetry_failures: gpu_telemetry.map_or_else(Vec::new, |gpu| gpu.status().failures),
            incomplete_reason: incomplete_phase
                .filter(|(index, _)| *index == phase_index)
                .map(|(_, reason)| reason.to_owned()),
            // Each concrete phase's own ledger snapshot (oracle 1.1
            // `_snapshot_branch_stats(phase, phase_index)`), keyed by the
            // execution index the phase reports carry.
            branch_stats: branch_stats.and_then(|snapshots| snapshots.phase(phase_index)),
        });
    }
    let records =
        aiperf_results::export::phase_bundle::phase_profile_records(&inputs, &bundle_config)?;
    let write_error = aiperf_results::export::phase_bundle::write_phase_bundle(
        &request.artifact_dir,
        &inputs,
        &bundle_config,
    )
    .err();
    Ok((records, write_error))
}

/// A distributed worker group ships its live GPU table to the controller
/// with its live snapshots when the run publishes GPU telemetry live from
/// the start; the controller merges every group's table into one
/// `gpu_telemetry` event.
fn attach_worker_group_gpu_live(
    gpu_telemetry: &crate::capture::gpu_telemetry::GpuTelemetryRun,
    sink: std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
    run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    request: &NativeWorkloadPlan,
) {
    if gpu_telemetry.is_live_from_start() {
        gpu_telemetry.attach_live(
            crate::capture::gpu_telemetry::GpuLivePublisher::with_target(
                crate::capture::gpu_telemetry::GpuLiveTarget::WorkerGroup(sink),
                run_utc_anchor,
                request.live_stats_interval,
            ),
        );
    }
}

/// A shipped worker partition is the controller's completion barrier, so a
/// worker's phase-export fault must be returned before any partition is shipped.
/// Local runs instead retain it through per-record finalization, warning now
/// because any independent error in that work can preempt the saved failure.
/// A deferred local failure cannot supply a computed value when projection
/// itself failed. A later artifact-write failure still returns the records
/// computed before that write, alongside the retained failure.
pub(crate) fn defer_local_phase_export_outcome(
    result: Result<(
        Option<Vec<aiperf_core::model::metrics::PhaseProfileResults>>,
        Option<anyhow::Error>,
    )>,
    worker_group_partition: Option<ModuloWorkerGroupPartition>,
) -> Result<(
    Option<Vec<aiperf_core::model::metrics::PhaseProfileResults>>,
    Option<anyhow::Error>,
)> {
    match result {
        Ok((records, error)) => {
            if let Some(error) = error {
                if worker_group_partition.is_some() {
                    return Err(error);
                }
                tracing::warn!(
                    error = aiperf_core::model::exchange::redact::redact_diagnostic(format!(
                        "{error:#}"
                    )),
                    "phase export failed; deferring local failure until per-record artifacts finish"
                );
                Ok((records, Some(error)))
            } else {
                Ok((records, None))
            }
        }
        Err(error) if worker_group_partition.is_some() => Err(error),
        Err(error) => {
            tracing::warn!(
                error =
                    aiperf_core::model::exchange::redact::redact_diagnostic(format!("{error:#}")),
                "phase export failed; deferring local failure until per-record artifacts finish"
            );
            Ok((None, Some(error)))
        }
    }
}

#[cfg(test)]
mod tests;

pub(crate) type NativeEndpointExecutionParts<'a> = (
    Vec<String>,
    crate::request::turn_execution::ExecutionTransportPolicy,
    Option<Arc<dyn PreparedEndpointTableFactory>>,
    Box<dyn NativeConversationSourceFactory + 'a>,
);
