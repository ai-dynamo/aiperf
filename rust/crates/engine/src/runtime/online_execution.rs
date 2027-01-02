// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-v2 executable workloads for the native online transports.
//!
//! Workload factories lower authored input into `NativeWorkloadPlan` and resolve
//! execution and readiness policy from the validated transport.

#[cfg(test)]
#[path = "online_execution/legacy_profile_metric_coverage_tests.rs"]
mod legacy_profile_metric_coverage_tests;

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::content_server::ContentServerMediaPublisher;
#[cfg(test)]
use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::report::report_output::ReportGraphRunInfo;
use aiperf_core::model::report::report_output::ReportPairRunFacts;
#[cfg(test)]
use aiperf_core::rng::RngRoot;
#[cfg(test)]
use aiperf_workloads::dataset::DatasetFetcher;
use aiperf_workloads::dataset::synthesis::generator::{
    NativeSyntheticMediaGeneratorFactory, SyntheticMediaGeneratorFactory,
};
#[cfg(test)]
use aiperf_workloads::dataset::synthesis::generator::{
    SyntheticAudioConfig, SyntheticImageConfig, SyntheticVideoConfig,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
#[cfg(test)]
use serde_json::Value;
use serde_json::value::RawValue;

use aiperf_core::config::model::runtime::PREPARED_CORPUS_PATH_ENV;
use aiperf_workloads::input::online_tokenizer::*;
use aiperf_workloads::lowering::*;

use crate::kernel::preparation::load_spec_tokenizer;
use crate::kernel::run_requirements::{
    ValidatedTransportConfig, ValidatedWorkloadConfig, WorkloadRequirements,
};
#[cfg(test)]
use crate::phase::execute::lowering::{
    NativeAgenticEndpointUnsupported, read_published_corpus, read_published_scheduled_corpus,
};
use crate::phase::execute::lowering::{
    lower_graph, lower_graph_with_published_corpus, lower_scheduled_with_published_corpus,
    publish_prepared_corpus_bytes, publish_prepared_corpus_if_requested,
};
use crate::readiness::{PreparedOnlineReadiness, ReadinessEndpointProfile, ReadinessPlanInput};
use crate::request::turn_execution::RequestExecutorFactory;
use crate::runtime::execution_factories::ExecutionFactories;
use crate::runtime::extensions::declaration::WorkloadFactoryBindings;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::transport::Transport;
use aiperf_core::endpoints::profile_validation::strict_decode;
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
#[cfg(test)]
use aiperf_core::protocol::protocol_dto::{PhaseSpec, TokenizerSpec};
#[cfg(test)]
use aiperf_workloads::input::dataset_input::DatasetInputContext;
#[cfg(test)]
use aiperf_workloads::input::graph_input::{GraphInputContext, GraphInputExecutionPolicy};
#[cfg(test)]
use aiperf_workloads::plan::GraphDatasetPlan;
use {
    crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::NativeStaticAccuracyPlan,
    crate::phase::execute::plan::NativeWorkloadPlan,
    crate::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
    crate::runtime::execute::entrypoints::execute_prepared_native_plan_uncommitted_selected,
    aiperf_workloads::plan::CanonicalSidecarPlan,
};
use {
    crate::request::native_transport::NativeTransportExecution,
    crate::runtime::registry::AGENT_WORKLOAD_DESCRIPTOR,
    crate::runtime::registry::AgentWorkloadConfigV2,
    crate::runtime::registry::CanonicalWorkloadExecution,
    crate::runtime::registry::GRAPH_WORKLOAD_DESCRIPTOR,
    crate::runtime::registry::PreparedRunnerOperation, crate::runtime::registry::RunContext,
    crate::runtime::registry::SCHEDULED_WORKLOAD_DESCRIPTOR,
    crate::runtime::registry::STATIC_ACCURACY_WORKLOAD_DESCRIPTOR,
    crate::runtime::registry::StaticAccuracyWorkloadConfigV2,
    crate::runtime::registry::WorkloadFactory,
    crate::runtime::registry::decode_dataset_workload_config,
    crate::runtime::registry::inference_workload_requirements,
    crate::runtime::registry::validate_common_workload,
};

#[cfg(test)]
#[path = "online_execution/centralized_branch_stats_tests.rs"]
mod centralized_branch_stats_tests;

/// Resolve the native execution binding for the selected transport.
///
/// Built-in selection is an exhaustive match on the closed [`Transport`] enum.
/// Plugin selection is the explicit exception: its `id` resolves only through the
/// frozen registry assembled before validation, never through dynamic loading.
/// The compiler keeps in-tree arms in correspondence, while the registry remains
/// the authority for plugin IDs and id-addressed consumers (capability
/// descriptors, the native-graph model-runtime resolver).
///
/// Variants whose implementation is feature-gated get an explicit rejection arm
/// naming the missing build feature, so a lean binary reports what it was built
/// without instead of an opaque "transport is not registered".
///
/// Fails when `run.cfg.transport` is absent.
pub(crate) fn typed_transport(run: &BenchmarkRun) -> Result<&Transport> {
    run.cfg
        .transport
        .as_ref()
        .ok_or_else(|| anyhow!("run.cfg.transport must be an object"))
}

pub(crate) fn resolve_native_execution(
    context: &RunContext,
    transport: &dyn ValidatedTransportConfig,
    transport_typed: &Transport,
) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
    match transport_typed {
        // SageMaker is the HTTP transport with the SageMaker URL/header
        // overlay: it runs on the same request executor.
        Transport::Http | Transport::SageMaker => Ok(Some(Arc::new(
            crate::request::http_execution::HttpNativeExecution::new(
                context.execution_factories().http_handle(),
            ),
        ))),

        #[cfg(feature = "grpc")]
        Transport::Grpc => Ok(Some(Arc::new(
            crate::request::grpc_execution::GrpcNativeExecution::new(),
        ))),
        #[cfg(not(feature = "grpc"))]
        Transport::Grpc => anyhow::bail!(
            "transport `grpc` selected but this binary was built without the `grpc` feature"
        ),

        #[cfg(feature = "websocket")]
        Transport::Websocket(_) => {
            let config = crate::kernel::run_requirements::ValidatedTransportConfig::as_any(
                transport,
            )
            .downcast_ref::<aiperf_core::config::model::transport::WebSocketTransportConfig>()
            .ok_or_else(|| {
                anyhow::anyhow!("websocket transport received an invalid validated config")
            })?
            .clone();
            Ok(Some(Arc::new(
                crate::request::ws_execution::WebSocketNativeExecution::new(config),
            )))
        }
        #[cfg(not(feature = "websocket"))]
        Transport::Websocket(_) => anyhow::bail!(
            "transport `websocket` selected but this binary was built without the `websocket` feature"
        ),

        Transport::DryRun(_) => Ok(Some(
            crate::request::transport::dry_run::dry_run_native_execution(transport)?,
        )),

        // Plugin transports are resolved from the frozen plugin universe by exact
        // ID. A plugin factory may deliberately return `None` so the workload can
        // resolve its registered alternate-execution path.
        Transport::Plugin { id, .. } => context
            .product_registry()
            .transport_factory(id)
            .ok_or_else(|| {
                anyhow!(
                    "plugin transport {id:?} is not registered; ensure the plugin is \
                     loaded before starting a benchmark run"
                )
            })?
            .native_execution(transport, context),
    }
}

use crate::request::http_execution::validate_online_run;
use aiperf_core::protocol::sidecar_input::{CONTENT_SERVER_SIDECAR_ID, ContentServerSpec};

/// Build the rejection an unregistered alternate execution produces.
///
/// Split out from [`require_alternate_execution`] so the wording has a
/// single definition and one direct test.
fn require_alternate_execution_error(transport_id: &str, workload_id: &str) -> anyhow::Error {
    anyhow!("transport {transport_id:?} does not support the {workload_id} workload")
}

/// Resolve the alternate execution for a transport whose native execution
/// binding is `None`, rejecting a build that never registered one.
fn require_canonical_execution(
    context: &RunContext,
    transport_id: &str,
    workload_id: &str,
) -> Result<Arc<dyn CanonicalWorkloadExecution>> {
    context
        .product_registry()
        .canonical_execution(transport_id)
        .ok_or_else(|| require_alternate_execution_error(transport_id, workload_id))
}

/// Emit the `Debug` impl every built-in workload factory shares: the bare type
/// name, since these factories carry only injected collaborators with no
/// inspectable state worth formatting.
macro_rules! workload_factory_debug {
    ($ty:ident) => {
        impl fmt::Debug for $ty {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(stringify!($ty))
            }
        }
    };
}

/// Register the built-in executable workloads (`scheduled`, `graph`).
pub fn register_online_workloads(
    registry: &mut crate::runtime::extensions::AIPerfRegistry,
) -> Result<()> {
    crate::runtime::extensions::BuiltinOnlineWorkloads::apply(
        registry,
        &WorkloadFactoryBindings::default(),
    )
}

/// Register static accuracy with distribution-selected preparation factories.
pub fn register_http_static_accuracy_workload_with_factories(
    registry: &mut crate::runtime::extensions::AIPerfRegistry,
    tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
    evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
) -> Result<()> {
    registry.register_workload(Arc::new(StaticAccuracyWorkloadFactoryV2::new(
        tokenizers,
        evaluator_factory,
    )))
}

/// Built-in scheduled workload for native transports.
struct ScheduledWorkloadFactoryV2 {
    tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
}

fn scheduled_workload_factory(
    bindings: &WorkloadFactoryBindings,
) -> Result<Arc<dyn WorkloadFactory>> {
    Ok(Arc::new(ScheduledWorkloadFactoryV2 {
        tokenizers: bindings.tokenizers(),
    }))
}

workload_factory_debug!(ScheduledWorkloadFactoryV2);

crate::register_workload!(
    crate::runtime::extensions::declaration::WorkloadRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_online_workloads_bundle_type_id,
        origin: aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "ScheduledWorkloadFactoryV2",
        },
        id: "scheduled",
        register: |registry, bindings| {
            crate::runtime::extensions::declaration::register_declared_workload(
                registry,
                "scheduled",
                scheduled_workload_factory(bindings)?,
            )
        },
    }
);

impl WorkloadFactory for ScheduledWorkloadFactoryV2 {
    fn descriptor(&self) -> &'static WorkloadDescriptor {
        &SCHEDULED_WORKLOAD_DESCRIPTOR
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        let config = decode_dataset_workload_config(authored, "scheduled workload config")?;
        validate_common_workload(
            config.worker_count,
            &config.dataset,
            &config.tokenizer,
            &config.phases,
        )?;
        Ok(Box::new(config))
    }

    fn requirements(&self, _config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        Ok(inference_workload_requirements())
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<()> {
        match resolve_native_execution(context, transport, typed_transport(run)?)? {
            Some(binding) => {
                let scheduled =
                    workload_config::<ScheduledWorkloadConfigV2>(workload, "scheduled")?;
                binding.validate_run(run, &context.endpoint_profile_set())?;
                validate_authored_tokenizer(&scheduled.tokenizer)
            }
            None => {
                let scheduled =
                    workload_config::<ScheduledWorkloadConfigV2>(workload, "scheduled")?;
                require_canonical_execution(context, transport_id, "scheduled")?.validate_transport(
                    run,
                    context,
                    transport,
                    &crate::runtime::registry::CanonicalWorkloadValidation {
                        kind: aiperf_workloads::plan::CanonicalWorkloadKind::Scheduled,
                        workers: scheduled.worker_count,
                        phases: scheduled.phases.clone(),
                    },
                )
            }
        }
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        let workload =
            workload_config::<ScheduledWorkloadConfigV2>(workload.as_ref(), "scheduled")?;
        // Resolve the binding before lowering so the readiness probe can run on
        // its own thread while the CPU-bound dataset load proceeds. This
        // overlaps readiness with preparation; it does not gate preparation on
        // readiness, so an unreachable endpoint still pays the load cost. Only
        // the error precedence matches the oracle.
        let binding = resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)?;
        let probe = match binding.as_ref() {
            Some(binding)
                if should_overlap_readiness(
                    binding.readiness_enabled(),
                    binding.uses_virtual_clock(),
                ) =>
            {
                Some(overlapped_readiness_probe(run, context)?)
            }
            _ => None,
        };
        // One recorder owns the whole preparation envelope so the readiness
        // probe, which runs concurrently on a scoped thread, is recorded on the
        // same timeline as the dataset load. The publisher writes the record on
        // drop, so a failed or unwound load still leaves an honest record.
        let mut publisher = DatasetLoadTimingPublisher::new(run);
        // The lowering result is carried, not `?`-ed: the oracle reports a
        // dataset failure only after the readiness probe has been joined. The
        // record therefore covers the load envelope and is published before
        // endpoint preparation, so `total_ns` never absorbs that work.
        let lowered_and_probe = match probe {
            Some(probe) => std::thread::scope(|scope| {
                let probe_timing = publisher.recorder();
                let worker = scope.spawn(move || {
                    let _readiness = probe_timing.map(|timing| {
                        timing.note_readiness_probe_overlapped();
                        timing.span("readiness_probe")
                    });
                    probe.run()
                });
                let lowered = lower_scheduled_with_published_corpus(
                    run,
                    context.lowering_context(),
                    workload,
                    self.tokenizers.as_ref(),
                    media_generator_factory(context)?,
                    publisher.recorder(),
                );
                let probe_result = worker
                    .join()
                    .map_err(|_| anyhow!("endpoint readiness probe worker panicked"))?;
                Ok::<_, anyhow::Error>((lowered, Some(probe_result)))
            }),
            None => Ok((
                lower_scheduled_with_published_corpus(
                    run,
                    context.lowering_context(),
                    workload,
                    self.tokenizers.as_ref(),
                    media_generator_factory(context)?,
                    publisher.recorder(),
                ),
                None,
            )),
        };
        match &lowered_and_probe {
            Ok((lowered, _)) => match lowered {
                Ok(_) => publisher.succeeded(),
                Err(error) => publisher.note_failure(error),
            },
            Err(error) => publisher.note_failure(error),
        }
        // Publish now, at the end of the load envelope.
        drop(publisher);
        let (lowered, probe_result) = lowered_and_probe?;
        // Endpoint error precedence: the oracle never reaches dataset work with
        // a dead endpoint, so a readiness failure wins over a simultaneous
        // dataset failure.
        let readiness_already_waited = probe_result.is_some();
        let plan = overlapped_outcome(lowered, probe_result)?;
        match binding {
            Some(binding) => {
                prepare_native_operation(run, context, plan, binding, readiness_already_waited)
            }
            None => require_canonical_execution(context, transport_id, "scheduled")?
                .prepare(run, context, transport, plan),
        }
    }

    fn prepare_distributed_corpus(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: &dyn ValidatedWorkloadConfig,
    ) -> Result<crate::runtime::registry::DistributedPreparedCorpus> {
        let workload = workload_config::<ScheduledWorkloadConfigV2>(workload, "scheduled")?;
        ensure!(
            !scheduled_agentic_replay_requested(run)?,
            "scheduled Mooncake agentic_replay does not support distributed worker groups; use single-process centralized execution"
        );
        let plan = lower_scheduled(
            run,
            context.lowering_context(),
            workload,
            self.tokenizers.as_ref(),
            media_generator_factory(context)?,
        )?;
        let NativeDatasetPlan::PreparedLinear(input) = &plan.dataset else {
            bail!("scheduled publication requires a prepared linear dataset");
        };
        let facts = crate::runtime::execute::entrypoints::scheduled_distributed_corpus_facts(
            input,
            &workload.phases,
            &run.benchmark_id,
            aiperf_core::rng::RngRoot::new(run.random_seed),
            run.cfg.ignore_trace_delays,
        )?;
        let snapshot =
            crate::phase::precache::RuntimePreparedInputSnapshot::from_scheduled_corpus_plan(
                &plan,
                scheduled_corpus_request(run, workload, &plan.tokenizer)?,
            )?;
        Ok(crate::runtime::registry::DistributedPreparedCorpus {
            facts: Some(facts),
            snapshot,
        })
    }

    fn tokenizer_for_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: &dyn ValidatedWorkloadConfig,
    ) -> Result<Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>> {
        let workload = workload_config::<ScheduledWorkloadConfigV2>(workload, "scheduled")?;
        let (_, _, _, tokenizer) = prepare_scheduled_endpoint_and_tokenizer(
            run,
            context.lowering_context(),
            &workload.tokenizer,
            self.tokenizers.as_ref(),
            PreparationDiagnostics::TimeFree,
        )?;
        Ok(Some(tokenizer))
    }

    fn materialize_prepared_input(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: Box<dyn ValidatedWorkloadConfig>,
    ) -> Result<crate::runtime::registry::MaterializedWorkloadInput> {
        let workload =
            workload_config::<ScheduledWorkloadConfigV2>(workload.as_ref(), "scheduled")?;
        let plan = lower_scheduled(
            run,
            context.lowering_context(),
            workload,
            self.tokenizers.as_ref(),
            media_generator_factory(context)?,
        )?;
        publish_prepared_corpus_if_requested(
            &plan,
            scheduled_corpus_request(run, workload, &plan.tokenizer)?,
        )?;
        let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(&plan)?;
        Ok(crate::runtime::registry::MaterializedWorkloadInput {
            snapshot,
            tokenizer: Some(plan.tokenizer),
        })
    }

    fn prepare_with_restored_dataset(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
        tokenizer: Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>,
        dataset: NativeDatasetPlan,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        let workload =
            workload_config::<ScheduledWorkloadConfigV2>(workload.as_ref(), "scheduled")?;
        let NativeDatasetPlan::PreparedLinear(dataset) = dataset else {
            bail!(
                "prepared-input archive does not contain a scheduled dataset for workload \
                 {:?}",
                self.descriptor().id
            );
        };
        let tokenizer = tokenizer.ok_or_else(|| {
            anyhow!("scheduled prepared-input restoration requires effective tokenizer identity")
        })?;
        let (prepared_endpoint, endpoint_id, primary_model_name) =
            prepare_scheduled_endpoint(run, context.lowering_context())?;
        // No recorder: the archive member read, its decode and
        // `snapshot.restore` all run in the coordinator before this call
        // (`coordinator.rs`), so a record written here would cover only the bind
        // and would report a load whose dominant reconstruction phase was never
        // measured as measured. `bind_agentic_replay_dataset` declines for the
        // same reason.
        let plan = bind_restored_scheduled_dataset(
            run,
            context.lowering_context(),
            workload,
            prepared_endpoint,
            endpoint_id,
            primary_model_name,
            tokenizer,
            dataset,
            None,
        )?;
        match resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)? {
            Some(binding) => prepare_native_operation(run, context, plan, binding, false),
            None => require_canonical_execution(context, transport_id, "scheduled")?
                .prepare(run, context, transport, plan),
        }
    }

    fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        if resolve_native_execution(context, transport, typed_transport(run)?)?.is_none() {
            return Ok(None);
        }
        let workload = workload_config::<ScheduledWorkloadConfigV2>(workload, "scheduled")?;
        ensure!(
            !scheduled_agentic_replay_requested(run)?,
            "scheduled Mooncake agentic_replay does not support distributed worker groups; use single-process centralized execution"
        );
        // Corpus facts are a controller-side planning read, not the measured
        // product load; never collect or publish load timings from here.
        let plan = lower_scheduled_with_published_corpus(
            run,
            context.lowering_context(),
            workload,
            self.tokenizers.as_ref(),
            media_generator_factory(context)?,
            None,
        )?;
        let NativeDatasetPlan::PreparedLinear(input) = &plan.dataset else {
            bail!("scheduled facts require a prepared linear dataset");
        };
        Ok(Some(
            crate::runtime::execute::entrypoints::scheduled_distributed_corpus_facts(
                input,
                &workload.phases,
                &run.benchmark_id,
                aiperf_core::rng::RngRoot::new(run.random_seed),
                run.cfg.ignore_trace_delays,
            )?,
        ))
    }
}

/// Built-in graph workload for native transports.
struct GraphWorkloadFactoryV2 {
    tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
}

fn graph_workload_factory(bindings: &WorkloadFactoryBindings) -> Result<Arc<dyn WorkloadFactory>> {
    Ok(Arc::new(GraphWorkloadFactoryV2 {
        tokenizers: bindings.tokenizers(),
    }))
}

workload_factory_debug!(GraphWorkloadFactoryV2);

crate::register_workload!(
    crate::runtime::extensions::declaration::WorkloadRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_online_workloads_bundle_type_id,
        origin: aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "GraphWorkloadFactoryV2",
        },
        id: "graph",
        register: |registry, bindings| {
            crate::runtime::extensions::declaration::register_declared_workload(
                registry,
                "graph",
                graph_workload_factory(bindings)?,
            )
        },
    }
);

impl WorkloadFactory for GraphWorkloadFactoryV2 {
    fn descriptor(&self) -> &'static WorkloadDescriptor {
        &GRAPH_WORKLOAD_DESCRIPTOR
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        let config = decode_dataset_workload_config(authored, "graph workload config")?;
        validate_common_workload(
            config.worker_count,
            &config.dataset,
            &config.tokenizer,
            &config.phases,
        )?;
        Ok(Box::new(config))
    }

    fn requirements(&self, _config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        Ok(inference_workload_requirements())
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<()> {
        match resolve_native_execution(context, transport, typed_transport(run)?)? {
            Some(binding) => {
                let graph = workload_config::<GraphWorkloadConfigV2>(workload, "graph")?;
                binding.validate_run(run, &context.endpoint_profile_set())?;
                ensure!(
                    run.cfg
                        .models
                        .as_ref()
                        .is_some_and(|models| models.items.len() == 1),
                    "online graph execution requires exactly one default model"
                );
                validate_authored_tokenizer(&graph.tokenizer)?;
                // The legacy AgentX path owns its own loader (weka reconstruction),
                // so it does not go through the graph-input identity validation.
                if selects_trajectory_weka_lowering(run, graph)? {
                    return Ok(());
                }
                if dag_agentic::wants_dag_agentic(run, graph)? {
                    dag_agentic::validate_dag_agentic_run(run, graph)?;
                    return dag_agentic::validate_dag_agentic_system_prompt(
                        context.lowering_context(),
                        graph,
                    );
                }
                validate_graph_engine_route(run, graph)?;
                context.graph_inputs().validate_identity(&graph.dataset)?;
                Ok(())
            }
            None => {
                let graph = workload_config::<GraphWorkloadConfigV2>(workload, "graph")?;
                ensure!(
                    run.cfg
                        .models
                        .as_ref()
                        .is_some_and(|models| models.items.len() == 1),
                    "online graph execution requires exactly one default model"
                );
                validate_authored_tokenizer(&graph.tokenizer)?;
                if dag_agentic::wants_dag_agentic(run, graph)? {
                    dag_agentic::validate_dag_agentic_run(run, graph)?;
                    dag_agentic::validate_dag_agentic_system_prompt(
                        context.lowering_context(),
                        graph,
                    )?;
                } else if !selects_trajectory_weka_lowering(run, graph)? {
                    validate_graph_engine_route(run, graph)?;
                    context.graph_inputs().validate_identity(&graph.dataset)?;
                }
                require_canonical_execution(context, transport_id, "graph")?.validate_transport(
                    run,
                    context,
                    transport,
                    &crate::runtime::registry::CanonicalWorkloadValidation {
                        kind: aiperf_workloads::plan::CanonicalWorkloadKind::Graph,
                        workers: graph.worker_count,
                        phases: graph.phases.clone(),
                    },
                )
            }
        }
    }

    fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        let Some(_binding) = resolve_native_execution(context, transport, typed_transport(run)?)?
        else {
            return Ok(None);
        };
        let workload = workload_config::<GraphWorkloadConfigV2>(workload, "graph")?;
        // `dag_jsonl` agentic replay (the AgentPerf v2 loop included) is
        // controller-owned agentic replay exactly like the WEKA lowering: the
        // controller lowers the authored source to drive its one driver, and
        // every worker group compiles the same source to rebuild the nodes it
        // is handed. It never publishes a prepared corpus (see
        // `prepare_distributed_corpus`), so every process lowers it locally.
        if dag_agentic::wants_dag_agentic(run, workload)? {
            let (plan, tokenizer) = dag_agentic::lower_dag_agentic(
                run,
                context.lowering_context(),
                workload,
                self.tokenizers.as_ref(),
            )?;
            return legacy_agentic_facts_from_plan(run, context, plan, tokenizer).map(Some);
        }
        // The legacy AgentX weka path is agentic replay: under controller-owned
        // routing the controller drives it node by node, so it lowers the run
        // exactly as every worker group will and keeps that lowering for the
        // whole run (tokenizer and compiled WEKA corpus included).
        if selects_trajectory_weka_lowering(run, workload)? {
            return legacy_agentic_corpus_facts(run, context, workload, self.tokenizers.as_ref())
                .map(Some);
        }
        // Lowered exactly the way the run itself will lower it, so the count
        // reported here is the same root-template list the worker groups'
        // phase sources index into.
        //
        // Unlike the scheduled facts path, which is told never to publish load
        // timings, this lowering now writes a record when it takes a
        // published-corpus branch: those branches record the restore they
        // perform. A legacy WEKA distributed controller that lowers here with
        // `AIPERF_PREPARED_CORPUS_PATH` and `AIPERF_DATASET_TIMING` set
        // therefore publishes a planning read as the run's load record, which it
        // did not do before those branches recorded anything. Tracking that
        // suppression is a follow-up.
        let plan = lower_graph_with_published_corpus(
            run,
            context.lowering_context(),
            workload,
            self.tokenizers.as_ref(),
        )?;
        let graph = match &plan.dataset {
            NativeDatasetPlan::Graph(graph) => graph,
            NativeDatasetPlan::PreparedLinear(_)
            | NativeDatasetPlan::StaticAccuracy(_)
            | NativeDatasetPlan::Agent(_) => {
                return Err(anyhow!(
                    "graph lowering produced an incompatible dataset plan"
                ));
            }
        };
        // The pure facts builder is also used by HTTP publication after its one lowering.
        let _ = graph;
        Ok(Some(graph_corpus_facts_from_plan(run, &plan)?))
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        let workload = workload_config::<GraphWorkloadConfigV2>(workload.as_ref(), "graph")?;
        let plan = lower_graph_with_published_corpus(
            run,
            context.lowering_context(),
            workload,
            self.tokenizers.as_ref(),
        )?;
        match resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)? {
            Some(binding) => prepare_native_operation(run, context, plan, binding, false),
            None => require_canonical_execution(context, transport_id, "graph")?
                .prepare(run, context, transport, plan),
        }
    }

    fn prepare_distributed_corpus(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: &dyn ValidatedWorkloadConfig,
    ) -> Result<crate::runtime::registry::DistributedPreparedCorpus> {
        let workload = workload_config::<GraphWorkloadConfigV2>(workload, "graph")?;
        if dag_agentic::wants_dag_agentic(run, workload)? {
            return Err(dag_agentic::refuse_prepared_corpus(
                "a prepared distributed corpus",
            ));
        }
        refuse_graph_loop_route(run, workload, "a prepared distributed corpus")?;
        ensure!(
            !workload.recorded_agent_default,
            "prepared corpus cannot omit recorded-agent-default provenance validation"
        );
        let (snapshot, facts) = if selects_trajectory_weka_lowering(run, workload)? {
            let (plan, tokenizer) = lower_legacy_agentic_with_tokenizer(
                run,
                context.lowering_context(),
                workload,
                self.tokenizers.as_ref(),
            )?;
            let snapshot =
                crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
                    &plan,
                    graph_corpus_request(run, workload, &plan.tokenizer)?,
                )?;
            (
                snapshot,
                legacy_agentic_facts_from_plan(run, context, plan, tokenizer)?,
            )
        } else {
            let plan = lower_graph(
                run,
                context.lowering_context(),
                workload,
                self.tokenizers.as_ref(),
            )?;
            let snapshot =
                crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
                    &plan,
                    graph_corpus_request(run, workload, &plan.tokenizer)?,
                )?;
            (snapshot, graph_corpus_facts_from_plan(run, &plan)?)
        };
        Ok(crate::runtime::registry::DistributedPreparedCorpus {
            facts: Some(facts),
            snapshot,
        })
    }

    fn tokenizer_for_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: &dyn ValidatedWorkloadConfig,
    ) -> Result<Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>> {
        let workload = workload_config::<GraphWorkloadConfigV2>(workload, "graph")?;
        Ok(Some(lower_workload_tokenizer(
            run,
            context.lowering_context().endpoints(),
            context.lowering_context().endpoint_profiles_slice(),
            &workload.tokenizer,
            self.tokenizers.as_ref(),
        )?))
    }

    fn materialize_prepared_input(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: Box<dyn ValidatedWorkloadConfig>,
    ) -> Result<crate::runtime::registry::MaterializedWorkloadInput> {
        let workload = workload_config::<GraphWorkloadConfigV2>(workload.as_ref(), "graph")?;
        if dag_agentic::wants_dag_agentic(run, workload)? {
            return Err(dag_agentic::refuse_prepared_corpus(
                "a materialized prepared-input cache",
            ));
        }
        refuse_graph_loop_route(
            run,
            workload,
            "a materialized prepared-input cache (aiperf cache create)",
        )?;
        let plan = if selects_trajectory_weka_lowering(run, workload)? {
            lower_legacy_agentic(
                run,
                context.lowering_context(),
                workload,
                self.tokenizers.as_ref(),
            )?
        } else {
            lower_graph(
                run,
                context.lowering_context(),
                workload,
                self.tokenizers.as_ref(),
            )?
        };
        if let Some(path) = aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV) {
            ensure!(
                !workload.recorded_agent_default,
                "prepared corpus cannot omit recorded-agent-default provenance validation"
            );
            let snapshot =
                crate::phase::precache::RuntimePreparedInputSnapshot::from_graph_corpus_plan(
                    &plan,
                    graph_corpus_request(run, workload, &plan.tokenizer)?,
                )?;
            publish_prepared_corpus_bytes(Path::new(&path), &snapshot.encode()?)?;
        }
        let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(&plan)?;
        Ok(crate::runtime::registry::MaterializedWorkloadInput {
            snapshot,
            tokenizer: Some(plan.tokenizer),
        })
    }

    fn prepare_with_restored_dataset(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
        tokenizer: Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>,
        dataset: NativeDatasetPlan,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        let workload = workload_config::<GraphWorkloadConfigV2>(workload.as_ref(), "graph")?;
        if dag_agentic::wants_dag_agentic(run, workload)? {
            return Err(dag_agentic::refuse_prepared_corpus(
                "a restored prepared-input cache",
            ));
        }
        let tokenizer = tokenizer.ok_or_else(|| {
            anyhow!("graph prepared-input restoration requires effective tokenizer identity")
        })?;
        // No recorder: the archive decode and restore run in the coordinator
        // before this call, so a record here would cover only the tokenizer
        // resolution and would misreport an unmeasured load as collected.
        let plan = bind_restored_graph_dataset(
            run,
            context.lowering_context(),
            workload,
            tokenizer,
            dataset,
        )?;
        match resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)? {
            Some(binding) => prepare_native_operation(run, context, plan, binding, false),
            None => require_canonical_execution(context, transport_id, "graph")?
                .prepare(run, context, transport, plan),
        }
    }
}

fn graph_corpus_facts_from_plan(
    run: &BenchmarkRun,
    plan: &NativeWorkloadPlan,
) -> Result<crate::kernel::distributed_hooks::DistributedCorpusFacts> {
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        bail!("graph publication requires a finite graph dataset");
    };
    let full_pass_root_counts = if graph.input.is_request_replay() {
        // The executed request-only phase intentionally has no session stop.
        // Recover the authored full-pass indices from the public input and use
        // the already-shaped replay bundle for controller admission.
        aiperf_core::model::report::export_config::authored_full_pass_phase_indices(&plan.export)
            .into_iter()
            .map(|index| (index, graph.input.programs.len()))
            .collect()
    } else {
        plan.phases
            .iter()
            .enumerate()
            .filter(|(_, phase)| {
                phase
                    .common()
                    .sessions
                    .is_some_and(aiperf_core::config::model::phase::PhaseSessions::is_all)
            })
            .map(|(index, phase)| {
                aiperf_workloads::graph::phase_runtime::full_pass_sampleable_root_count(
                    &graph.input,
                    phase,
                    graph.t_star_window,
                )
                .map(|count| (index, count))
            })
            .collect::<Result<BTreeMap<_, _>>>()?
    };
    let full_pass_export_session_counts = if graph.input.is_request_replay() {
        aiperf_core::model::report::export_config::authored_full_pass_phase_indices(&plan.export)
            .into_iter()
            .map(|index| {
                (
                    index,
                    aiperf_workloads::input::graph_input::request_replay_session_count(
                        &graph.input,
                    ),
                )
            })
            .collect()
    } else {
        BTreeMap::new()
    };
    Ok(crate::kernel::distributed_hooks::DistributedCorpusFacts {
        cache_bust: None,
        graph: Some(
            crate::kernel::distributed_hooks::DistributedGraphCorpusFacts {
                input_format: graph.input.metadata.format.clone(),
                root_count: graph.input.metadata.root_count,
                node_count: graph.input.metadata.node_count,
                phase_count: plan.phases.len(),
                // The controller drives the graph loop's lanes; worker
                // groups rebuild each lane instance from their own
                // lowering and refuse one of a different loop. The
                // controller bounds the WARMUP phase it composes by one
                // primer credit per primed lane (one credit can carry
                // several primer requests).
                graph_loop: graph
                    .loop_plan
                    .as_ref()
                    .map(|loop_plan| {
                        Ok::<_, anyhow::Error>(
                            crate::kernel::distributed_hooks::DistributedGraphLoopFacts {
                                primed_lanes: loop_plan.primed_lanes(),
                                loop_digest: loop_plan.digest()?,
                            },
                        )
                    })
                    .transpose()?,
                full_pass_root_counts,
                full_pass_export_session_counts,
            },
        ),
        agent_task_source: None,
        sampleable_capacity: graph.input.programs.len(),
        sampling_strategy: graph
            .t_star_window
            .sampling_strategy
            .as_wire_str()
            .to_owned(),
        turns_by_draw_position: None,
        sampler_root: aiperf_core::rng::RngRoot::new(run.random_seed),
        fixed_schedules: Vec::new(),
        phase_identities: crate::kernel::distributed_hooks::configured_phase_identities(
            &plan.phases,
        ),
        profile_metric_coverage:
            crate::kernel::profile_metric_coverage::ProfileMetricCoveragePlan::new(
                &plan.phases,
                &plan.authored_phase_indices,
            ),
        recorded_replay_provenance: plan.recorded_replay_provenance.clone(),
        agentic: None,
        // A graph loop's synthesized WARMUP has no authored origin; the
        // controller re-keys exported phase artifacts through this map.
        authored_phase_indices: plan.authored_phase_indices.clone(),
        dataset_provenance: graph.remote_provenance.clone(),
    })
}

/// Built-in static-accuracy workload (HTTP only).
pub struct StaticAccuracyWorkloadFactoryV2 {
    tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
    evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
}

impl StaticAccuracyWorkloadFactoryV2 {
    /// Construct the workload from composition-root-selected collaborators.
    #[must_use]
    pub fn new(
        tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
        evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
    ) -> Self {
        Self {
            tokenizers,
            evaluator_factory,
        }
    }
}

workload_factory_debug!(StaticAccuracyWorkloadFactoryV2);

impl WorkloadFactory for StaticAccuracyWorkloadFactoryV2 {
    fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        _transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        let workload =
            workload_config::<StaticAccuracyWorkloadConfigV2>(workload, "static_accuracy")?;
        let plan = lower_static_accuracy(
            run,
            context,
            workload,
            self.tokenizers.as_ref(),
            self.evaluator_factory.clone(),
        )?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("creating accuracy corpus admission runtime")?;
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async {
            let mut accuracy = crate::runtime::execute::entrypoints::prepare_static_accuracy(&plan)
                .await?
                .ok_or_else(|| anyhow!("accuracy corpus admission requires an evaluator"))?;
            let mut facts = accuracy.dataset.distributed_corpus_facts();
            // The accuracy run executes the same scheduled phase program the
            // controller admits here, so its members' terminal lifecycle
            // carriers validate against the same configured identities.
            facts.phase_identities =
                crate::kernel::distributed_hooks::configured_phase_identities(&plan.phases);
            facts.profile_metric_coverage =
                crate::kernel::profile_metric_coverage::ProfileMetricCoveragePlan::new(
                    &plan.phases,
                    &plan.authored_phase_indices,
                );
            facts.authored_phase_indices = plan.authored_phase_indices.clone();
            crate::runtime::execute::entrypoints::finish_accuracy_lifecycle(
                Ok(Some(facts)),
                Some(&mut accuracy),
            )
            .await
        })
    }

    fn descriptor(&self) -> &'static WorkloadDescriptor {
        &STATIC_ACCURACY_WORKLOAD_DESCRIPTOR
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        let config = strict_decode::<StaticAccuracyWorkloadConfigV2>(
            authored,
            "static accuracy workload config",
        )?;
        validate_common_workload(
            config.worker_count,
            &config.dataset,
            &config.tokenizer,
            &config.phases,
        )?;
        Ok(Box::new(config))
    }

    fn requirements(&self, _config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        Ok(inference_workload_requirements())
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        _transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<()> {
        ensure!(
            transport_id == "http",
            "static accuracy execution runs only over the http transport"
        );
        validate_online_run(&context.endpoint_profile_set())?;
        validate_static_accuracy_endpoint(context)?;
        ensure!(
            run.cfg
                .models
                .as_ref()
                .is_some_and(|models| models.items.len() == 1),
            "static accuracy execution requires exactly one model"
        );
        let workload =
            workload_config::<StaticAccuracyWorkloadConfigV2>(workload, "static_accuracy")?;
        validate_authored_tokenizer(&workload.tokenizer)?;
        StaticAccuracyConfigV2::decode(&workload.accuracy).map(drop)
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        ensure!(
            transport_id == "http",
            "static accuracy execution runs only over the http transport"
        );
        let binding = resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)?
            .ok_or_else(|| {
                anyhow::anyhow!("static accuracy execution runs only over the http transport")
            })?;
        let workload = workload_config::<StaticAccuracyWorkloadConfigV2>(
            workload.as_ref(),
            "static_accuracy",
        )?;
        let plan = lower_static_accuracy(
            run,
            context,
            workload,
            self.tokenizers.as_ref(),
            self.evaluator_factory.clone(),
        )?;
        prepare_native_operation(run, context, plan, binding, false)
    }

    fn tokenizer_for_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: &dyn ValidatedWorkloadConfig,
    ) -> Result<Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>> {
        let workload =
            workload_config::<StaticAccuracyWorkloadConfigV2>(workload, "static_accuracy")?;
        Ok(Some(lower_workload_tokenizer(
            run,
            context.lowering_context().endpoints(),
            context.lowering_context().endpoint_profiles_slice(),
            &workload.tokenizer,
            self.tokenizers.as_ref(),
        )?))
    }

    fn materialize_prepared_input(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: Box<dyn ValidatedWorkloadConfig>,
    ) -> Result<crate::runtime::registry::MaterializedWorkloadInput> {
        let workload = workload_config::<StaticAccuracyWorkloadConfigV2>(
            workload.as_ref(),
            "static_accuracy",
        )?;
        let mut plan = lower_static_accuracy(
            run,
            context,
            workload,
            self.tokenizers.as_ref(),
            self.evaluator_factory.clone(),
        )?;
        let NativeDatasetPlan::StaticAccuracy(spec) = &mut plan.dataset else {
            bail!("static accuracy lowered to an unexpected dataset kind");
        };
        // Archive creation loads problems but never grades (the prepared-page
        // export is fail-closed on this evaluator): skip the grade/v1 pool so
        // precache behavior stays unchanged — the pool-at-load refusal
        // belongs to runs, and a pool would only start and stop unused here.
        spec.process.grader_pool_start = crate::capture::accuracy::native::GraderPoolStart::Never;
        let config = aiperf_results::accuracy::protocol::EvaluatorLoadConfig {
            tasks: spec.tasks.clone(),
            n_shots: spec.n_shots,
            enable_cot: spec.enable_cot,
            system_prompt: spec.system_prompt.clone(),
            max_problems: None,
            max_tokens: None,
            seed: run.random_seed.unwrap_or(0),
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("creating accuracy cache preparation runtime")?;
        let local = tokio::task::LocalSet::new();
        let prepared = local.block_on(&runtime, async {
            let mut evaluator = spec.evaluator_factory.spawn(&spec.process).await?;
            let capture = async {
                let loaded = evaluator
                    .load_with_grader(&spec.benchmark, &config, spec.grader.as_deref())
                    .await?;
                ensure!(
                    0 < loaded.problem_count && loaded.problem_count <= 1_000_000,
                    "accuracy archive problem count must be in 1..=1000000"
                );
                let identity = evaluator.identity().clone();
                let mut items = Vec::with_capacity(loaded.problem_count);
                while items.len() < loaded.problem_count {
                    let offset = items.len();
                    let page = evaluator.export_prepared_page(offset, 16).await?;
                    ensure!(
                        !page.items.is_empty()
                            && page.next_offset == offset + page.items.len()
                            && page.next_offset <= loaded.problem_count
                            && page.done == (page.next_offset == loaded.problem_count),
                        "accuracy evaluator returned an invalid private problem page"
                    );
                    items.extend(page.items);
                }
                let mut ids = std::collections::BTreeSet::new();
                ensure!(
                    items
                        .iter()
                        .all(|item| ids.insert(item.problem.problem_id.clone())),
                    "accuracy evaluator exported duplicate problem IDs"
                );
                Ok::<_, anyhow::Error>(
                    aiperf_results::accuracy::protocol::EvaluatorPreparedArchive {
                        identity,
                        loaded,
                        config,
                        grader_override: spec.grader.clone(),
                        items,
                    },
                )
            }
            .await;
            let shutdown = evaluator.shutdown().await;
            let prepared = capture?;
            shutdown.context("shutting down accuracy cache evaluator")?;
            Ok::<_, anyhow::Error>(prepared)
        })?;
        spec.prepared = Some(Arc::new(prepared));
        let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::from_plan(&plan)?;
        Ok(crate::runtime::registry::MaterializedWorkloadInput {
            snapshot,
            tokenizer: Some(plan.tokenizer),
        })
    }

    fn prepare_with_restored_dataset(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
        tokenizer: Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>,
        dataset: NativeDatasetPlan,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        ensure!(
            transport_id == "http",
            "static accuracy requires http transport"
        );
        let binding = resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)?
            .ok_or_else(|| anyhow!("static accuracy requires http transport"))?;
        let workload = workload_config::<StaticAccuracyWorkloadConfigV2>(
            workload.as_ref(),
            "static_accuracy",
        )?;
        let NativeDatasetPlan::StaticAccuracy(mut restored) = dataset else {
            bail!("archive does not contain static accuracy input");
        };
        ensure!(
            restored.prepared.is_some(),
            "archive omitted prepared grading truth"
        );
        let fresh = StaticAccuracyConfigV2::decode(&workload.accuracy)?
            .lower(self.evaluator_factory.clone());
        restored.process = fresh.process;
        restored.evaluator_factory = fresh.evaluator_factory;
        let tokenizer = tokenizer.ok_or_else(|| {
            anyhow!(
                "static-accuracy prepared-input restoration requires effective tokenizer identity"
            )
        })?;
        let plan = build_common_plan(
            run,
            workload.worker_count,
            NativeDatasetPlan::StaticAccuracy(restored),
            tokenizer,
            &workload.phases,
            aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
                context.endpoint_profiles_handle(),
            ),
            CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
            None,
            context.lowering_context(),
        )?;
        prepare_native_operation(run, context, plan, binding, false)
    }
}

/// Built-in live-agent profile workload (`agent`, HTTP only): live agent
/// sessions as scheduled phase load (`WorkloadKind::Agent`).
///
/// The composition root supplies the environment source for the Docker
/// opt-in; a factory built without one refuses `environment.kind: docker` at
/// validation.
pub struct AgentWorkloadFactoryV2 {
    tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
    environments:
        Option<Arc<dyn aiperf_workloads::agent::api::environment::AgentEnvironmentFactorySource>>,
}

impl AgentWorkloadFactoryV2 {
    /// Construct the workload from composition-root-selected collaborators.
    #[must_use]
    pub fn new(
        tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
        environments: Option<
            Arc<dyn aiperf_workloads::agent::api::environment::AgentEnvironmentFactorySource>,
        >,
    ) -> Self {
        Self {
            tokenizers,
            environments,
        }
    }

    /// Decode the authored agent block and task-corpus source.
    fn decode(
        workload: &AgentWorkloadConfigV2,
    ) -> Result<(aiperf_core::config::model::agent::Agent, std::path::PathBuf)> {
        let agent: aiperf_core::config::model::agent::Agent =
            serde_json::from_str(workload.agent.get())
                .map_err(|error| anyhow!("agent workload config: {error}"))?;
        let dataset: aiperf_core::config::model::dataset::Dataset =
            serde_json::from_str(workload.dataset.get())
                .map_err(|error| anyhow!("agent workload dataset: {error}"))?;
        let aiperf_core::config::model::dataset::Dataset::AgentTasks(tasks) = dataset else {
            bail!("an agent run requires its dataset to be of type: agent_tasks");
        };
        Ok((agent, tasks.source.instructions))
    }

    /// Lower the authored workload into the canonical plan.
    fn lower(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: &AgentWorkloadConfigV2,
    ) -> Result<NativeWorkloadPlan> {
        let (agent, authored_instructions) = Self::decode(workload)?;
        let dataset: aiperf_core::config::model::dataset::Dataset =
            serde_json::from_str(workload.dataset.get())?;
        let dataset = context
            .source_overrides()
            .dataset_for_preparation(run, &dataset)?;
        let instructions = match dataset {
            aiperf_core::config::model::dataset::Dataset::AgentTasks(tasks) => {
                tasks.source.instructions
            }
            _ => authored_instructions,
        };
        let source = aiperf_workloads::scheduling::agent_task::AgentTaskSourceSnapshot::acquire(
            &instructions,
        )?;
        let plan = aiperf_workloads::scheduling::agent_task::AgentTaskPlan::from_source(
            agent,
            source,
            self.environments.clone(),
        )?
        .with_retry_seed(run.random_seed.unwrap_or(0));
        let tokenizer = lower_workload_tokenizer(
            run,
            context.lowering_context().endpoints(),
            context.lowering_context().endpoint_profiles_slice(),
            &workload.tokenizer,
            self.tokenizers.as_ref(),
        )?;
        build_common_plan(
            run,
            workload.worker_count,
            NativeDatasetPlan::Agent(Box::new(plan)),
            tokenizer,
            &workload.phases,
            aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
                context.endpoint_profiles_handle(),
            ),
            CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
            // Agent runs use the resilient default failure policy.
            None,
            context.lowering_context(),
        )
    }
}

workload_factory_debug!(AgentWorkloadFactoryV2);

impl WorkloadFactory for AgentWorkloadFactoryV2 {
    fn descriptor(&self) -> &'static WorkloadDescriptor {
        &AGENT_WORKLOAD_DESCRIPTOR
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        let config = strict_decode::<AgentWorkloadConfigV2>(authored, "agent workload config")?;
        validate_common_workload(
            config.worker_count,
            &config.dataset,
            &config.tokenizer,
            &config.phases,
        )?;
        Self::decode(&config)?;
        Ok(Box::new(config))
    }

    fn requirements(&self, _config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        Ok(inference_workload_requirements())
    }

    fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        _transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        let workload = workload_config::<AgentWorkloadConfigV2>(workload, "agent")?;
        let plan = self.lower(run, context, workload)?;
        let NativeDatasetPlan::Agent(agent) = plan.dataset else {
            bail!("agent lowering produced an incompatible dataset plan");
        };
        Ok(Some(
            crate::kernel::distributed_hooks::DistributedCorpusFacts {
                cache_bust: None,
                graph: None,
                agent_task_source: agent.source_snapshot(),
                sampleable_capacity: agent.task_count(),
                sampling_strategy: "sequential".to_owned(),
                // One controller credit covers the entire dynamic tool loop.
                turns_by_draw_position: Some(vec![1; agent.task_count()]),
                sampler_root: aiperf_core::rng::RngRoot::new(run.random_seed),
                fixed_schedules: Vec::new(),
                phase_identities: crate::kernel::distributed_hooks::configured_phase_identities(
                    &plan.phases,
                ),
                profile_metric_coverage:
                    crate::kernel::profile_metric_coverage::ProfileMetricCoveragePlan::new(
                        &plan.phases,
                        &plan.authored_phase_indices,
                    ),
                recorded_replay_provenance: None,
                agentic: None,
                authored_phase_indices: Vec::new(),
                dataset_provenance: None,
            },
        ))
    }

    /// The run-context refusals of the agent refusal list (the config-local
    /// ones live in `aiperf_core::config::validate`): the HTTP transport only (no
    /// dry-run dispatcher), the one chat-capture table
    /// over every endpoint profile (a non-chat dialect, `streaming: false`,
    /// `logprobs`/`top_logprobs` extras), endpoint extras naming a key the
    /// session tail byte-splices itself (`messages`, `tools`), `trajectory`
    /// other than `off`, and `environment.kind: docker` without an injected
    /// environment source.
    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        _transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<()> {
        ensure!(
            transport_id == "http",
            "agent runs execute only over the http transport (got {transport_id:?})"
        );
        validate_online_run(&context.endpoint_profile_set())?;
        ensure!(
            run.cfg
                .models
                .as_ref()
                .is_some_and(|models| models.items.len() == 1),
            "agent runs require exactly one model: the session envelope's wire model"
        );
        for (profile_id, profile) in context.endpoint_profiles() {
            ensure!(
                profile.endpoint_id.as_str() == "chat",
                "aiperf profile agent workloads support chat only; Responses/Messages agent profiles are available through aiperf eval run"
            );
            aiperf_core::endpoints::openai::validate_chat_capture(
                profile.endpoint_id.as_str(),
                profile.config.streaming,
                profile.config.extra.as_ref(),
            )
            .map_err(|error| {
                anyhow!("endpoint profile {profile_id:?} cannot carry agent sessions: {error}")
            })?;
            if let Some(extra) = profile.config.extra.as_ref() {
                for key in crate::phase::agent::session_runner::BYTE_SPLICED_PROFILE_EXTRA_KEYS {
                    ensure!(
                        !extra.contains_key(*key),
                        "endpoint profile {profile_id:?} extra {key:?} is written by the agent \
                         session itself and cannot be authored"
                    );
                }
            }
        }
        let workload = workload_config::<AgentWorkloadConfigV2>(workload, "agent")?;
        validate_authored_tokenizer(&workload.tokenizer)?;
        let (agent, _) = Self::decode(workload)?;
        ensure!(
            agent.trajectory == aiperf_core::model::agent::spec::TrajectoryMode::Off,
            "agent.trajectory must be off under `aiperf profile` in this release; \
             trajectories are recorded by `aiperf eval`"
        );
        if agent.environment.kind == aiperf_core::config::model::agent::AgentEnvironmentKind::Docker
        {
            ensure!(
                self.environments.is_some(),
                "agent.environment.kind: docker needs the Docker agent environment, which this \
                 runner distribution does not provide"
            );
        }
        Ok(())
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        ensure!(
            transport_id == "http",
            "agent runs execute only over the http transport"
        );
        let binding = resolve_native_execution(context, transport.as_ref(), typed_transport(run)?)?
            .ok_or_else(|| anyhow!("agent runs execute only over the http transport"))?;
        let workload = workload_config::<AgentWorkloadConfigV2>(workload.as_ref(), "agent")?;
        let plan = self.lower(run, context, workload)?;
        prepare_native_operation(run, context, plan, binding, false)
    }
}

/// Build a prepared operation using its [`NativeTransportExecution`] binding.
fn prepare_native_operation(
    run: &BenchmarkRun,
    context: &RunContext,
    mut plan: NativeWorkloadPlan,
    binding: Arc<dyn NativeTransportExecution>,
    readiness_already_waited: bool,
) -> Result<Box<dyn PreparedRunnerOperation>> {
    // Capture generic locks while the original run is still available. The artifact
    // writer otherwise sees only recorded-corpus admission, which does not own all
    // generic locks (for example ignore_trace_delays).
    if let Some(generic) = crate::runtime::coordinator::effective_scenario_submission(&run.cfg)? {
        let submission = plan
            .export
            .genai_perf
            .envelope
            .submission
            .get_or_insert_with(|| generic.clone());
        submission.merge(&generic);
        crate::kernel::distributed_hooks::ReplayScenarioOutcome::from_admission(
            Some(submission),
            plan.recorded_replay_provenance.as_ref(),
        )
        .apply_to_submission(submission);
    }
    // The driver selects its clock from the resolved transport binding.
    plan.virtual_worker_width = binding.virtual_worker_width(plan.workers);
    plan.transport = Some(binding.clone());
    let report_facts = native_plan_report_facts(&plan)?;
    let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &plan.endpoint;
    let endpoint_profile = Some(
        aiperf_workloads::scheduling::endpoint_plan::default_prepared_endpoint_profile(profiles)?,
    );
    let request_executor = binding.executor_factory_for_endpoint(endpoint_profile);
    // Readiness already ran on the overlapped probe thread, or this binding
    // never probes; either way execution must not prepare or wait again.
    let readiness = if readiness_already_waited || !binding.readiness_enabled() {
        None
    } else {
        Some(prepare_online_readiness(run, context, profiles)?)
    };
    let mut run_metadata = binding.run_metadata();
    // This is the same binding decision the native driver uses to select its
    // clock. Record the actual run basis rather than a nominal factory clock.
    run_metadata.insert(
        "clock".to_owned(),
        if binding.uses_virtual_clock() {
            "sim"
        } else {
            "real"
        }
        .to_owned(),
    );
    Ok(Box::new(PreparedNativeOperation {
        plan,
        request_executor,
        execution_factories: context.execution_factories_handle(),
        product_registry: context.product_registry_handle(),
        readiness,
        report_facts,
        run_metadata,
        cancellation: context.cancellation(),
        live_publisher: context.live_publisher(),
        results_root: context.results_root(),
    }))
}

fn workload_config<'a, T: 'static>(
    config: &'a dyn ValidatedWorkloadConfig,
    workload_id: &str,
) -> Result<&'a T> {
    crate::kernel::run_requirements::ValidatedWorkloadConfig::as_any(config)
        .downcast_ref::<T>()
        .ok_or_else(|| anyhow!("online {workload_id} workload received a different config type"))
}

fn prepare_online_readiness(
    run: &BenchmarkRun,
    context: &RunContext,
    endpoint_profiles: &[aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2],
) -> Result<Box<dyn PreparedOnlineReadiness>> {
    let profiles = endpoint_profiles
        .iter()
        .map(|profile| {
            ReadinessEndpointProfile::new(
                &profile.profile_id,
                profile.endpoint_id.clone(),
                profile.config.clone(),
                profile.connection_reuse,
                profile.client.clone(),
            )
        })
        .collect::<Vec<_>>();
    let models = run
        .cfg
        .models
        .as_ref()
        .ok_or_else(|| anyhow!("endpoint readiness requires run.cfg.models"))?
        .items
        .iter()
        .map(|model| model.name.clone())
        .collect::<Vec<_>>();
    context
        .execution_factories()
        .readiness_plans()
        .prepare(ReadinessPlanInput {
            endpoints: context.product_registry().endpoints(),
            profiles: &profiles,
            models: &models,
        })
        .context("preparing endpoint-owned readiness plan")
}

/// Endpoint readiness probe prepared to run on its own thread.
///
/// The readiness surface is reactor-bound: `PreparedOnlineReadiness` is
/// `?Send` and both `wait` and the transport factory take `Rc<dyn Clock>`, so
/// neither the plan nor the run clock can cross a thread boundary. This worker
/// therefore rebuilds the plan and its transport *on* the probe thread from
/// `Send` inputs only, using a private real clock anchored at the same instant.
/// The execution clock and its anchor are untouched: readiness deadlines are
/// relative to each target's own start, so the probe does not need the
/// execution epoch.
struct OverlappedReadinessProbe {
    factories: ExecutionFactories,
    endpoints: aiperf_core::endpoints::EndpointRegistry,
    profiles: Arc<Vec<aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2>>,
    models: Vec<String>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    anchor: aiperf_core::clock::RealClockAnchor,
}

impl OverlappedReadinessProbe {
    /// Run the probe to completion on the calling thread's runtime.
    ///
    /// Only called from inside the scoped worker, so every non-`Send` object it
    /// builds stays on the probe thread.
    fn run(self) -> Result<crate::readiness::ReadinessReport> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("creating the endpoint readiness probe runtime")?;
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async move {
            // Credentials resolve before the first probe attempt: the probe
            // signs its requests too, so a missing-credential run must surface
            // the startup diagnostic rather than a readiness timeout.
            crate::runtime::execute::entrypoints::preflight_sigv4_profiles(&self.profiles)
                .await
                .context("resolving AWS credentials for request signing")?;
            let readiness_profiles = self
                .profiles
                .iter()
                .map(|profile| {
                    ReadinessEndpointProfile::new(
                        &profile.profile_id,
                        profile.endpoint_id.clone(),
                        profile.config.clone(),
                        profile.connection_reuse,
                        profile.client.clone(),
                    )
                })
                .collect::<Vec<_>>();
            let plan = self
                .factories
                .readiness_plans()
                .prepare(ReadinessPlanInput {
                    endpoints: &self.endpoints,
                    profiles: &readiness_profiles,
                    models: &self.models,
                })
                .context("preparing endpoint-owned readiness plan")?;
            // An empty plan means no profile enabled readiness (for example the
            // default `wait_for_model_timeout: 0.0`). Wait nothing and emit
            // nothing, matching the pre-overlap path that skipped the wait.
            if plan.is_empty() {
                return Ok(crate::readiness::ReadinessReport::default());
            }
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
                aiperf_core::clock::RealClock::from_anchor(self.anchor);
            let transport = self.factories.readiness_transport().build(clock.clone());
            plan.wait(clock, transport, self.cancellation).await
        })
    }
}

/// Gather the `Send` inputs for one overlapped readiness probe.
///
/// Everything retained here is `Send`: the anchor is a monotonic instant, the
/// endpoint catalog is an immutable `Arc`, the profiles and model names are
/// owned configuration, the cancellation token is shared atomics, and both
/// factories are `Send + Sync` by contract.
fn overlapped_readiness_probe(
    run: &BenchmarkRun,
    context: &RunContext,
) -> Result<OverlappedReadinessProbe> {
    let models = run
        .cfg
        .models
        .as_ref()
        .ok_or_else(|| anyhow!("endpoint readiness requires run.cfg.models"))?
        .items
        .iter()
        .map(|model| model.name.clone())
        .collect::<Vec<_>>();
    Ok(OverlappedReadinessProbe {
        factories: context.execution_factories().clone(),
        endpoints: context.product_registry().endpoints().clone(),
        profiles: context.endpoint_profiles_handle(),
        models,
        cancellation: context.cancellation(),
        anchor: aiperf_core::clock::RealClockAnchor::now(),
    })
}

/// Whether the readiness probe may run on its own thread.
///
/// A virtual clock never overlaps. The probe builds a private real clock, so
/// overlapping a virtual-clock run would put wall-clock progress beside a
/// simulated timeline and make the run nondeterministic. Gating it off keeps
/// virtual-clock execution byte-identical to the non-overlapped path.
fn should_overlap_readiness(readiness_enabled: bool, uses_virtual_clock: bool) -> bool {
    readiness_enabled && !uses_virtual_clock
}

/// Resolve the overlapped outcome, giving the endpoint failure precedence.
///
/// The oracle never reaches dataset work with a dead endpoint, so a readiness
/// failure surfaces ahead of a simultaneous dataset failure. `None` means no
/// probe ran and the dataset result stands alone.
fn overlapped_outcome<T>(
    lowered: Result<T>,
    probe: Option<Result<crate::readiness::ReadinessReport>>,
) -> Result<T> {
    if let Some(Err(error)) = probe {
        return Err(error.context("waiting for endpoint readiness"));
    }
    lowered
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StaticAccuracyConfigV2 {
    benchmark: String,
    #[serde(default)]
    tasks: Option<Vec<String>>,
    #[serde(default)]
    n_shots: Option<usize>,
    #[serde(default)]
    enable_cot: Option<bool>,
    #[serde(default)]
    grader: Option<String>,
    /// The closed grading-engine selection; absent
    /// selects the per-grader default.
    #[serde(default)]
    grader_engine: Option<aiperf_core::model::metrics::GraderEngine>,
    #[serde(default)]
    system_prompt: Option<String>,
    python_executable: PathBuf,
    #[serde(default = "default_accuracy_worker_module")]
    worker_module: String,
    #[serde(default)]
    verbose: bool,
}

fn default_accuracy_worker_module() -> String {
    "aiperf.rust_shims.accuracy_worker".into()
}

impl StaticAccuracyConfigV2 {
    fn decode(raw: &RawValue) -> Result<Self> {
        let config: Self = serde_json::from_str(raw.get())
            .context("decoding protocol-v2 static accuracy policy")?;
        ensure!(
            !config.benchmark.trim().is_empty(),
            "accuracy.benchmark must not be empty"
        );
        ensure!(
            !config.python_executable.as_os_str().is_empty(),
            "accuracy.python_executable must not be empty"
        );
        ensure!(
            !config.worker_module.trim().is_empty(),
            "accuracy.worker_module must not be empty"
        );
        Ok(config)
    }

    fn lower(
        self,
        evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
    ) -> NativeStaticAccuracyPlan {
        NativeStaticAccuracyPlan {
            benchmark: self.benchmark,
            tasks: self.tasks,
            n_shots: self.n_shots,
            enable_cot: self.enable_cot,
            grader: self.grader,
            system_prompt: self.system_prompt,
            verbose: self.verbose,
            process: StaticAccuracyEvaluatorProcessSpec {
                python_executable: self.python_executable,
                worker_module: self.worker_module,
                grader_engine: self.grader_engine,
                grader_pool_start: crate::capture::accuracy::native::GraderPoolStart::AtLoad,
            },
            evaluator_factory,
            prepared: None,
        }
    }
}

/// The controller's corpus facts for a legacy WEKA `agentic_replay` run: the
/// full agentic lowering plus the driver inputs the controller keeps for the
/// run.
///
/// The controller runs the agentic driver itself, so it needs the same
/// tokenizer and the same compiled dataset a worker group builds. That is a
/// real sizing requirement: a distributed agentic controller holds the whole
/// compiled WEKA corpus for the life of the run, alongside capture and merge.
fn legacy_agentic_corpus_facts(
    run: &BenchmarkRun,
    context: &RunContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<crate::kernel::distributed_hooks::DistributedCorpusFacts> {
    let (plan, tokenizer) = if aiperf_core::env::read_raw_os(PREPARED_CORPUS_PATH_ENV).is_some() {
        let plan = lower_graph_with_published_corpus(
            run,
            context.lowering_context(),
            workload,
            tokenizers,
        )?;
        let spec = lower_workload_tokenizer(
            run,
            context.lowering_context().endpoints(),
            context.lowering_context().endpoint_profiles_slice(),
            &workload.tokenizer,
            tokenizers,
        )?;
        (plan, load_spec_tokenizer(&spec)?)
    } else {
        lower_legacy_agentic_with_tokenizer(run, context.lowering_context(), workload, tokenizers)?
    };
    legacy_agentic_facts_from_plan(run, context, plan, tokenizer)
}

fn legacy_agentic_facts_from_plan(
    run: &BenchmarkRun,
    context: &RunContext,
    plan: NativeWorkloadPlan,
    tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
) -> Result<crate::kernel::distributed_hooks::DistributedCorpusFacts> {
    let NativeDatasetPlan::PreparedLinear(prepared) = &plan.dataset else {
        return Err(anyhow!(
            "legacy agentic lowering produced an incompatible dataset plan"
        ));
    };
    ensure!(
        plan.phases.iter().all(|phase| !phase.common().seamless),
        "controller-owned agentic_replay runs its phases one at a time; a seamless phase \
         handoff cannot be attributed to one phase per node"
    );
    let root_conversations = prepared.agentic_trees.len();
    let dataset_provenance = prepared.remote_provenance.clone();
    let facts = crate::kernel::distributed_hooks::DistributedCorpusFacts {
        cache_bust: None,
        graph: None,
        agent_task_source: None,
        sampleable_capacity: root_conversations,
        sampling_strategy: "sequential".to_owned(),
        // The controller's driver owns turn sequencing; it names nodes, never
        // corpus draw positions, so no per-position turn vector is derived.
        turns_by_draw_position: None,
        sampler_root: aiperf_core::rng::RngRoot::new(run.random_seed),
        fixed_schedules: Vec::new(),
        phase_identities: crate::kernel::distributed_hooks::configured_phase_identities(
            &plan.phases,
        ),
        profile_metric_coverage:
            crate::kernel::profile_metric_coverage::ProfileMetricCoveragePlan::new(
                &plan.phases,
                &plan.authored_phase_indices,
            ),
        recorded_replay_provenance: None,
        authored_phase_indices: plan.authored_phase_indices.clone(),
        agentic: Some(
            crate::kernel::distributed_hooks::DistributedAgenticCorpusFacts {
                phase_count: plan.phases.len(),
                root_conversations,
                lowered_random_seed: run.random_seed,
                execution: crate::kernel::distributed_hooks::DistributedAgenticExecution::new(
                    crate::phase::agentic_replay::controller::ControllerAgenticInputs {
                        plan,
                        samplers: context.product_registry().samplers().clone(),
                        tokenizer,
                    },
                ),
            },
        ),
        dataset_provenance,
    };
    Ok(facts)
}

/// Lower a static-accuracy workload into a canonical plan.
fn lower_static_accuracy(
    run: &BenchmarkRun,
    context: &RunContext,
    workload: &StaticAccuracyWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
) -> Result<NativeWorkloadPlan> {
    validate_static_accuracy_endpoint(context)?;
    let accuracy = StaticAccuracyConfigV2::decode(&workload.accuracy)?.lower(evaluator_factory);
    let tokenizer = lower_workload_tokenizer(
        run,
        context.lowering_context().endpoints(),
        context.lowering_context().endpoint_profiles_slice(),
        &workload.tokenizer,
        tokenizers,
    )?;
    build_common_plan(
        run,
        workload.worker_count,
        NativeDatasetPlan::StaticAccuracy(accuracy),
        tokenizer,
        &workload.phases,
        aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            context.endpoint_profiles_handle(),
        ),
        CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
        // Static accuracy uses the resilient default failure policy.
        None,
        context.lowering_context(),
    )
}

fn validate_static_accuracy_endpoint(context: &RunContext) -> Result<()> {
    let profile = context.default_endpoint_profile()?;
    let descriptor = context
        .product_registry()
        .endpoints()
        .resolve_factory(&profile.endpoint_id)
        .context("resolving static-accuracy endpoint")?
        .descriptor();
    ensure!(
        !descriptor.requires_raw_token_ids,
        "static accuracy endpoint {:?} requires raw token IDs, but evaluator-authored problems provide semantic text",
        descriptor.id
    );
    Ok(())
}

fn media_generator_factory(
    context: &RunContext,
) -> Result<Arc<dyn SyntheticMediaGeneratorFactory>> {
    let Some(spec) = context
        .sidecar_inputs()
        .get::<ContentServerSpec>(CONTENT_SERVER_SIDECAR_ID)?
    else {
        return Ok(Arc::new(NativeSyntheticMediaGeneratorFactory::default()));
    };
    let Some(content_dir) = &spec.content_dir else {
        // Without a content directory, generated media cannot be published
        // through the content server.
        return Ok(Arc::new(NativeSyntheticMediaGeneratorFactory::default()));
    };
    // The publication mode derives from the run's trusted group identity, not
    // from authored content: the primary group persists and serves; every
    // nonprimary group mints the identical URLs (same corpus, same composition
    // order) without touching its filesystem.
    if crate::kernel::distributed_hooks::is_primary_worker_group() {
        let publisher = ContentServerMediaPublisher::new(content_dir, spec.base_url())
            .context("preparing synthetic media for the content server")?;
        Ok(Arc::new(NativeSyntheticMediaGeneratorFactory::new(
            Arc::new(publisher),
        )))
    } else {
        let publisher =
            crate::content_server::ReferenceOnlyMediaPublisher::reference_only(spec.base_url())
                .context("preparing reference-only synthetic media publication")?;
        Ok(Arc::new(NativeSyntheticMediaGeneratorFactory::new(
            Arc::new(publisher),
        )))
    }
}

fn native_plan_report_facts(plan: &NativeWorkloadPlan) -> Result<ReportPairRunFacts> {
    let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
        return Ok(ReportPairRunFacts::new());
    };
    // A plan-on-demand stream lowers nothing up front, so it retains no root
    // traces: its bundle reports zero roots and zero nodes, and those zeroes are
    // truthful rather than a missing measurement.
    let graph = if graph.lazy_recipe.is_some() {
        ReportGraphRunInfo::planned_on_demand(
            graph.input.metadata.format.clone(),
            plan.workers,
            plan.phases.len(),
        )?
    } else {
        ReportGraphRunInfo::new(
            graph.input.metadata.format.clone(),
            graph.input.metadata.root_count,
            graph.input.metadata.node_count,
            plan.workers,
            plan.phases.len(),
        )?
    };
    Ok(ReportPairRunFacts::new().with_graph(graph))
}

/// Prepared native operation with resolved execution and readiness policy.
struct PreparedNativeOperation {
    plan: NativeWorkloadPlan,
    request_executor: Arc<dyn RequestExecutorFactory>,
    execution_factories: ExecutionFactories,
    product_registry: Arc<crate::runtime::extensions::AIPerfRegistry>,
    readiness: Option<Box<dyn PreparedOnlineReadiness>>,
    report_facts: ReportPairRunFacts,
    run_metadata: BTreeMap<String, String>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
}

impl fmt::Debug for PreparedNativeOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedNativeOperation")
            .field("benchmark_id", &self.plan.benchmark_id)
            .finish_non_exhaustive()
    }
}

impl PreparedRunnerOperation for PreparedNativeOperation {
    fn dataset_metadata(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        match &self.plan.dataset {
            crate::phase::execute::plan::NativeDatasetPlan::PreparedLinear(input) => {
                input.remote_provenance.clone()
            }
            crate::phase::execute::plan::NativeDatasetPlan::Graph(input) => {
                input.remote_provenance.clone()
            }
            _ => None,
        }
    }

    fn recorded_replay_provenance(
        &self,
    ) -> Option<&aiperf_workloads::plan::RecordedReplayProvenanceFacts> {
        self.plan.recorded_replay_provenance.as_ref()
    }

    fn execute(
        self: Box<Self>,
        transaction: &mut dyn crate::runtime::registry::PreparedRunTransaction,
    ) -> Result<crate::runtime::registry::PreparedRunReceipt> {
        execute_prepared_native_plan_uncommitted_selected(
            self.plan,
            self.request_executor,
            &self.execution_factories,
            self.product_registry.as_ref(),
            self.readiness,
            transaction,
            self.report_facts,
            self.run_metadata,
            self.cancellation,
            self.live_publisher,
            self.results_root,
        )
    }
}

#[cfg(test)]
mod transport_binding_differential {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use anyhow::Result;
    use serde::Deserialize;
    use serde_json::{Value, value::RawValue};

    use crate::kernel::run_requirements::ValidatedTransportConfig;
    use crate::runtime::extensions::{
        AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory,
    };
    use crate::runtime::online_execution::resolve_native_execution;
    use aiperf_core::config::model::{BenchmarkRun, transport::Transport};
    use aiperf_workloads::input::execution_input::factory_transport_input;
    use {
        crate::request::native_transport::NativeTransportExecution,
        crate::runtime::registry::RunContext,
        crate::runtime::registry::inference_workload_requirements,
    };

    static PLUGIN_TRANSPORT_DESCRIPTOR: aiperf_core::model::exchange::catalog::TransportDescriptor =
        aiperf_core::model::exchange::catalog::TransportDescriptor {
            id: "fixture_native_plugin",
            description: "fixture plugin transport with alternate execution",
            clock: aiperf_core::model::exchange::catalog::ClockKind::Real,
            features: &[],
            url_schemes: &[],
        };

    #[derive(Debug)]
    struct FixturePluginTransportFactory {
        native_execution_called: Arc<AtomicBool>,
    }

    #[derive(Debug, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FixturePluginTransportConfig {
        parameters: Value,
    }

    impl crate::runtime::registry::TransportFactory for FixturePluginTransportFactory {
        fn descriptor(
            &self,
        ) -> &'static aiperf_core::model::exchange::catalog::TransportDescriptor {
            &PLUGIN_TRANSPORT_DESCRIPTOR
        }

        fn validate(
            &self,
            authored: &RawValue,
            _requirements: &crate::kernel::run_requirements::WorkloadRequirements,
        ) -> Result<Box<dyn ValidatedTransportConfig>> {
            Ok(Box::new(serde_json::from_str::<
                FixturePluginTransportConfig,
            >(authored.get())?))
        }

        fn native_execution(
            &self,
            config: &dyn ValidatedTransportConfig,
            _context: &RunContext,
        ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
            let config = config
                .as_any()
                .downcast_ref::<FixturePluginTransportConfig>()
                .expect("plugin factory receives its own validated config");
            assert_eq!(config.parameters, serde_json::json!({"key": "val"}));
            self.native_execution_called.store(true, Ordering::SeqCst);
            Ok(None)
        }
    }

    /// Every `Transport` variant reachable in this build.
    fn variants() -> Vec<Transport> {
        vec![
            Transport::Http,
            Transport::DryRun(Default::default()),
            #[cfg(feature = "grpc")]
            Transport::Grpc,
            #[cfg(feature = "websocket")]
            Transport::Websocket(Default::default()),
        ]
    }

    /// The projected `{id, config}` pair the registry lookup path consumes.
    fn projected(transport: &Transport) -> (String, Box<RawValue>) {
        let mut object = serde_json::to_value(transport)
            .expect("transport serializes")
            .as_object()
            .cloned()
            .expect("transport serializes to an object");
        let id = object
            .remove("type")
            .and_then(|value| value.as_str().map(str::to_owned))
            .expect("transport carries its type tag");
        let config = RawValue::from_string(
            serde_json::to_string(&Value::Object(object)).expect("config serializes"),
        )
        .expect("config is valid json");
        (id, config)
    }

    fn context_with_registry(registry: AIPerfRegistry) -> RunContext {
        RunContext::new(
            format!("blake3:{}", "a".repeat(64)),
            Arc::new(registry),
            crate::runtime::execution_factories::native_execution_factories(),
            Arc::new(
                aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
            ),
            Arc::new(
                aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
            ),
            Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
            Vec::new(),
        )
        .expect("run context")
    }

    fn context() -> RunContext {
        context_with_registry(
            BuiltinAIPerfRegistryFactory
                .build()
                .expect("stock registry"),
        )
    }

    /// The observable surface of a binding. `NativeTransportExecution` is not
    /// `Eq` and its members are trait objects, so equality is asserted over the
    /// facts the runtime actually reads off a binding.
    fn observed(binding: Option<&Arc<dyn NativeTransportExecution>>) -> Option<(bool, bool, &str)> {
        binding.map(|binding| {
            (
                binding.readiness_enabled(),
                binding.uses_virtual_clock(),
                binding.graph_transport_label(),
            )
        })
    }

    /// Step 2's own obligation: for every variant, the hand-written match arm
    /// must produce the same binding the registry lookup produced, asserted
    /// while both paths are still reachable. Step 1's component-equality
    /// differential says nothing about this, because the arms do not route
    /// through the shared terminal `factory.native_execution` call.
    #[test]
    fn match_arm_binding_matches_the_registry_lookup_for_every_variant() {
        let context = context();
        let requirements = inference_workload_requirements();
        for transport in variants() {
            let (id, config) = projected(&transport);
            let factory = context
                .product_registry()
                .transport_factory(&id)
                .unwrap_or_else(|| panic!("transport {id:?} is registered"));
            let validated: Box<dyn ValidatedTransportConfig> = factory
                .validate(&config, &requirements)
                .unwrap_or_else(|error| panic!("validate {id:?}: {error}"));

            let from_registry = factory
                .native_execution(validated.as_ref(), &context)
                .unwrap_or_else(|error| panic!("registry binding for {id:?}: {error}"));
            let from_match = resolve_native_execution(&context, validated.as_ref(), &transport)
                .unwrap_or_else(|error| panic!("match binding for {id:?}: {error}"));

            assert_eq!(
                observed(from_match.as_ref()),
                observed(from_registry.as_ref()),
                "binding diverged from the registry lookup for {id:?}"
            );
            assert_eq!(
                from_match.is_some(),
                from_registry.is_some(),
                "binding presence diverged for {id:?}"
            );
        }
    }

    #[test]
    fn plugin_transport_projects_and_delegates_to_its_registered_factory() {
        let native_execution_called = Arc::new(AtomicBool::new(false));
        let mut registry = AIPerfRegistry::builtin().expect("builtin registry");
        registry
            .register_transport(Arc::new(FixturePluginTransportFactory {
                native_execution_called: native_execution_called.clone(),
            }))
            .expect("fixture plugin transport registers");
        let context = context_with_registry(registry);
        let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "fixture-plugin-transport",
            "artifact_dir": "/tmp/fixture-plugin-transport",
            "cli_command": null,
            "label": "fixture-plugin-transport",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "fixture-model"}]},
                "transport": {
                    "type": "plugin",
                    "id": PLUGIN_TRANSPORT_DESCRIPTOR.id,
                    "parameters": {"key": "val"}
                }
            }
        }))
        .expect("plugin benchmark run decodes");
        let (transport_id, transport_input) =
            factory_transport_input(&run).expect("plugin transport projects to factory input");
        let factory = context
            .product_registry()
            .transport_factory(transport_id.as_str())
            .expect("configured plugin transport is registered");
        let validated = factory
            .validate(&transport_input, &inference_workload_requirements())
            .expect("plugin factory validates its opaque parameters");
        let typed_transport = run
            .cfg
            .transport
            .as_ref()
            .expect("plugin transport remains typed on the run");

        let execution = resolve_native_execution(&context, validated.as_ref(), typed_transport)
            .expect("a registered plugin transport resolves its factory binding");

        assert!(
            execution.is_none(),
            "the plugin factory's alternate-workload binding is preserved"
        );
        assert!(
            native_execution_called.load(Ordering::SeqCst),
            "the registered plugin factory supplies the native execution binding"
        );
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "online_execution/hosted_lowering_tests.rs"]
mod hosted_lowering_tests;

#[cfg(test)]
#[path = "online_execution/m10_native_tests.rs"]
mod m10_native_tests;

#[cfg(test)]
mod hosted_preparation_tests {
    use super::*;

    #[test]
    fn graph_lowerers_share_post_acquisition_assembly() {
        // Structural guard against restoring the inline copy; behavioral outcomes
        // are covered by hosted_graph_success_suppresses_ambient_timing_and_native_keeps_it.
        let native_source = include_str!("../../../workloads/src/lowering.rs");
        let native = native_source
            .split_once("\npub fn lower_graph<")
            .expect("native lower_graph must remain covered by the sharing guard")
            .1
            .split_once("\npub fn finish_graph_plan<")
            .expect("finish_graph_plan must follow native lower_graph; update the guard if moved")
            .0;
        let hosted = include_str!("../../../workloads/src/lowering/graph.rs");
        let shares_assembly = |native: &str, hosted: &str| {
            [native, hosted].iter().all(|source| {
                source.contains("finish_graph_plan(")
                    && !source.contains("GraphDatasetPlan {")
                    && !source.contains("collapse_graph_bundle_phase_start_offsets(")
                    && !source.contains("prepare_request_only_replay(")
            })
        };
        assert!(
            shares_assembly(native, hosted),
            "native and hosted acquisition must delegate post-load policy and assembly"
        );
        // Negative controls model restoring an inline copy or bypassing the helper.
        assert!(!shares_assembly(
            &native.replace("finish_graph_plan(", "inline_graph_plan("),
            hosted
        ));
        assert!(!shares_assembly(
            native,
            &hosted.replace("finish_graph_plan(", "inline_graph_plan(")
        ));
        assert!(!shares_assembly(
            &format!("{native}\nlet dataset = GraphDatasetPlan {{}};"),
            hosted
        ));
        assert!(!shares_assembly(
            native,
            &format!("{hosted}\nlet dataset = GraphDatasetPlan {{}};")
        ));
    }

    #[test]
    fn time_free_diagnostics_never_invoke_the_clock_factory() {
        let calls = std::cell::Cell::new(0);
        let capture = || {
            calls.set(calls.get() + 1);
            7
        };
        assert_eq!(PreparationDiagnostics::TimeFree.capture(capture), None);
        assert_eq!(calls.get(), 0);
        assert_eq!(PreparationDiagnostics::Native.capture(capture), Some(7));
        assert_eq!(calls.get(), 1);
    }

    fn debug_capture<T>(f: impl FnOnce() -> T) -> (T, String) {
        let writer = aiperf_test_support::tracing_capture::CaptureWriter::default();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .without_time()
            .with_ansi(false)
            .with_writer(writer.clone())
            .finish();
        let value = tracing::subscriber::with_default(subscriber, || {
            assert!(tracing::enabled!(tracing::Level::DEBUG));
            f()
        });
        (value, writer.contents())
    }

    // Only isolated children call this: worker-thread diagnostics must be
    // observed too, rather than silently escaping a thread-local subscriber.
    fn capture_debug_on_all_child_threads() -> aiperf_test_support::tracing_capture::CaptureWriter {
        let writer = aiperf_test_support::tracing_capture::CaptureWriter::default();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .without_time()
            .with_ansi(false)
            .with_writer(writer.clone())
            .finish();
        tracing::subscriber::set_global_default(subscriber).expect("isolated child subscriber");
        assert!(tracing::enabled!(tracing::Level::DEBUG));
        writer
    }

    #[test]
    fn hosted_synthetic_image_is_refused_while_native_preparation_is_unchanged() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hosted_synthetic_image_is_refused_while_native_preparation_is_unchanged"
            ),
            &[
                ("AIPERF_DATASET_TIMING", None),
                ("AIPERF_DATASET_ALLOCATIONS", None),
            ],
        ) {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.random_seed = Some(42);
        run.artifact_dir = directory.path().to_path_buf();
        let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
            "worker_count":1, "tokenizer":{"name":"cl100k_base"}, "phases":[],
            "dataset":{"type":"synthetic", "entries":1,
                "prompts":{"isl":{"value":8.0}, "osl":{"value":1.0}},
                "images":{"batch_size":1, "width":{"value":8.0}, "height":{"value":8.0}, "format":"png", "source":"noise", "source_sampling":"random-with-replacement"}}
        })).unwrap();
        let context = crate::runtime::graph_cycle_fixtures::context();
        let error = lower_hosted_scheduled(
            &run,
            context.lowering_context(),
            &workload,
            &CachedOnlineTokenizerSourceResolver::default(),
        )
        .err()
        .expect("hosted synthetic images must fail before generation");
        assert!(
            format!("{error:#}").contains("does not support synthetic images"),
            "{error:#}"
        );
        let native: NativeWorkloadPlan = lower_scheduled(
            &run,
            context.lowering_context(),
            &workload,
            &NativeOnlineTokenizerSourceResolver::default(),
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        )
        .unwrap();
        let NativeDatasetPlan::PreparedLinear(input) = native.dataset else {
            panic!("native linear dataset")
        };
        assert_eq!(input.dataset.conversations().len(), 1);
    }

    #[test]
    fn hosted_media_refusal_precedes_native_generator_construction() {
        let root = RngRoot::new(Some(42));
        let image = SyntheticImageConfig {
            batch_size: 1,
            ..Default::default()
        };
        let audio = SyntheticAudioConfig {
            batch_size: 1,
            ..Default::default()
        };
        let video = SyntheticVideoConfig {
            batch_size: 1,
            ..Default::default()
        };
        assert!(
            HostedMediaRefusal
                .image(&image, root)
                .err()
                .unwrap()
                .to_string()
                .contains("does not support synthetic images")
        );
        assert!(
            HostedMediaRefusal
                .audio(&audio, root)
                .err()
                .unwrap()
                .to_string()
                .contains("synthetic audio")
        );
        assert!(
            HostedMediaRefusal
                .video(&video, root)
                .err()
                .unwrap()
                .to_string()
                .contains("synthetic video")
        );
        println!(
            "hosted synthetic media: refused before image/audio/video generator construction; native watchdog unchanged"
        );
    }

    #[test]
    fn hosted_prompt_budget_uses_strict_static_templates_and_refuses_dynamic_ones() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("tokenizer.json"), serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
            "normalizer":null, "pre_tokenizer":{"type":"WhitespaceSplit"}, "post_processor":null,
            "decoder":null, "model":{"type":"WordLevel", "vocab":{"[UNK]":0,"BOS":1,"user":2,"assistant":3}, "unk_token":"[UNK]"}
        })).unwrap()).unwrap();
        let spec: TokenizerSpec = serde_json::from_value(
            serde_json::json!({"name":"builtin", "apply_chat_template":true}),
        )
        .unwrap();
        let template = "BOS {% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}";
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::to_vec(&serde_json::json!({"chat_template":template})).unwrap(),
        )
        .unwrap();
        let tokenizer =
            aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(directory.path())
                .unwrap();
        let hosted =
            synthetic_prompt_budget(&spec, &tokenizer, PreparationDiagnostics::TimeFree).unwrap();
        let native =
            synthetic_prompt_budget(&spec, &tokenizer, PreparationDiagnostics::Native).unwrap();
        assert_eq!(hosted.overhead_tokens(0), 3);
        assert_eq!(hosted.overhead_tokens(1), 1);
        assert_eq!(hosted.overhead_tokens(0), native.overhead_tokens(0));
        assert_eq!(hosted.overhead_tokens(1), native.overhead_tokens(1));
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            serde_json::to_vec(&serde_json::json!({"chat_template":"{{ strftime_now('%Y') }}"}))
                .unwrap(),
        )
        .unwrap();
        let dynamic =
            aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(directory.path())
                .unwrap();
        assert!(
            synthetic_prompt_budget(&spec, &dynamic, PreparationDiagnostics::TimeFree).is_err()
        );
        println!(
            "HF hosted prompt budget: static template agrees with native (first=3 next=1); dynamic template refused before rendering"
        );
    }

    #[test]
    fn cached_hosted_tokenizer_resolution_never_falls_back_to_network() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::cached_hosted_tokenizer_resolution_never_falls_back_to_network"
            ),
            &[],
        ) {
            return;
        }
        let cache = tempfile::tempdir().unwrap();
        let resolver = CachedOnlineTokenizerSourceResolver {
            cache_dir: Some(cache.path().to_path_buf()),
        };
        assert_eq!(
            resolver.resolve("cl100k_base", "main", false).unwrap(),
            "cl100k_base"
        );
        let miss = resolver
            .resolve("org/model", "main", false)
            .unwrap_err()
            .to_string();
        assert!(miss.contains("tokenizer.name/tokenizer.revision"));
        assert!(miss.contains("repository \"org/model\""), "{miss}");
        assert!(miss.contains("revision \"main\""), "{miss}");
        assert!(
            miss.contains(&format!("cache {:?}", cache.path())),
            "{miss}"
        );
        assert!(miss.contains("not time-free"));
        assert!(!miss.contains("unset"));
        let invalid = resolver
            .resolve("https://secret@example.invalid/model", "main", false)
            .unwrap_err()
            .to_string();
        assert!(
            invalid.contains("tokenizer.name is not a valid"),
            "{invalid}"
        );
        assert!(!invalid.contains("secret"), "{invalid}");
        assert!(!invalid.contains("unset"), "{invalid}");
        let invalid_revision = resolver
            .resolve("org/model", "refs/secret", false)
            .unwrap_err()
            .to_string();
        assert!(invalid_revision.contains("tokenizer.revision is not a valid"));
        assert!(!invalid_revision.contains("secret"));
        let local = cache.path().to_str().unwrap();
        assert_eq!(resolver.resolve(local, "main", false).unwrap(), local);
        let model = cache.path().join("models--org--model");
        std::fs::create_dir_all(model.join("refs")).unwrap();
        std::fs::create_dir_all(model.join("snapshots/abc123")).unwrap();
        std::fs::write(model.join("refs/main"), "abc123").unwrap();
        assert_eq!(
            resolver.resolve("org/model", "main", false).unwrap(),
            model.join("snapshots/abc123").to_str().unwrap()
        );
        let missing_snapshot = resolver
            .resolve("org/model", "def456", false)
            .unwrap_err()
            .to_string();
        assert!(missing_snapshot.contains("revision \"def456\""));
        std::fs::write(model.join("refs/broken"), "def456").unwrap();
        let dangling_ref = resolver
            .resolve("org/model", "broken", false)
            .unwrap_err()
            .to_string();
        assert!(dangling_ref.contains("revision \"broken\""));
        assert!(dangling_ref.contains("populate this cache"));
        assert!(!dangling_ref.contains("unset"));
        let commit = "a".repeat(40);
        let other_commit = "b".repeat(40);
        std::fs::create_dir_all(model.join("snapshots").join(&commit)).unwrap();
        std::fs::create_dir_all(model.join("snapshots").join(&other_commit)).unwrap();
        std::fs::write(model.join("refs").join(&commit), &other_commit).unwrap();
        std::fs::write(model.join("refs/main"), &other_commit).unwrap();
        assert_eq!(
            resolver.resolve("org/model", &commit, false).unwrap(),
            model.join("snapshots").join(&commit).to_str().unwrap()
        );
        assert_eq!(
            resolver.resolve("org/model", "main", false).unwrap(),
            model
                .join("snapshots")
                .join(&other_commit)
                .to_str()
                .unwrap()
        );
        // This child owns its environment; no parallel test observes these removals.
        for variable in [
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "HF_HOME",
            "XDG_CACHE_HOME",
            "HOME",
        ] {
            unsafe { std::env::remove_var(variable) };
        }
        let unconfigured = CachedOnlineTokenizerSourceResolver::default()
            .resolve("org/model", "main", false)
            .unwrap_err()
            .to_string();
        assert!(unconfigured.contains("no Hugging Face cache directory is configured"));
        assert!(unconfigured.contains("tokenizer.name=\"org/model\""));
        assert!(unconfigured.contains("tokenizer.revision=\"main\""));
        assert!(unconfigured.contains("HF_HUB_CACHE"));
        assert!(!unconfigured.contains("populate"));
        assert!(!unconfigured.contains("unset"));
        println!(
            "Cache-only tokenizer diagnostics distinguish invalid IDs, invalid revisions, missing cache configuration and missing snapshots; no network fallback or online-mode advice"
        );
    }

    #[test]
    fn hosted_scheduled_ignores_timing_diagnostics_and_binds_hints_to_its_snapshot() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hosted_scheduled_ignores_timing_diagnostics_and_binds_hints_to_its_snapshot"
            ),
            &[],
        ) {
            return;
        }
        // This process is isolated; enabling native diagnostic output must not
        // grant that output a clock or artifact on the hosted path.
        unsafe { std::env::set_var("AIPERF_DATASET_TIMING", "1") };
        let directory = tempfile::tempdir().unwrap();
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.random_seed = Some(42);
        run.artifact_dir = directory.path().to_path_buf();
        let workload: ScheduledWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
            "worker_count": 1,
            "dataset": {"type":"file", "format":"mooncake_trace", "sampling":"sequential",
                "records":[{"timestamp":0,"input_length":6,"output_length":1,"priority":7}]},
            "tokenizer":{"name":"cl100k_base"}, "phases":[]
        }))
        .unwrap();
        let context =
            crate::runtime::graph_cycle_fixtures::context().with_configuration_narrative();
        let tokenizers = NativeOnlineTokenizerSourceResolver::default();
        let writer = capture_debug_on_all_child_threads();
        let hosted = lower_hosted_scheduled(
            &run,
            context.lowering_context(),
            &workload,
            &CachedOnlineTokenizerSourceResolver::default(),
        )
        .unwrap();
        let hosted_logs = writer.contents();
        assert!(!directory.path().join(DATASET_LOAD_TIMINGS_FILE).exists());
        assert!(
            !hosted_logs.contains("Tokenizer(s) configured in"),
            "{hosted_logs}"
        );
        let aiperf_workloads::plan::CanonicalDatasetPlan::PreparedLinear(input) =
            &hosted.plan.dataset
        else {
            panic!("hosted linear dataset")
        };
        let session = &input.dataset.conversations()[0].session_id;
        let hints = hosted
            .scheduling_hints
            .get(&input.dataset, session.as_str(), 0)
            .unwrap()
            .unwrap();
        assert_eq!(hints.0.priority, Some(7));
        let native: NativeWorkloadPlan = lower_scheduled(
            &run,
            context.lowering_context(),
            &workload,
            &tokenizers,
            Arc::new(NativeSyntheticMediaGeneratorFactory::default()),
        )
        .unwrap();
        // Hosted preparation must not consume this shared once-only latch; the
        // native load announces exactly once, even if asked to announce again.
        context.announce_configuration();
        let native_logs = writer.contents();
        for marker in [
            "System state: initializing -> configuring",
            "AIPerf System is CONFIGURING",
            "Configuring native execution resources to start profiling",
        ] {
            assert!(!hosted_logs.contains(marker), "{marker}: {hosted_logs}");
            assert_eq!(
                native_logs.matches(marker).count(),
                1,
                "{marker}: {native_logs}"
            );
        }
        // Native preparation also emits a DEBUG tokenizer diagnostic with the
        // same text as its INFO narrative; neither is the once-only latch.
        for marker in [
            "Configuring tokenizer(s) for native dataset preparation",
            "Configuring native dataset",
            "Preparing native resident dataset backing store",
            "Native resident dataset backing store ready",
        ] {
            assert!(!hosted_logs.contains(marker), "{marker}: {hosted_logs}");
            assert!(native_logs.contains(marker), "{marker}: {native_logs}");
        }
        assert!(directory.path().join(DATASET_LOAD_TIMINGS_FILE).exists());
        assert!(
            native_logs.contains("Tokenizer(s) configured in"),
            "{native_logs}"
        );
        for duration_event in [
            "mooncake batch hash offsets prepared",
            "Native dataset loaded in",
            "Native dataset load duration dataset_load_ns=",
        ] {
            assert!(!hosted_logs.contains(duration_event), "{hosted_logs}");
            assert!(native_logs.contains(duration_event), "{native_logs}");
        }
        let NativeDatasetPlan::PreparedLinear(native_input) = native.dataset else {
            panic!("native linear dataset")
        };
        assert_eq!(
            input.dataset.conversations().len(),
            native_input.dataset.conversations().len()
        );
        assert!(
            hosted
                .scheduling_hints
                .get(&native_input.dataset, session.as_str(), 0)
                .is_err()
        );
        println!(
            "DEBUG + AIPERF_DATASET_TIMING: hosted timing artifact=false; native timing artifact=true; priority=7; foreign snapshot refused"
        );
    }

    #[test]
    fn hosted_graph_success_suppresses_ambient_timing_and_native_keeps_it() {
        let test = concat!(
            module_path!(),
            "::hosted_graph_success_suppresses_ambient_timing_and_native_keeps_it"
        );
        let mut environment = vec![
            ("AIPERF_WEKA_TIMING", Some("1")),
            ("AIPERF_WEKA_LOWER_STATS", Some("1")),
            ("AIPERF_AIPERF_TRACE_TIMING", Some("1")),
            ("AIPERF_DATASET_TIMING", Some("1")),
            ("AIPERF_TEST_NATIVE_GRAPH_TIMING", None),
        ];
        if let Some(hosted) =
            aiperf_test_support::isolation::captured_child_output(test, &environment)
        {
            assert!(
                hosted.stderr.is_empty(),
                "{}",
                String::from_utf8_lossy(&hosted.stderr)
            );
            print!("{}", String::from_utf8_lossy(&hosted.stdout));
            environment.last_mut().unwrap().1 = Some("1");
            let native =
                aiperf_test_support::isolation::captured_child_output(test, &environment).unwrap();
            let native_stderr = String::from_utf8_lossy(&native.stderr);
            assert!(
                native_stderr.contains("[lower-stats] nodes=1 "),
                "native lowering diagnostics must remain enabled: {native_stderr}"
            );
            print!("{}", String::from_utf8_lossy(&native.stdout));
            return;
        }
        let native = std::env::var_os("AIPERF_TEST_NATIVE_GRAPH_TIMING").is_some();
        let directory = tempfile::tempdir().unwrap();
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.random_seed = Some(42);
        run.artifact_dir = directory.path().to_path_buf();
        let profiles = crate::runtime::graph_cycle_fixtures::context().endpoint_profiles_handle();
        let context = RunContext::new(
            format!("blake3:{}", "a".repeat(64)),
            Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().unwrap()),
            crate::runtime::execution_factories::native_execution_factories(),
            Arc::new(
                aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
            ),
            Arc::new(
                aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
            ),
            Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
            profiles.as_ref().clone(),
        )
        .unwrap()
        .with_configuration_narrative();
        let workload: GraphWorkloadConfigV2 = serde_json::from_value(serde_json::json!({
            "worker_count":1, "tokenizer":{"name":"cl100k_base"}, "phases":[],
            "dataset":{"type":"file","format":"weka_trace","sampling":"sequential","records":[{
                "id":"one","models":["model"],"block_size":16,"hash_id_scope":"global",
                "requests":[{"type":"n","t":0,"model":"model","in":16,"out":1,"hash_ids":[1]}]
            }]}
        }))
        .unwrap();
        let writer = capture_debug_on_all_child_threads();
        fn graph_input<A, N>(
            plan: &aiperf_workloads::plan::CanonicalWorkloadPlan<A, N>,
        ) -> Arc<aiperf_core::model::graph::input::GraphInputBundle> {
            let aiperf_workloads::plan::CanonicalDatasetPlan::Graph(graph) = &plan.dataset else {
                panic!("graph plan")
            };
            graph.input.clone()
        }
        let graph_input = if native {
            let plan = lower_graph(
                &run,
                context.lowering_context(),
                &workload,
                &CachedOnlineTokenizerSourceResolver::default(),
            )
            .unwrap();
            graph_input(&plan)
        } else {
            let plan = aiperf_workloads::lowering::graph::lower_hosted_graph(
                &run,
                context.lowering_context(),
                &workload,
                &CachedOnlineTokenizerSourceResolver::default(),
            )
            .unwrap();
            graph_input(&plan)
        };
        let logs = writer.contents();
        assert_eq!(graph_input.programs.len(), 1);
        assert!(!graph_input.programs[0].profiling.graph.nodes.is_empty());
        assert_eq!(
            directory.path().join(DATASET_LOAD_TIMINGS_FILE).exists(),
            native
        );
        assert_eq!(logs.contains("Tokenizer(s) configured in"), native);
        for marker in [
            "System state: initializing -> configuring",
            "AIPerf System is CONFIGURING",
            "Configuring native execution resources to start profiling",
            "Configuring tokenizer(s) for native dataset preparation",
        ] {
            assert_eq!(logs.contains(marker), native, "{marker}: {logs}");
        }
        // Hosted graph preparation also leaves a later native announcement live.
        context.announce_configuration();
        assert_eq!(
            writer
                .contents()
                .matches("AIPerf System is CONFIGURING")
                .count(),
            1
        );
        assert_eq!(
            logs.contains("weka trace-lowering phase timing"),
            native,
            "{logs}"
        );
        println!(
            "graph success: native={native} programs=1 ambient timing switches=on timing artifact={native}"
        );
    }

    #[test]
    fn hosted_graph_cycle_refusal_uses_unmeasured_tokenizer_with_debug_enabled() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::hosted_graph_cycle_refusal_uses_unmeasured_tokenizer_with_debug_enabled"
            ),
            &[],
        ) {
            return;
        }
        let run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        let context = crate::runtime::graph_cycle_fixtures::context();
        let workload = crate::runtime::graph_cycle_fixtures::workload();
        let (error, logs) = debug_capture(|| {
            aiperf_workloads::lowering::graph::lower_hosted_graph(
                &run,
                context.lowering_context(),
                &workload,
                &CachedOnlineTokenizerSourceResolver::default(),
            )
            .err()
            .expect("cycle must fail during preparation")
        });
        assert!(format!("{error:#}").contains("graph-cycle"), "{error:#}");
        assert!(!logs.contains("Tokenizer(s) configured in"), "{logs}");
        println!(
            "DEBUG enabled: hosted graph rejects a cycle before execution and emits no tokenizer duration"
        );
    }
}

#[cfg(test)]
mod overlapped_readiness_tests {
    use std::rc::Rc;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use crate::readiness::{
        OnlineReadinessPlanFactory, PreparedOnlineReadiness, ReadinessAttemptRequest,
        ReadinessAttemptResponse, ReadinessPlanInput, ReadinessReport, ReadinessTransport,
        ReadinessTransportFactory,
    };
    use aiperf_core::clock::Clock;

    use super::{
        ExecutionFactories, OverlappedReadinessProbe, overlapped_outcome, should_overlap_readiness,
    };

    /// A plan whose `wait` reports entry and then blocks until the test releases
    /// it, so the test can prove the probe ran while the caller was still going.
    #[derive(Debug)]
    struct BlockingPlan {
        started: Arc<Mutex<mpsc::Sender<()>>>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
    }

    #[async_trait::async_trait(?Send)]
    impl PreparedOnlineReadiness for BlockingPlan {
        fn is_empty(&self) -> bool {
            false
        }

        fn target_count(&self) -> usize {
            1
        }

        async fn wait(
            &self,
            _clock: Rc<dyn Clock>,
            _transport: Rc<dyn ReadinessTransport>,
            _cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
        ) -> anyhow::Result<ReadinessReport> {
            let _ = self.started.lock().expect("started lock").send(());
            // Bounded: if the caller panics before releasing, the scoped join
            // must still complete instead of blocking this worker forever.
            let _ = self
                .release
                .lock()
                .expect("release lock")
                .recv_timeout(Duration::from_secs(30));
            Ok(ReadinessReport::default())
        }
    }

    #[derive(Debug)]
    struct BlockingPlanFactory {
        started: Arc<Mutex<mpsc::Sender<()>>>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
    }

    impl OnlineReadinessPlanFactory for BlockingPlanFactory {
        fn prepare(
            &self,
            _input: ReadinessPlanInput<'_>,
        ) -> anyhow::Result<Box<dyn PreparedOnlineReadiness>> {
            Ok(Box::new(BlockingPlan {
                started: self.started.clone(),
                release: self.release.clone(),
            }))
        }
    }

    /// The blocking plan never issues a request, so the transport is inert.
    #[derive(Debug)]
    struct InertTransport;

    #[async_trait::async_trait(?Send)]
    impl ReadinessTransport for InertTransport {
        async fn execute(&self, _request: ReadinessAttemptRequest) -> ReadinessAttemptResponse {
            panic!("the blocking plan never executes a readiness request")
        }
    }

    #[derive(Debug)]
    struct InertTransportFactory;

    impl ReadinessTransportFactory for InertTransportFactory {
        fn build(&self, _clock: Rc<dyn Clock>) -> Rc<dyn ReadinessTransport> {
            Rc::new(InertTransport)
        }
    }

    /// The probe must actually run on its own thread: the caller reaches
    /// `recv_timeout` while the probe is already inside `wait`, which a
    /// sequential implementation could not do without blocking to the timeout.
    /// The scoped join at the end also proves the worker is cleaned up.
    #[test]
    fn probe_runs_concurrently_with_the_caller_and_joins() {
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let started = Arc::new(Mutex::new(started_tx));
        let release = Arc::new(Mutex::new(release_rx));
        let native = crate::runtime::execution_factories::native_execution_factories();
        let factories = ExecutionFactories::new(
            native.http_handle(),
            native.graph_handle(),
            Arc::new(BlockingPlanFactory {
                started: started.clone(),
                release: release.clone(),
            }),
            Arc::new(InertTransportFactory),
            native.endpoint_control_http_handle(),
        );
        let probe = OverlappedReadinessProbe {
            factories,
            endpoints: aiperf_core::endpoints::EndpointRegistry::builtin()
                .expect("builtin endpoints"),
            profiles: Arc::new(Vec::new()),
            models: Vec::new(),
            cancellation: None,
            anchor: aiperf_core::clock::RealClockAnchor::now(),
        };
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || probe.run());
            started_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("the probe must reach readiness wait while the caller is still running");
            release_tx.send(()).expect("release the probe");
            let report = worker
                .join()
                .expect("the probe worker must not panic")
                .expect("the probe must succeed");
            assert_eq!(report, ReadinessReport::default());
        });
    }

    /// A dead endpoint outranks a simultaneous dataset failure, matching the
    /// oracle, which never reaches dataset work with an unreachable endpoint.
    #[test]
    fn endpoint_failure_wins_over_dataset_failure() {
        let probe = Some(Err(anyhow::anyhow!("endpoint unreachable")));
        let lowered: anyhow::Result<()> = Err(anyhow::anyhow!("dataset malformed"));
        let error = overlapped_outcome(lowered, probe).expect_err("both failed");
        let rendered = format!("{error:#}");
        assert!(rendered.contains("endpoint unreachable"), "{rendered}");
        assert!(!rendered.contains("dataset malformed"), "{rendered}");
    }

    /// When the probe succeeds the dataset failure is the one that surfaces.
    #[test]
    fn dataset_failure_surfaces_when_the_probe_succeeds() {
        let probe = Some(Ok(ReadinessReport::default()));
        let lowered: anyhow::Result<()> = Err(anyhow::anyhow!("dataset malformed"));
        let error = overlapped_outcome(lowered, probe).expect_err("dataset failed");
        assert!(
            format!("{error:#}").contains("dataset malformed"),
            "{error:#}"
        );
    }

    /// With no probe the dataset result passes through untouched.
    #[test]
    fn no_probe_passes_the_dataset_result_through() {
        let lowered: anyhow::Result<u8> = Ok(7);
        assert_eq!(overlapped_outcome(lowered, None).expect("ok"), 7);
    }

    /// Seam property only: the probe result never rewrites the lowered plan.
    /// A successful probe passes the exact value through, so the plan this
    /// function returns is unchanged. This does NOT establish artifact parity
    /// for a real run; that is covered separately by the e2e selected-facts
    /// comparison.
    #[test]
    fn probe_success_passes_the_lowered_plan_through_unchanged() {
        let plan = vec!["turn-0", "turn-1", "turn-2"];
        let got = overlapped_outcome(Ok(plan.clone()), Some(Ok(ReadinessReport::default())))
            .expect("a successful probe must not disturb the plan");
        assert_eq!(got, plan);
    }

    /// Execution-origin proof, controlled clock: a virtual-clock run never
    /// overlaps. The probe builds a private real clock, so letting it run
    /// beside a simulated timeline would mix wall-clock progress into a
    /// deterministic run. Gating it off keeps the virtual-clock execution
    /// timeline byte-identical to the non-overlapped path — the execution
    /// anchor and `NativeResourcesConfigured.seconds` cannot move because the
    /// probe never starts.
    #[test]
    fn virtual_clock_never_overlaps_readiness() {
        assert!(!should_overlap_readiness(true, true));
        assert!(!should_overlap_readiness(false, true));
    }

    /// Overlap requires readiness to be enabled at all.
    #[test]
    fn overlap_requires_enabled_readiness() {
        assert!(!should_overlap_readiness(false, false));
        assert!(should_overlap_readiness(true, false));
    }
}
