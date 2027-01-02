// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full explicit input transfers to the actual canonical plan owners.

use aiperf_core::config::{failure::OnFailure, model::DispatchMode};
use aiperf_core::protocol::protocol_dto::{MetricsSpec, ModelsSpec, PhaseSpec};
use aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan;
use std::{path::PathBuf, sync::Arc};
use {
    crate::phase::execute::plan, crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
    aiperf_workloads::plan::CanonicalSidecarPlan,
};

/// Complete explicit inputs transferred unchanged to the actual NativeWorkloadPlan owner.
pub struct NativeWorkloadPlanParts {
    pub benchmark_id: String,
    pub random_seed: Option<u64>,
    /// Controller-authored recorded-replay identities expected from this worker group.
    pub planned_replay_traces:
        std::collections::BTreeSet<aiperf_workloads::graph::supplement::PlannedReplayTraceInstance>,
    pub workers: usize,
    pub artifact_dir: PathBuf,
    pub models: ModelsSpec,
    pub endpoint: CanonicalEndpointPlan,
    pub dataset: NativeDatasetPlan,
    pub tokenizer: aiperf_core::protocol::protocol_dto::TokenizerSpec,
    pub phases: Vec<PhaseSpec>,
    /// Original authored phase position for each composed execution phase,
    /// parallel to [`Self::phases`]. `Some(i)` is the phase's zero-based index
    /// in the authored `phases` sequence (dropped authored phases still
    /// consume their index); `None` marks a lowering-synthesized phase with no
    /// authored source, such as the legacy agentic warmup barrier. Export
    /// identity reads this mapping; execution indexing, RNG derivation, and
    /// distributed issuance never do.
    pub authored_phase_indices: Vec<Option<usize>>,
    pub metrics: MetricsSpec,
    /// Parent-resolved live statistics cadence, shared by single-thread and
    /// sharded publishers; never read from process environment in execution.
    pub live_stats_interval: std::time::Duration,
    pub artifacts: aiperf_core::protocol::protocol_dto::ArtifactSpec,
    pub export: aiperf_core::model::report::export_config::ExportConfig,
    pub sidecars: CanonicalSidecarPlan,
    pub user_files: Vec<aiperf_core::model::report::run_export::UserFileSpecV2>,
    /// Optional configured run-failure behavior. `None` lets each execution
    /// path select its default at the point of use
    /// ([`OnFailure::scheduled_or_default`] / [`OnFailure::graph_or_default`]).
    pub failure_policy: Option<OnFailure>,
    /// Scheduled run-owned relative-delay suppression; graph timing has its own policy.
    pub ignore_trace_delays: bool,
    /// Selected transport binding (`cfg.transport.type`), resolved at prepare
    /// time (`prepare_native_operation`) for every native `RequestExecutor`
    /// run. The graph execution path additionally builds its worker-local
    /// dispatchers over it (`build_graph_dispatcher`); the scheduled path
    /// drives turn placement through the injected `RequestExecutorFactory`
    /// derived from this same binding.
    pub transport: Option<Arc<dyn crate::request::native_transport::NativeTransportExecution>>,
    /// Admission strategy for `workers>1` scheduled execution (`runtime.dispatch`).
    /// Consumed only by the sharded thread-per-core path
    /// (`ShardedShared::dispatch_mode`); the single-thread coordinator path
    /// has no cross-thread admission concern regardless of this value.
    pub dispatch_mode: DispatchMode,
    /// Logical placement width captured before physical worker adjustments.
    pub virtual_worker_width: Option<usize>,
    /// Named submission scenario (`--scenario`), if the run is scenario-locked.
    ///
    /// Threaded through for the post-run `minimum_profile_metric_coverage_ratio`
    /// fail-closed check.
    pub scenario: Option<String>,
    /// `runtime.workers` as authored, before any runtime reduction of `workers`.
    pub requested_workers: usize,
    /// Reasons `workers` fell below `requested_workers`, in the order each
    /// reduction applied. Empty when `workers == requested_workers`.
    pub worker_reduction_reasons: Vec<&'static str>,
    /// Recorded-replay source and scenario facts established during canonical
    /// corpus admission. Kept with the lowered plan so final provenance does
    /// not infer comparability after worker normalization.
    pub recorded_replay_provenance: Option<aiperf_workloads::plan::RecordedReplayProvenanceFacts>,
    /// Whether live metric snapshots compute sweep-line curves (see
    /// [`plan::NativeWorkloadPlan::live_sweeps`]).
    pub live_sweeps: bool,
}

impl NativeWorkloadPlanParts {
    /// Transfer every supplied field without selecting fixture policy or defaults.
    pub fn into_plan(self) -> plan::NativeWorkloadPlan {
        plan::NativeWorkloadPlan {
            benchmark_id: self.benchmark_id,
            random_seed: self.random_seed,
            planned_replay_traces: self.planned_replay_traces,
            workers: self.workers,
            artifact_dir: self.artifact_dir,
            models: self.models,
            endpoint: self.endpoint,
            dataset: self.dataset,
            tokenizer: self.tokenizer,
            prepared_tokenizer: None,
            phases: self.phases,
            authored_phase_indices: self.authored_phase_indices,
            metrics: self.metrics,
            live_stats_interval: self.live_stats_interval,
            artifacts: self.artifacts,
            export: self.export,
            sidecars: self.sidecars,
            user_files: self.user_files,
            failure_policy: self.failure_policy,
            ignore_trace_delays: self.ignore_trace_delays,
            native: plan::NativeWorkloadPlanExtension {
                transport: self.transport,
            },
            dispatch_mode: self.dispatch_mode,
            virtual_worker_width: self.virtual_worker_width,
            scenario: self.scenario,
            requested_workers: self.requested_workers,
            worker_reduction_reasons: self.worker_reduction_reasons,
            recorded_replay_provenance: self.recorded_replay_provenance,
            live_sweeps: self.live_sweeps,
        }
    }
}

/// Complete explicit inputs transferred unchanged to the actual NativeStaticAccuracyPlan owner.
pub struct NativeStaticAccuracyPlanParts {
    pub benchmark: String,
    pub tasks: Option<Vec<String>>,
    pub n_shots: Option<usize>,
    pub enable_cot: Option<bool>,
    pub grader: Option<String>,
    pub system_prompt: Option<String>,
    pub verbose: bool,
    pub process: StaticAccuracyEvaluatorProcessSpec,
    pub evaluator_factory: Arc<dyn StaticAccuracyEvaluatorFactory>,
    /// Private, source-independent grading input restored from an archive.
    pub prepared: Option<Arc<aiperf_results::accuracy::protocol::EvaluatorPreparedArchive>>,
}

impl NativeStaticAccuracyPlanParts {
    /// Transfer every supplied field without selecting fixture policy or defaults.
    pub fn into_plan(self) -> plan::NativeStaticAccuracyPlan {
        plan::NativeStaticAccuracyPlan {
            benchmark: self.benchmark,
            tasks: self.tasks,
            n_shots: self.n_shots,
            enable_cot: self.enable_cot,
            grader: self.grader,
            system_prompt: self.system_prompt,
            verbose: self.verbose,
            process: self.process,
            evaluator_factory: self.evaluator_factory,
            prepared: self.prepared,
        }
    }
}
