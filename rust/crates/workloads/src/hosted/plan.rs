// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted execution plans and conversion from canonical preparation facts.

use std::{path::PathBuf, sync::Arc};

use aiperf_core::config::failure::OnFailure;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::protocol::protocol_dto::{ModelsSpec, PhaseSpec, TokenizerSpec};
use aiperf_core::protocol::sidecar_input::{
    PreparedSidecarInputs, SERVER_METRICS_SIDECAR_ID, ServerMetricsSpec,
};
use aiperf_core::segment_store::catalog::SegmentCatalog;

use crate::dataset::Dataset;
use crate::dataset::loader::{RowOrigin, TraceSchedulingHints};
use crate::dataset::loaders::LoaderRegistry;
use crate::graph::loop_plan::GraphLoopPlan;
use crate::graph::tstar::TStarWindow;
use crate::input::dataset_input::{DatasetInputAdapterResolver, PreparedDatasetInput};
use crate::input::graph_input::{CacheBustTarget, GraphInputAdapterResolver, LazyGraphRecipe};
use crate::plan::{CanonicalDatasetPlan, CanonicalSidecarPlan, CanonicalWorkloadPlan};
use crate::scheduling::endpoint_plan::CanonicalEndpointPlan;

/// Which hosted lowering a prepared run selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostedLoweringMode {
    /// A graph workload replayed by the trajectory engine.
    Trajectory,
    /// A graph workload on the graph phase runtime.
    Graph,
    /// A scheduled workload over a linear dataset.
    Scheduled,
}

/// The owner registries and adapters a lowering is built over.
pub struct HostedLoweringInputs {
    pub endpoints: EndpointRegistry,
    pub dataset_formats: LoaderRegistry,
    pub graph_inputs: Arc<dyn GraphInputAdapterResolver>,
    pub dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
    pub sidecar_inputs: Arc<PreparedSidecarInputs>,
    pub profiles: Vec<ValidatedEndpointProfileV2>,
    /// Media policy installed after native prefetch selection.
    ///
    /// The hosted seam supplies one that refuses every path or remote reference
    /// before file or network I/O; a live lowering leaves it `None`.
    pub media_resolver: Option<Arc<dyn crate::dataset::MediaResolver>>,
}

/// The lowered facts a hosted run executes.
pub struct HostedPlan {
    pub benchmark_id: String,
    pub random_seed: Option<u64>,
    pub artifact_dir: PathBuf,
    pub models: ModelsSpec,
    pub endpoint: CanonicalEndpointPlan,
    pub tokenizer: TokenizerSpec,
    /// The tokenizer instance the lowering already loaded, when it kept one.
    pub prepared_tokenizer: Option<Arc<dyn TextTokenizer>>,
    pub phases: Vec<PhaseSpec>,
    /// Each executed phase's authored origin; `None` marks a
    /// lowering-synthesized phase (the graph loop's primer-only WARMUP).
    /// Empty means every phase is authored in execution order.
    pub authored_phase_indices: Vec<Option<usize>>,
    pub failure_policy: Option<OnFailure>,
    pub ignore_trace_delays: bool,
    /// The run's decoded sidecar inputs.
    pub sidecars: Arc<PreparedSidecarInputs>,
    pub dataset: HostedDataset,
    /// Positional scheduler metadata of a scheduled lowering.
    pub scheduling_hints: Option<Box<dyn SchedulingHintLookup>>,
}

impl HostedPlan {
    /// The authored server-metrics scrape interval, when the run collects them.
    pub fn server_metrics_interval_ns(&self) -> anyhow::Result<Option<i64>> {
        Ok(self
            .sidecars
            .get::<ServerMetricsSpec>(SERVER_METRICS_SIDECAR_ID)?
            .map(|spec| spec.collection_interval_ns))
    }
}

/// The dataset shape a lowering produced.
pub enum HostedDataset {
    /// A canonical linear dataset.
    Linear(PreparedDatasetInput),
    /// A canonical graph bundle.
    Graph(Box<HostedGraphDataset>),
    /// A dataset shape the hosted runtime does not execute.
    Other,
}

/// The graph dataset facts a hosted graph run consumes.
pub struct HostedGraphDataset {
    pub input: Arc<GraphInputBundle>,
    pub default_output_tokens: usize,
    /// Bind `default_output_tokens` to the request body's generation slot for a
    /// node that authored no per-node limit. Set only when the route lowers an
    /// authored graph, the dataset is `public`, and it authors `dataset.osl`.
    pub bind_default_output_tokens: bool,
    pub allow_dataset_wrap: bool,
    pub t_star_window: TStarWindow,
    pub cache_bust_target: CacheBustTarget,
    pub cache_bust_media_uuids: bool,
    pub system_prompt: Option<String>,
    pub replay_resume: bool,
    pub playback_output: Option<PathBuf>,
    pub plan_fidelity_gate: bool,
    pub catalog: Option<SegmentCatalog>,
    pub lazy_recipe: Option<LazyGraphRecipe>,
    pub loop_plan: Option<Arc<GraphLoopPlan>>,
}

/// Scheduler metadata bound to one immutable prepared dataset snapshot.
pub trait SchedulingHintLookup: Send + Sync {
    /// Whether `dataset` is the snapshot that supplied the hint coordinates.
    fn check_snapshot(&self, dataset: &Arc<Dataset>) -> bool;
    /// One hint, read only from the snapshot that supplied its coordinates.
    fn get(
        &self,
        dataset: &Arc<Dataset>,
        session: &str,
        turn: usize,
    ) -> anyhow::Result<Option<&(TraceSchedulingHints, RowOrigin)>>;
}

/// Retain the canonical facts a hosted run executes and discard native-only state.
pub fn hosted_plan_from_canonical(
    plan: CanonicalWorkloadPlan,
    scheduling_hints: Option<Box<dyn SchedulingHintLookup>>,
) -> HostedPlan {
    let CanonicalSidecarPlan::Prepared(sidecars) = plan.sidecars;
    let dataset = match plan.dataset {
        CanonicalDatasetPlan::PreparedLinear(input) => HostedDataset::Linear(input),
        CanonicalDatasetPlan::Graph(input) => {
            let input = *input;
            HostedDataset::Graph(Box::new(HostedGraphDataset {
                input: input.input,
                default_output_tokens: input.default_output_tokens,
                bind_default_output_tokens: input.bind_default_output_tokens,
                allow_dataset_wrap: input.allow_dataset_wrap,
                t_star_window: input.t_star_window,
                cache_bust_target: input.cache_bust_target,
                cache_bust_media_uuids: input.cache_bust_media_uuids,
                system_prompt: input.system_prompt,
                replay_resume: input.replay_resume,
                playback_output: input.playback_output,
                plan_fidelity_gate: input.plan_fidelity_gate,
                catalog: input.catalog,
                lazy_recipe: input.lazy_recipe,
                loop_plan: input.loop_plan,
            }))
        }
        CanonicalDatasetPlan::StaticAccuracy(_) => HostedDataset::Other,
        CanonicalDatasetPlan::Agent(_) => HostedDataset::Other,
    };
    HostedPlan {
        benchmark_id: plan.benchmark_id,
        random_seed: plan.random_seed,
        artifact_dir: plan.artifact_dir,
        models: plan.models,
        endpoint: plan.endpoint,
        tokenizer: plan.tokenizer,
        prepared_tokenizer: plan.prepared_tokenizer,
        phases: plan.phases,
        authored_phase_indices: plan.authored_phase_indices,
        failure_policy: plan.failure_policy,
        ignore_trace_delays: plan.ignore_trace_delays,
        sidecars,
        dataset,
        scheduling_hints,
    }
}
