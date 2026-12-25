// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral canonical workload and dataset plans.
//!
//! The common plan owns resolved-run facts and prepared workload inputs. Native
//! execution supplies evaluator and transport state through the two extension
//! parameters; hosted preparation uses their unit defaults.

use std::ops::{Deref, DerefMut};
use std::path::PathBuf;
use std::sync::Arc;

use aiperf_core::config::failure::OnFailure;
use aiperf_core::config::model::DispatchMode;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::report::run_export::UserFileSpecV2;
use aiperf_core::protocol::protocol_dto::{ArtifactSpec, MetricsSpec, ModelsSpec, PhaseSpec};
use aiperf_core::protocol::sidecar_input::{
    CONTENT_SERVER_SIDECAR_ID, ContentServerSpec, GPU_TELEMETRY_SIDECAR_ID, GpuTelemetrySpec,
    LIVE_STREAMING_SIDECAR_ID, LiveStreamingSpec, NETWORK_LATENCY_SIDECAR_ID, NetworkLatencySpec,
    PreparedSidecarInputs, SERVER_METRICS_SIDECAR_ID, ServerMetricsSpec,
};

use crate::input::dataset_input::PreparedDatasetInput;
use crate::scheduling::endpoint_plan::CanonicalEndpointPlan;

/// The execution model encoded by a fully lowered workload plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CanonicalWorkloadKind {
    /// A resident linear dataset executed by the scheduled runtime.
    Scheduled,
    /// A fully lowered graph bundle executed by the graph runtime.
    Graph,
    /// A static evaluator workload.
    StaticAccuracy,
    /// Live agent sessions as phase load (`WorkloadKind::Agent`).
    Agent,
    /// Fully sealed canonical fragments for the native shadow-replay pipeline.
    #[cfg(feature = "streaming")]
    ShadowReplay,
}

/// Fully typed inputs required after a protocol implementation has validated
/// and lowered its authored request.
///
/// `A` is the native static-accuracy extension and `N` carries native-only
/// execution state. Field access to `N` is available through [`Deref`], so a
/// native specialization can keep its established `plan.transport` spelling.
pub struct CanonicalWorkloadPlan<A = (), N = ()> {
    pub benchmark_id: String,
    pub random_seed: Option<u64>,
    /// Controller-authored recorded-replay identities expected from this worker group.
    pub planned_replay_traces:
        std::collections::BTreeSet<crate::graph::supplement::PlannedReplayTraceInstance>,
    pub workers: usize,
    pub artifact_dir: PathBuf,
    pub models: ModelsSpec,
    pub endpoint: CanonicalEndpointPlan,
    pub dataset: CanonicalDatasetPlan<A>,
    pub tokenizer: aiperf_core::protocol::protocol_dto::TokenizerSpec,
    /// The tokenizer instance this lowering already loaded for the run.
    ///
    /// Runtime-only prepared state: it is not serialized and is absent on a
    /// plan restored from a portable archive, on native graph, accuracy and
    /// agent lowerings, or when a server tokenizer is selected. Scheduled and
    /// hosted graph lowerings retain their local instance for execution instead
    /// of parsing the same vocabulary a second time.
    pub prepared_tokenizer: Option<Arc<dyn TextTokenizer>>,
    pub phases: Vec<PhaseSpec>,
    /// Original authored phase position for each composed execution phase,
    /// parallel to [`Self::phases`]. `Some(i)` is the phase's zero-based index
    /// in the authored `phases` sequence (dropped authored phases still
    /// consume their index); `None` marks a lowering-synthesized phase with no
    /// authored source, such as the trajectory agentic warmup barrier. Export
    /// identity reads this mapping; execution indexing, RNG derivation, and
    /// distributed issuance never do.
    pub authored_phase_indices: Vec<Option<usize>>,
    pub metrics: MetricsSpec,
    /// Parent-resolved live statistics cadence, shared by single-thread and
    /// sharded publishers; never read from process environment in execution.
    pub live_stats_interval: std::time::Duration,
    pub artifacts: ArtifactSpec,
    pub export: aiperf_core::model::report::export_config::ExportConfig,
    pub sidecars: CanonicalSidecarPlan,
    pub user_files: Vec<UserFileSpecV2>,
    /// Optional configured run-failure behavior. `None` lets each execution
    /// path select its default at the point of use
    /// ([`OnFailure::scheduled_or_default`] / [`OnFailure::graph_or_default`]).
    pub failure_policy: Option<OnFailure>,
    /// Scheduled run-owned relative-delay suppression; graph timing has its own policy.
    pub ignore_trace_delays: bool,
    /// Admission strategy for `workers>1` scheduled execution (`runtime.dispatch`).
    /// Consumed only by the sharded thread-per-core path; the single-thread
    /// coordinator path has no cross-thread admission concern.
    pub dispatch_mode: DispatchMode,
    /// Logical placement width captured before physical worker adjustments.
    pub virtual_worker_width: Option<usize>,
    /// Named submission scenario (`--scenario`), if the run is scenario-locked.
    pub scenario: Option<String>,
    /// `runtime.workers` as authored, before any runtime reduction of `workers`.
    pub requested_workers: usize,
    /// Reasons `workers` fell below `requested_workers`, in application order.
    pub worker_reduction_reasons: Vec<&'static str>,
    /// Recorded-replay facts established during canonical corpus admission.
    pub recorded_replay_provenance: Option<RecordedReplayProvenanceFacts>,
    /// Whether live metric snapshots compute sweep-line curves.
    pub live_sweeps: bool,
    /// Native execution state absent from time-free hosted plans.
    pub native: N,
}

impl<A, N> Deref for CanonicalWorkloadPlan<A, N> {
    type Target = N;

    fn deref(&self) -> &Self::Target {
        &self.native
    }
}

impl<A, N> DerefMut for CanonicalWorkloadPlan<A, N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.native
    }
}

impl<A, N> CanonicalWorkloadPlan<A, N> {
    /// The execution model selected by canonical lowering.
    #[must_use]
    pub fn kind(&self) -> CanonicalWorkloadKind {
        match &self.dataset {
            CanonicalDatasetPlan::PreparedLinear(_) => CanonicalWorkloadKind::Scheduled,
            CanonicalDatasetPlan::Graph(_) => CanonicalWorkloadKind::Graph,
            CanonicalDatasetPlan::StaticAccuracy(_) => CanonicalWorkloadKind::StaticAccuracy,
            CanonicalDatasetPlan::Agent(_) => CanonicalWorkloadKind::Agent,
        }
    }
}

/// Protocol-neutral retention of one run's already decoded sidecar inputs.
pub enum CanonicalSidecarPlan {
    /// Protocol-v2 direct adapter outputs retained through execution.
    Prepared(Arc<PreparedSidecarInputs>),
}

impl CanonicalSidecarPlan {
    pub fn content_server(&self) -> anyhow::Result<Option<&ContentServerSpec>> {
        let Self::Prepared(inputs) = self;
        inputs.get(CONTENT_SERVER_SIDECAR_ID)
    }

    pub fn gpu_telemetry(&self) -> anyhow::Result<Option<&GpuTelemetrySpec>> {
        let Self::Prepared(inputs) = self;
        inputs.get(GPU_TELEMETRY_SIDECAR_ID)
    }

    pub fn network_latency(&self) -> anyhow::Result<Option<&NetworkLatencySpec>> {
        let Self::Prepared(inputs) = self;
        inputs.get(NETWORK_LATENCY_SIDECAR_ID)
    }

    pub fn server_metrics(&self) -> anyhow::Result<Option<&ServerMetricsSpec>> {
        let Self::Prepared(inputs) = self;
        inputs.get(SERVER_METRICS_SIDECAR_ID)
    }

    pub fn live_streaming(&self) -> anyhow::Result<Option<&LiveStreamingSpec>> {
        let Self::Prepared(inputs) = self;
        inputs.get(LIVE_STREAMING_SIDECAR_ID)
    }
}

/// Protocol-neutral dataset selection.
pub enum CanonicalDatasetPlan<A = ()> {
    /// Canonical linear dataset loaded once during protocol-v2 preparation.
    PreparedLinear(PreparedDatasetInput),
    /// Canonical evaluator selection and dataset-load policy.
    StaticAccuracy(A),
    /// Canonical graph bundle returned directly by the selected adapter.
    Graph(Box<GraphDatasetPlan>),
    /// Live agent task corpus and policy (`WorkloadKind::Agent`).
    Agent(Box<crate::scheduling::agent_task::AgentTaskPlan>),
}

impl<A> CanonicalDatasetPlan<A> {
    /// Whether this run drives the graph engine rather than the scheduled one.
    pub fn is_graph(&self) -> bool {
        matches!(self, Self::Graph(_))
    }
}

/// Fully prepared graph execution input.
pub struct GraphDatasetPlan {
    pub input: Arc<GraphInputBundle>,
    /// Redacted remote source identity and downloaded-file provenance.
    pub remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    pub random_seed: Option<u64>,
    pub default_output_tokens: usize,
    /// Bind the resolved `default_output_tokens` to an unauthored generation slot.
    pub bind_default_output_tokens: bool,
    pub allow_dataset_wrap: bool,
    pub t_star_window: crate::graph::tstar::TStarWindow,
    pub cache_bust_target: crate::input::graph_input::CacheBustTarget,
    /// Whether recorded chat media UUIDs receive the trace digest.
    pub cache_bust_media_uuids: bool,
    /// Verbatim endpoint-level conversation system message on every graph request.
    pub system_prompt: Option<String>,
    /// Ignore recorded trace inter-message/inter-request delays.
    pub ignore_trace_delays: bool,
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Runtime per-tree profiling idle cap, without dataset time rewriting.
    pub trace_idle_gap_cap_seconds: Option<f64>,
    /// Resume recorded-agent replay from the controller-owned checkpoint.
    pub replay_resume: bool,
    /// Opt-in Playback Bundle v1 output directory.
    pub playback_output: Option<PathBuf>,
    /// Fail unless every planned request matched its plan.
    pub plan_fidelity_gate: bool,
    /// The growable segment catalog of a lazily planned source.
    pub catalog: Option<aiperf_core::segment_store::catalog::SegmentCatalog>,
    /// The plan-on-demand recipe a duration-bounded generated stream carries.
    pub lazy_recipe: Option<crate::input::graph_input::LazyGraphRecipe>,
    /// The AgentPerf v2 loop laid out over `input`'s roots.
    pub loop_plan: Option<Arc<crate::graph::loop_plan::GraphLoopPlan>>,
}

/// Public, content-free recorded-replay provenance established during corpus
/// admission and carried to the final artifact owner.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordedReplayProvenanceFacts {
    /// Digest of the loaded strict replay manifest.
    pub manifest_digest: String,
    /// Source digest for every admitted replay task, keyed by stable identity.
    pub recording_digests: std::collections::BTreeMap<String, String>,
    /// Resolved effective request-profile digest for every admitted replay task.
    pub request_profile_digests: std::collections::BTreeMap<String, String>,
    /// Resolved environment digest for every admitted replay task.
    pub environment_digests: std::collections::BTreeMap<String, String>,
    /// User-supplied hardware description retained in publication-safe provenance.
    pub hardware_description: Option<String>,
    /// Whether scenario admission considers the result submission-valid.
    pub submission_valid: bool,
    /// Stable explicit reasons an unsafe scenario override made the result non-comparable.
    pub debug_overrides: Vec<String>,
}

/// Whether a run's live result-map projection computes sweep-line curves.
pub fn live_sweeps_for_runtime(
    runtime: Option<&aiperf_core::config::model::runtime::Runtime>,
) -> bool {
    runtime
        .is_some_and(|runtime| runtime.ui == aiperf_core::config::model::runtime::UiType::Dashboard)
}
