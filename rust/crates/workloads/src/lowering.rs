// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral lowering from resolved runs to canonical workload plans.
//!
//! This module owns preparation data and policy only. Execution factories,
//! transport selection, readiness, and live registry composition stay in the
//! engine. Native synthetic-media publication is injected through the
//! workload-owned factory trait by the live caller.

pub mod dag_agentic;
pub mod graph;
mod legacy_reconstruction;

use std::collections::BTreeMap;
use std::fmt::{self, Debug};
use std::path::PathBuf;
use std::sync::Arc;

use crate::dataset::loaders::LoaderRegistry;
use crate::dataset::loaders::compose::{MaterializedTracePromptStorage, TracePromptStoragePolicy};
use crate::dataset::loaders::format_resolution::is_authored_graph_format;
use crate::dataset::synthesis::generator::{
    SyntheticAudioConfig, SyntheticImageConfig, SyntheticMediaGenerator,
    SyntheticMediaGeneratorFactory, SyntheticVideoConfig,
};
use crate::graph::recorded_trace::weka_timestamps::WekaNestedTimestampBasis;
use crate::input::dataset_input::{
    DatasetInputAdapterResolver, DatasetInputContext, FileDatasetSpec, PublicDatasetSourceSpec,
    PublicDatasetSpec,
};
use crate::input::execution_input::{dispatch_for_run, metrics_for_run, models_for_run};
use crate::input::graph_input::{
    GraphInputAdapterResolver, GraphInputContext, GraphInputExecutionPolicy,
};
use crate::input::local_tokenizer::{LocalTokenizerError, load_spec_tokenizer_unmeasured};
use crate::input::online_tokenizer::{
    OnlineTokenizerSourceResolver, default_dataset_is_synthetic, lower_tokenizer_for_endpoint,
    lower_workload_tokenizer,
};
use crate::input::prepared_source::{PreparedSourceOverrides, dataset_input_for_preparation};
use crate::scheduling::endpoint_plan::CanonicalEndpointPlan;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::endpoints::{EndpointRegistry, Modality};
use aiperf_core::model::report::run_export::{
    artifacts_for_run, export_for_run_with_authored_seed,
};
use aiperf_core::protocol::protocol_dto::{ArtifactSpec, PhaseSpec, TokenizerSpec};
use aiperf_core::protocol::sidecar_input::PreparedSidecarInputs;
use aiperf_core::rng::RngRoot;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use crate::plan::{
    CanonicalDatasetPlan, CanonicalSidecarPlan, CanonicalWorkloadPlan, GraphDatasetPlan,
    RecordedReplayProvenanceFacts, live_sweeps_for_runtime,
};

/// Local tokenizer acquisition installed by the preparation owner.
///
/// Native execution supplies its measured wrapper; time-free callers retain the
/// default unmeasured loader.
pub type LocalTokenizerLoader =
    fn(
        &TokenizerSpec,
    ) -> Result<Arc<dyn aiperf_core::model::exchange::TextTokenizer>, LocalTokenizerError>;

/// Immutable preparation collaborators shared by native and hosted lowering.
///
/// This context deliberately has no execution-factory, transport, readiness,
/// report-identity, or live-publisher state. The engine's `LoweringContext` owns one
/// beside those execution-only collaborators; hosted callers construct it
/// directly from the owning endpoint, loader, and input-adapter registries.
#[derive(Clone)]
pub struct LoweringContext {
    endpoints: EndpointRegistry,
    dataset_formats: LoaderRegistry,
    graph_inputs: Arc<dyn GraphInputAdapterResolver>,
    dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
    sidecar_inputs: Arc<PreparedSidecarInputs>,
    source_overrides: PreparedSourceOverrides,
    endpoint_profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
    endpoint_profile_indexes: Arc<BTreeMap<String, usize>>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    configuration_narrative: Option<Arc<std::sync::atomic::AtomicBool>>,
    authored_random_seed: AuthoredRandomSeed,
    /// Caller-owned media policy installed after native prefetch selection.
    media_resolver: Option<Arc<dyn crate::dataset::MediaResolver>>,
    local_tokenizer_loader: LocalTokenizerLoader,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AuthoredRandomSeed {
    #[default]
    Unnormalized,
    Normalized(Option<u64>),
}

impl AuthoredRandomSeed {
    fn resolve(self, run_seed: Option<u64>) -> Option<u64> {
        match self {
            Self::Unnormalized => run_seed,
            Self::Normalized(authored) => authored,
        }
    }
}

impl LoweringContext {
    /// Freeze validated profiles beside direct owner registries and adapters.
    pub fn new(
        endpoints: EndpointRegistry,
        dataset_formats: LoaderRegistry,
        graph_inputs: Arc<dyn GraphInputAdapterResolver>,
        dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
        sidecar_inputs: Arc<PreparedSidecarInputs>,
        profiles: Vec<ValidatedEndpointProfileV2>,
        media_resolver: Option<Arc<dyn crate::dataset::MediaResolver>>,
    ) -> Result<Self> {
        let mut endpoint_profile_indexes = BTreeMap::new();
        for (index, profile) in profiles.iter().enumerate() {
            let profile_id = profile.profile_id.clone();
            ensure!(
                endpoint_profile_indexes
                    .insert(profile_id.clone(), index)
                    .is_none(),
                "duplicate validated endpoint profile ID {profile_id:?}"
            );
        }
        Ok(Self {
            endpoints,
            dataset_formats,
            graph_inputs,
            dataset_inputs,
            sidecar_inputs,
            source_overrides: PreparedSourceOverrides::default(),
            endpoint_profiles: Arc::new(profiles),
            endpoint_profile_indexes: Arc::new(endpoint_profile_indexes),
            cancellation: None,
            configuration_narrative: None,
            authored_random_seed: AuthoredRandomSeed::Unnormalized,
            media_resolver,
            local_tokenizer_loader: load_spec_tokenizer_unmeasured,
        })
    }

    /// Record the authored seed when the run carries a normalized effective root.
    pub fn with_authored_random_seed(mut self, authored: Option<u64>) -> Self {
        self.authored_random_seed = AuthoredRandomSeed::Normalized(authored);
        self
    }

    fn authored_random_seed(&self) -> AuthoredRandomSeed {
        self.authored_random_seed
    }

    /// Install native tokenizer diagnostics without giving workloads an engine dependency.
    #[must_use]
    pub fn with_local_tokenizer_loader(mut self, loader: LocalTokenizerLoader) -> Self {
        self.local_tokenizer_loader = loader;
        self
    }

    /// Load a lowered tokenizer through this preparation owner's acquisition policy.
    pub fn load_spec_tokenizer(
        &self,
        spec: &TokenizerSpec,
    ) -> Result<Arc<dyn aiperf_core::model::exchange::TextTokenizer>, LocalTokenizerError> {
        (self.local_tokenizer_loader)(spec)
    }

    /// Enable the native configuration narrative for a live preparation.
    pub fn with_configuration_narrative(mut self) -> Self {
        self.configuration_narrative = Some(Arc::new(std::sync::atomic::AtomicBool::new(false)));
        self
    }

    /// Announce native configuration once, after tokenizer resolution.
    pub fn announce_configuration(&self) {
        let Some(announced) = &self.configuration_narrative else {
            return;
        };
        if announced.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        use aiperf_core::model::report::oracle_log::system::NativeResourcesConfiguring;
        use aiperf_core::model::report::oracle_log::system::SystemConfiguring;
        use aiperf_core::model::report::oracle_log::system::SystemStage;
        use aiperf_core::model::report::oracle_log::system::SystemStateChanged;
        aiperf_core::oracle_log!(SystemStateChanged {
            previous: SystemStage::Initializing,
            current: SystemStage::Configuring,
        });
        aiperf_core::oracle_log!(SystemConfiguring);
        aiperf_core::oracle_log!(NativeResourcesConfiguring);
    }

    /// Attach cooperative cancellation to dataset preparation.
    pub fn with_cancellation(
        mut self,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Self {
        self.cancellation = Some(cancellation);
        self
    }

    /// Clone the cooperative cancellation source.
    pub fn cancellation(&self) -> Option<aiperf_core::clock::cancellation::RunCancellation> {
        self.cancellation.clone()
    }

    /// Attach landed source substitutions without changing the canonical run.
    pub fn with_source_overrides(mut self, overrides: PreparedSourceOverrides) -> Self {
        self.source_overrides = overrides;
        self
    }

    /// Borrow the endpoint dialect registry.
    pub fn endpoints(&self) -> &EndpointRegistry {
        &self.endpoints
    }

    /// Borrow the dataset-format registry.
    pub fn dataset_formats(&self) -> &LoaderRegistry {
        &self.dataset_formats
    }

    /// Borrow the graph-input resolver.
    pub fn graph_inputs(&self) -> &dyn GraphInputAdapterResolver {
        self.graph_inputs.as_ref()
    }

    /// Borrow the dataset-input resolver.
    pub fn dataset_inputs(&self) -> &dyn DatasetInputAdapterResolver {
        self.dataset_inputs.as_ref()
    }

    /// Resolve file references under the same acquisition policy as the other
    /// dataset adapters before invoking a synchronous source loader.
    pub fn dataset_acquisition(&self) -> crate::dataset::loader::AcquisitionPolicy {
        self.dataset_inputs.acquisition()
    }

    /// Borrow landed source substitutions.
    pub fn source_overrides(&self) -> &PreparedSourceOverrides {
        &self.source_overrides
    }

    /// Borrow prepared sidecar inputs.
    pub fn sidecar_inputs(&self) -> &PreparedSidecarInputs {
        self.sidecar_inputs.as_ref()
    }

    /// Retain the prepared sidecar bundle in a canonical plan.
    pub fn sidecar_inputs_handle(&self) -> Arc<PreparedSidecarInputs> {
        self.sidecar_inputs.clone()
    }

    /// Resolve one validated endpoint profile by ID.
    pub fn endpoint_profile(&self, profile_id: &str) -> Result<&ValidatedEndpointProfileV2> {
        self.endpoint_profile_indexes
            .get(profile_id)
            .map(|index| &self.endpoint_profiles[*index])
            .ok_or_else(|| {
                anyhow!(
                    "endpoint profile {profile_id:?} is not defined; available: {}",
                    self.endpoint_profiles
                        .iter()
                        .map(|profile| profile.profile_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    }

    /// Resolve the default validated endpoint profile.
    pub fn default_endpoint_profile(&self) -> Result<&ValidatedEndpointProfileV2> {
        self.endpoint_profile("default")
    }

    /// Iterate validated profiles in authored order.
    pub fn endpoint_profiles(
        &self,
    ) -> impl ExactSizeIterator<Item = (&str, &ValidatedEndpointProfileV2)> {
        self.endpoint_profiles
            .iter()
            .map(|profile| (profile.profile_id.as_str(), profile))
    }

    /// Retain the validated profile collection in a canonical plan.
    pub fn endpoint_profiles_handle(&self) -> Arc<Vec<ValidatedEndpointProfileV2>> {
        self.endpoint_profiles.clone()
    }

    /// Borrow validated profiles as a slice for native transport validation.
    pub fn endpoint_profiles_slice(&self) -> &[ValidatedEndpointProfileV2] {
        self.endpoint_profiles.as_slice()
    }

    /// Borrow the profile index used by native transport validation.
    pub fn endpoint_profile_indexes(&self) -> &BTreeMap<String, usize> {
        self.endpoint_profile_indexes.as_ref()
    }

    /// Retain the profile index used by native transport validation.
    pub fn endpoint_profile_indexes_handle(&self) -> Arc<BTreeMap<String, usize>> {
        self.endpoint_profile_indexes.clone()
    }
}

/// Strict built-in workload authored config, shared by the scheduled and
/// graph workloads.
///
/// Workload kind is emergent (selected by workload id from the dataset+phase
/// shape), not a distinct config shape, so one typed struct carries both.
/// The graph-only fields are optional and consulted only on the graph arm —
/// impossible to misplace on a scheduled run. `deny_unknown_fields` still
/// rejects genuinely unknown keys; the two workloads' differing
/// failure-policy defaults are applied by their factories from `None`, not by
/// the struct.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkloadConfigV2 {
    /// Number of local execution / whole-trace placement workers.
    pub worker_count: usize,
    /// Dataset-factory- / graph-input-adapter-owned authored object.
    pub dataset: Box<RawValue>,
    /// Tokenizer-factory-owned authored object.
    pub tokenizer: Box<RawValue>,
    /// Phase-factory-owned authored objects.
    pub phases: Vec<PhaseSpec>,
    /// Optional run-failure policy; absent selects the workload's default
    /// (scheduled: resilient; graph: fail-fast).
    #[serde(default)]
    pub failure_policy: Option<OnFailure>,
    /// Replay engine selector (`trajectory`|`graph`, CLI `--replay-engine`).
    /// WEKA defaults to trajectory; other graph formats retain graph execution.
    /// Absent on scheduled runs.
    #[serde(default)]
    pub replay_engine: Option<String>,
    /// Collapse recorded leading offsets at warmup and profiling boundaries.
    #[serde(default)]
    pub burst_phase_starts: bool,
    /// Global replay idle-gap cap, seconds; applies to both WEKA arms
    /// (AgentX trajectory and graph).
    #[serde(default)]
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Graph execution sets `ExecutorFlags::ignore_edge_delays`. On the
    /// scheduled arm this projection is informational: the canonical plan and
    /// controller-owned corpus facts read `run.cfg.ignore_trace_delays` directly.
    #[serde(default)]
    pub ignore_trace_delays: bool,
    /// Whether the resolved run selected the canonical recorded-agent scenario.
    #[serde(default)]
    pub recorded_agent_default: bool,
    /// Controller-authored finite recorded-replay assignments for this worker group.
    #[serde(default)]
    pub planned_replay_traces:
        std::collections::BTreeSet<crate::graph::supplement::PlannedReplayTraceInstance>,
}

impl Debug for WorkloadConfigV2 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkloadConfigV2")
            .field("worker_count", &self.worker_count)
            .field("phase_count", &self.phases.len())
            .finish_non_exhaustive()
    }
}

/// The scheduled and graph workloads share one authored config type; the names
/// are retained as aliases so call sites and `downcast_ref` targets are stable.
pub type ScheduledWorkloadConfigV2 = WorkloadConfigV2;
/// See [`ScheduledWorkloadConfigV2`] — one shared type, workload kind emergent.
pub type GraphWorkloadConfigV2 = WorkloadConfigV2;

/// The replay engine a graph workload resolves to.
///
/// Resolves through `ReplayEngine::resolve_for_run` with the run's full
/// agentic timing intent (`aiperf_core::config::model::workload_kind::authored_agentic_timing`):
/// WEKA defaults to trajectory, `dag_jsonl` under agentic timing defaults to
/// trajectory, every other source defaults to graph. A profiling
/// `fixed_schedule` phase routes an unset WEKA selector to the graph arm, which
/// replays the recorded timeline; an explicit `--replay-engine trajectory`
/// stays trajectory so `lower_legacy_agentic` can refuse it.
pub fn resolved_replay_engine(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
) -> Result<aiperf_core::config::model::replay_engine::ReplayEngine> {
    let format = crate::input::graph_input::graph_input_format(&workload.dataset)?;
    let has_profiling_fixed_schedule = workload.phases.iter().any(|phase| {
        matches!(phase, PhaseSpec::FixedSchedule { .. }) && !phase.common().is_warmup()
    });
    aiperf_core::config::model::replay_engine::ReplayEngine::resolve_for_run(
        Some(&format),
        workload.replay_engine.as_deref(),
        has_profiling_fixed_schedule,
        aiperf_core::config::model::workload_kind::authored_agentic_timing(&run.cfg),
    )
    .map_err(anyhow::Error::msg)
}

/// Whether a graph workload takes the WEKA trajectory lowering
/// (`lower_legacy_agentic`): the trajectory replay engine on any source other
/// than `dag_jsonl`, which has its own lowering
/// ([`dag_agentic::wants_dag_agentic`]).
pub fn selects_trajectory_weka_lowering(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
) -> Result<bool> {
    Ok(resolved_replay_engine(run, workload)?.is_trajectory()
        && crate::input::graph_input::graph_input_format(&workload.dataset)? != "dag_jsonl")
}

/// Hosted graph lowering is not the trajectory engine: refuse a `dag_jsonl`
/// agentic replay run there rather than replay it as a graph run. A host
/// lowers it through [`lower_hosted_trajectory`].
pub fn refuse_hosted_dag_agentic(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
) -> Result<()> {
    ensure!(
        !dag_agentic::wants_dag_agentic(run, workload)?,
        "dag_jsonl agentic_replay resolves to the trajectory replay engine, which hosted graph \
         preparation does not run; lower it with the hosted trajectory entry point"
    );
    Ok(())
}

struct LoadedScheduledDataset {
    dataset: crate::input::dataset_input::PreparedDatasetInput,
    prepared_endpoint: Box<dyn aiperf_core::endpoints::PreparedEndpoint>,
    endpoint_id: aiperf_core::registry::registry_id::RegistryId,
    primary_model_name: String,
    tokenizer: TokenizerSpec,
    /// The instance this load already opened for composition, handed to
    /// execution so the response-tokenizer path reuses it instead of loading
    /// the same vocabulary a second time.
    prepared_tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
}

/// Prepare the default endpoint and primary model without resolving a tokenizer.
pub fn prepare_scheduled_endpoint(
    run: &BenchmarkRun,
    context: &LoweringContext,
) -> Result<(
    Box<dyn aiperf_core::endpoints::PreparedEndpoint>,
    aiperf_core::registry::registry_id::RegistryId,
    String,
)> {
    let profile = context.default_endpoint_profile()?;
    let prepared_endpoint = context
        .endpoints()
        .prepare(&profile.endpoint_id, profile.config.clone())
        .context("preparing the default endpoint for linear dataset composition")?;
    let models = models_for_run(run)?;
    let primary_model_name = models
        .items
        .first()
        .ok_or_else(|| anyhow!("scheduled execution requires at least one model"))?
        .name
        .clone();
    Ok((
        prepared_endpoint,
        profile.endpoint_id.clone(),
        primary_model_name,
    ))
}

/// Resolve the default endpoint, its resolved tokenizer, and the primary
/// model name for a scheduled workload without opening its dataset source.
///
/// Ordinary source loading and published-corpus restoration share this path.
/// A prepared-input archive restore resolves its tokenizer before the archive
/// compatibility check and prepares only the endpoint through
/// [`prepare_scheduled_endpoint`].
pub fn prepare_scheduled_endpoint_and_tokenizer(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload_tokenizer: &RawValue,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    diagnostics: PreparationDiagnostics,
) -> Result<(
    Box<dyn aiperf_core::endpoints::PreparedEndpoint>,
    aiperf_core::registry::registry_id::RegistryId,
    String,
    TokenizerSpec,
)> {
    let (prepared_endpoint, endpoint_id, primary_model_name) =
        prepare_scheduled_endpoint(run, context)?;
    let profile = context.default_endpoint_profile()?;
    let tokenizer = lower_tokenizer_for_endpoint(
        workload_tokenizer,
        tokenizers,
        prepared_endpoint.descriptor(),
        profile.config.use_server_token_count,
        default_dataset_is_synthetic(run),
    )?;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        context.announce_configuration();
    }
    Ok((
        prepared_endpoint,
        endpoint_id,
        primary_model_name,
        tokenizer,
    ))
}

/// Compose the synthetic prompt budget for this run's tokenizer: the oracle
/// deducts chat-template wrapping only under `--apply-chat-template`.
pub fn synthetic_prompt_budget(
    spec: &TokenizerSpec,
    tokenizer: &dyn aiperf_core::model::exchange::TextTokenizer,
    diagnostics: PreparationDiagnostics,
) -> Result<crate::dataset::synthesis::prompt_budget::PromptBudget> {
    use crate::dataset::synthesis::prompt_budget::{ChatTemplateOverhead, PromptBudget};

    let budget = PromptBudget::default();
    if !spec.apply_chat_template {
        return Ok(budget);
    }
    let overhead = match diagnostics {
        PreparationDiagnostics::Native => ChatTemplateOverhead::estimate(tokenizer),
        PreparationDiagnostics::TimeFree => {
            ensure!(
                !tokenizer.has_dynamic_chat_template(),
                "dynamic chat templates cannot be used during time-free prompt preparation"
            );
            ChatTemplateOverhead::estimate_at(tokenizer, std::time::UNIX_EPOCH)
                .map_err(|_| anyhow!("strict chat-template overhead estimation failed"))?
        }
    };
    Ok(match overhead {
        Some(overhead) => budget.with(Arc::new(overhead)),
        None => budget,
    })
}

/// Artifact file name for the opt-in product dataset/graph load phase record.
pub const DATASET_LOAD_TIMINGS_FILE: &str = "dataset-load-timings.json";

/// Dataset phase the AgentX trajectory WEKA reconstruction load records.
///
/// The graph adapters record [`crate::input::graph_input::GRAPH_INPUT_LOAD_PHASE`]
/// around their decode/prepare/lower pass. The trajectory arm records its own
/// load envelope around trace-source reading, reconstruction, lane selection
/// and dataset compilation, with those stages nested inside it. This envelope
/// provides the measured load duration for a default `weka_trace` run.
const LEGACY_WEKA_LOAD_PHASE: &str = "legacy_weka_load";

/// Start a load-timing recorder when the operator asked for one.
///
/// Presence-gated by `AIPERF_DATASET_TIMING` (wall-clock spans) or
/// `AIPERF_DATASET_ALLOCATIONS` (allocation counters); see
/// [`crate::dataset::dataset_timing`]. Absent, the product load path does no
/// timing work at all.
pub fn dataset_load_timing() -> Option<crate::dataset::dataset_timing::DatasetLoadTimingRecorder> {
    crate::dataset::dataset_timing::dataset_load_record_requested()
        .then(crate::dataset::dataset_timing::DatasetLoadTimingRecorder::real)
}

/// Publish one load's phase record into the run's artifact directory.
///
/// This is a diagnostic artifact, not a run output: a failure to write it is
/// reported and never fails the run. A second load in the same process
/// refreshes the file so the record always describes the latest load.
pub fn write_dataset_load_timings(
    run: &BenchmarkRun,
    timings: &crate::dataset::dataset_timing::DatasetLoadTimings,
) {
    let path = run.artifact_dir.join(DATASET_LOAD_TIMINGS_FILE);
    let written = (|| -> Result<()> {
        let bytes = timings
            .to_artifact_json()
            .context("serializing dataset load timings")?;
        std::fs::create_dir_all(&run.artifact_dir).with_context(|| {
            format!(
                "creating the artifact directory {}",
                run.artifact_dir.display()
            )
        })?;
        if path.exists() {
            std::fs::remove_file(&path)
                .with_context(|| format!("replacing the previous {}", path.display()))?;
        }
        aiperf_core::fsio::artifact_file::write_create_new(&path, &bytes)
            .with_context(|| format!("writing {}", path.display()))
    })();
    if let Err(error) = written {
        tracing::warn!(%error, "could not write the dataset load timing record");
    }
}

/// Publishes one load's timing record when it leaves scope.
///
/// The record exists to explain a load, and a load that failed is exactly when
/// it is needed most. Every earlier write site ran only after the fallible load
/// returned `Ok`, so an error or a panic left no record at all — an absent
/// artifact indistinguishable from a load that was never measured. This guard
/// publishes on drop instead, which covers:
///
/// - the success path, once [`Self::succeeded`] is called before returning;
/// - every `?` early return, because the guard drops while the function's scope
///   unwinds and the outcome is still the default
///   [`crate::dataset::dataset_timing::LoadOutcome::Failed`];
/// - a panic unwind, for the same reason.
///
/// It cannot cover `SIGKILL`, which runs no destructors: a hard kill leaves no
/// record and no process left to write one.
///
/// The default outcome is `Failed` on purpose. A future `?` added above the
/// success mark then leaves an honest failure record instead of silently
/// reverting to "no record".
pub struct DatasetLoadTimingPublisher<'a> {
    run: &'a BenchmarkRun,
    recorder: Option<crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    failure: Option<String>,
    completed: bool,
}

impl<'a> DatasetLoadTimingPublisher<'a> {
    /// Start a publisher for one native load; inert when no record was requested.
    pub fn new(run: &'a BenchmarkRun) -> Self {
        Self::for_diagnostics(run, PreparationDiagnostics::Native)
    }

    /// Start a publisher only for native diagnostics, never for time-free preparation.
    pub fn for_diagnostics(run: &'a BenchmarkRun, diagnostics: PreparationDiagnostics) -> Self {
        Self {
            run,
            recorder: match diagnostics {
                PreparationDiagnostics::Native => dataset_load_timing(),
                PreparationDiagnostics::TimeFree => None,
            },
            failure: None,
            completed: false,
        }
    }

    /// The recorder to hand to the load, or `None` when no record was requested.
    pub fn recorder(&self) -> Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder> {
        self.recorder.as_ref()
    }

    /// Mark the load as completed. Call on the success path before returning.
    pub fn succeeded(&mut self) {
        self.completed = true;
    }

    /// Attach the error that ended the load, for the record's `failure` field.
    pub fn note_failure(&mut self, error: &anyhow::Error) {
        self.failure = Some(format!("{error:#}"));
    }
}

impl Drop for DatasetLoadTimingPublisher<'_> {
    fn drop(&mut self) {
        let Some(recorder) = self.recorder.take() else {
            return;
        };
        let timings = if self.completed {
            recorder.finish()
        } else {
            recorder.finish_failed(
                self.failure
                    .take()
                    .unwrap_or_else(|| "the load did not complete".to_owned()),
            )
        };
        write_dataset_load_timings(self.run, &timings);
    }
}

/// Diagnostic timing is native-only, independently of logging enablement.
#[derive(Clone, Copy)]
pub enum PreparationDiagnostics {
    Native,
    TimeFree,
}

impl PreparationDiagnostics {
    pub fn capture<T>(self, capture: impl FnOnce() -> T) -> Option<T> {
        match self {
            Self::Native => Some(capture()),
            Self::TimeFree => None,
        }
    }
}

/// Load the exact composed scheduled corpus before endpoint binding publishes its
/// immutable resident representation.
#[allow(clippy::too_many_arguments)]
fn load_scheduled_dataset(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    trace_prompt_storage: Arc<dyn TracePromptStoragePolicy>,
    diagnostics: PreparationDiagnostics,
) -> Result<LoadedScheduledDataset> {
    validate_scheduled_agentic_entry(run, workload)?;
    let (prepared_endpoint, endpoint_id, primary_model_name, tokenizer) = {
        let _prepare = timing.map(|timing| timing.span("endpoint_prepare"));
        prepare_scheduled_endpoint_and_tokenizer(
            run,
            context,
            &workload.tokenizer,
            tokenizers,
            diagnostics,
        )?
    };
    let endpoint_descriptor = prepared_endpoint.descriptor();
    // The selected loader sees the endpoint's extra request fields so a
    // loader-owned collision guard (Baseten's per-turn keys) can refuse a
    // dataset that would overwrite them.
    let endpoint_extra = prepared_endpoint.config().as_raw().extra.as_ref();
    use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoaded;
    use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoading;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        context.announce_configuration();
        aiperf_core::oracle_log!(TokenizerLoading);
    }
    let tokenizer_load_anchor = diagnostics.capture(aiperf_core::clock::RealClockAnchor::now);
    let tokenizer_impl = {
        let _load = timing.map(|timing| timing.span("tokenizer_load"));
        match diagnostics {
            PreparationDiagnostics::Native => context.load_spec_tokenizer(&tokenizer)?,
            PreparationDiagnostics::TimeFree => load_spec_tokenizer_unmeasured(&tokenizer)?,
        }
    };
    if let Some(anchor) = tokenizer_load_anchor {
        aiperf_core::oracle_log!(TokenizerLoaded {
            seconds: anchor.now_ns().max(0) as f64 / 1_000_000_000.0,
        });
    }
    // The rankings composer synthesizes text query/passage rows and is correct
    // only for text-input rerankers. `image_retrieval` also advertises a
    // `Rankings` output but consumes image input, so keying solely on the output
    // modality would misroute it to the text composer and leave every turn
    // imageless (the request builder then rejects it). Restrict the rankings
    // composer to endpoints whose input is not image-based so image-input
    // reranking flows through the media-generating synthetic composer.
    let rankings = endpoint_descriptor
        .output_modalities
        .contains(&Modality::Rankings)
        && !endpoint_descriptor
            .input_modalities
            .contains(&Modality::Image);
    let models = models_for_run(run)?;
    let prepare_context = DatasetInputContext {
        cancellation: context.cancellation(),
        dataset_formats: context.dataset_formats(),
        models: &models,
        run_rng_root: RngRoot::new(run.random_seed),
        tokenizer: tokenizer_impl.as_ref(),
        rankings,
        endpoint_descriptor,
        endpoint_extra,
        trace_prompt_storage,
        media_generator_factory,
        prompt_budget: synthetic_prompt_budget(&tokenizer, tokenizer_impl.as_ref(), diagnostics)?,
        trace_window: run.cfg.trace_timestamp_window().map_or_else(
            Default::default,
            |(start, end)| crate::dataset::TraceWindow {
                start_ms: start.map(|value| value as f64),
                end_ms: end.map(|value| value as f64),
            },
        ),
        fixed_schedule_phase: run
            .cfg
            .phases
            .as_deref()
            .unwrap_or_default()
            .iter()
            .find(|phase| {
                matches!(
                    phase.kind,
                    aiperf_core::config::model::phase::PhaseKind::FixedSchedule { .. }
                )
            })
            .map(|phase| phase.common.name.as_str()),
        profiling_request_cap: run.cfg.profiling_request_cap(),
        load_timing: timing,
        media_resolver: context.media_resolver.clone(),
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("creating linear dataset preparation runtime")?;
    let local = tokio::task::LocalSet::new();
    let dataset_input =
        dataset_input_for_preparation(context.source_overrides(), run, &workload.dataset)?;
    use aiperf_core::model::report::oracle_log::dataset::DatasetLoaded;
    use aiperf_core::model::report::oracle_log::dataset::DatasetLoadedNanos;
    use aiperf_core::model::report::oracle_log::dataset::DatasetPreparing;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        aiperf_core::oracle_log!(DatasetPreparing);
    }
    let dataset_load_anchor = diagnostics.capture(aiperf_core::clock::RealClockAnchor::now);
    let dataset = {
        let _dataset_load = timing.map(|timing| timing.span("dataset_load"));
        local
            .block_on(
                &runtime,
                context
                    .dataset_inputs()
                    .load(&dataset_input, &prepare_context),
            )
            .context("loading and validating authored linear dataset")?
    };
    // The oracle-compatible line quantises the duration to 10 ms (`{:.2}` on
    // seconds). Publish the same measured value in nanoseconds on its own
    // native line so a receipt can resolve a sub-10 ms effect from stdout
    // without enabling `AIPERF_DATASET_TIMING`, which is off for a run whose
    // numbers are reported. The oracle line stays byte-identical.
    if let Some(anchor) = dataset_load_anchor {
        let dataset_load_ns = anchor.now_ns().max(0) as u64;
        aiperf_core::oracle_log!(DatasetLoaded {
            seconds: dataset_load_ns as f64 / 1_000_000_000.0,
        });
        aiperf_core::oracle_log!(DatasetLoadedNanos {
            nanos: dataset_load_ns,
        });
    }
    Ok(LoadedScheduledDataset {
        dataset,
        prepared_endpoint,
        endpoint_id,
        primary_model_name,
        tokenizer,
        prepared_tokenizer: tokenizer_impl,
    })
}

/// Decode a workload's authored dataset JSON with the dataset path redacted.
///
/// The corpus request digest is computed over a peer-visible value, so an
/// authored `path` must never carry a credential-bearing URL or a local
/// filesystem location into it.
pub(crate) fn corpus_request_dataset(raw: &str) -> Result<Value> {
    let mut dataset: Value = serde_json::from_str(raw)?;
    if let Some(path) = dataset.get("path").and_then(Value::as_str) {
        dataset["path"] = Value::String(aiperf_core::model::exchange::redact::redact_dataset_path(
            path,
        ));
    }
    Ok(dataset)
}

pub fn scheduled_corpus_request(
    run: &BenchmarkRun,
    workload: &ScheduledWorkloadConfigV2,
    tokenizer: &TokenizerSpec,
) -> Result<[u8; 32]> {
    // Bind authored corpus-selecting settings and effective class-selection
    // identity. Process-local paths, worker counts, runtime delivery settings
    // and per-invocation run identity are excluded: they differ between the
    // publisher and its workers, and `benchmark_id` is minted fresh on every
    // invocation, so binding it would make two invocations of one authored
    // configuration unable to share a corpus. The graph arm excludes the same
    // things (`graph_corpus_request`).
    let dataset = corpus_request_dataset(workload.dataset.get())?;
    let tokenizer_config: Value = serde_json::from_str(workload.tokenizer.get())?;
    let bytes = serde_json::to_vec(&serde_json::json!({
        "random_seed": run.random_seed,
        "dataset": dataset,
        "tokenizer": tokenizer_config,
        "effective_tokenizer": crate::precache::tokenizer_identity_json(tokenizer),
        "endpoint": run.cfg.endpoint,
        "models": run.cfg.models,
        "ignore_trace_delays": run.cfg.ignore_trace_delays,
        // `trace_timestamp_window` is authored `cfg.phases` data that survives
        // worker-group partitioning: the partition rewrites per-phase request
        // budgets but leaves a fixed schedule untouched, so the controller and
        // every worker hash the same value.
        "trace_timestamp_window": run.cfg.trace_timestamp_window(),
        // The profiling request cap selects corpus rows, so it is bound. It is
        // NOT read from this run's `cfg.phases`: worker-group partitioning
        // rewrites each group's `phases[].requests` to the slice it owns, which
        // would make every worker disagree with its controller. A worker-group
        // run carries the controller's authored value in
        // `authored_corpus_bounds`; an unpartitioned run is its own author.
        "profiling_request_cap": run.authored_profiling_request_cap(),
    }))?;
    Ok(*blake3::hash(&bytes).as_bytes())
}

/// The scheduled corpus preparation request a run binds its corpus to.
///
/// Exposed so a downstream crate's tests can prove that a controller's
/// authored run and the worker-group runs it partitions compute the same
/// identity; production code reaches it only through the restore and publish
/// paths in this module.
#[cfg(feature = "test-util")]
pub fn scheduled_corpus_request_for_tests(
    run: &BenchmarkRun,
    workload: &ScheduledWorkloadConfigV2,
    tokenizer: &TokenizerSpec,
) -> Result<[u8; 32]> {
    scheduled_corpus_request(run, workload, tokenizer)
}

// Hosted preparation retains trace hashes or lengths, never generated text that
// could be mistaken for authored content. Literal prompts bypass this policy.
type HostedHintRows = std::collections::BTreeMap<
    String,
    std::collections::BTreeMap<
        usize,
        (
            crate::dataset::loader::TraceSchedulingHints,
            crate::dataset::loader::RowOrigin,
        ),
    >,
>;

#[derive(Default)]
struct HostedTracePromptStorage {
    rows: std::sync::Mutex<HostedHintRows>,
}

impl HostedTracePromptStorage {
    fn validated_hints(
        row: &crate::dataset::loader::MooncakeRow,
    ) -> crate::dataset::error::Result<&crate::dataset::loader::TraceSchedulingHints> {
        row.scheduling_hints.as_ref().map_err(|error| {
            crate::dataset::error::DatasetError::Validation(format!("{}: {error}", row.origin))
        })
    }
}

impl TracePromptStoragePolicy for HostedTracePromptStorage {
    fn stores_generated_prompt(&self, _hash_ids: &[i64]) -> bool {
        false
    }

    fn captures_scheduling_hints(&self) -> bool {
        true
    }

    fn measures_preparation_time(&self) -> bool {
        false
    }

    fn validate_scheduling_hints(
        &self,
        row: &crate::dataset::loader::MooncakeRow,
    ) -> crate::dataset::error::Result<()> {
        Self::validated_hints(row).map(|_| ())
    }

    fn capture_scheduling_hints(
        &self,
        row: &crate::dataset::loader::MooncakeRow,
        session: &crate::dataset::model::SessionId,
        turn: usize,
    ) -> crate::dataset::error::Result<()> {
        let hints = Self::validated_hints(row)?;
        let mut rows = self.rows.lock().map_err(|_| {
            crate::dataset::error::DatasetError::Validation(
                "hosted scheduling hint capture poisoned".into(),
            )
        })?;
        if rows
            .entry(session.as_str().into())
            .or_default()
            .insert(turn, (hints.clone(), row.origin.clone()))
            .is_some()
        {
            return Err(crate::dataset::error::DatasetError::Validation(
                "duplicate hosted scheduling hint coordinates".into(),
            ));
        }
        Ok(())
    }
}

/// Non-wire scheduler metadata owned by one immutable prepared dataset snapshot.
/// No serialization, global registry, or request-path locking is involved.
pub struct HostedSchedulingHints {
    dataset: Arc<crate::dataset::Dataset>,
    rows: HostedHintRows,
}

impl HostedSchedulingHints {
    /// Check the snapshot before any positional lookup, including empty tables.
    pub fn check_snapshot(&self, dataset: &Arc<crate::dataset::Dataset>) -> bool {
        Arc::ptr_eq(&self.dataset, dataset)
    }

    /// Read one hint only from the snapshot that supplied its coordinates.
    pub fn get(
        &self,
        dataset: &Arc<crate::dataset::Dataset>,
        session: &str,
        turn: usize,
    ) -> Result<
        Option<&(
            crate::dataset::loader::TraceSchedulingHints,
            crate::dataset::loader::RowOrigin,
        )>,
    > {
        anyhow::ensure!(
            self.check_snapshot(dataset),
            "hosted scheduling hint dataset snapshot mismatch"
        );
        Ok(self.rows.get(session).and_then(|turns| turns.get(&turn)))
    }
}

impl crate::hosted::plan::SchedulingHintLookup for HostedSchedulingHints {
    fn check_snapshot(&self, dataset: &Arc<crate::dataset::Dataset>) -> bool {
        HostedSchedulingHints::check_snapshot(self, dataset)
    }

    fn get(
        &self,
        dataset: &Arc<crate::dataset::Dataset>,
        session: &str,
        turn: usize,
    ) -> Result<
        Option<&(
            crate::dataset::loader::TraceSchedulingHints,
            crate::dataset::loader::RowOrigin,
        )>,
    > {
        HostedSchedulingHints::get(self, dataset, session, turn)
    }
}

/// Hosted preparation and its snapshot-bound, non-serialized metadata.
pub struct HostedScheduledPlan {
    /// Native canonical plan.
    pub plan: CanonicalWorkloadPlan,
    /// Scheduler metadata bound after resident endpoint preparation.
    pub scheduling_hints: HostedSchedulingHints,
}

/// Lower admitted inline/local/cache scheduled input without a transport.
///
/// Dataset descriptors must already refer to inline records, local files or
/// verified cache files. Public authoring admission must refuse online acquisition
/// before calling this lowerer; remote descriptors are not in its time-free scope.
/// Trace-only rows retain their authored lengths/hash identities instead of
/// materializing synthetic text. Scheduling begins only after the host starts
/// its follower clock. The supplied resolver must likewise be unmeasured;
/// [`CachedOnlineTokenizerSourceResolver`] supplies the cache-only implementation.
/// Synthetic media generation is refused before native generators are constructed:
/// token-only hosting has no audio/video surface or synthesized image geometry.
pub fn lower_hosted_scheduled(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<HostedScheduledPlan> {
    let storage = Arc::new(HostedTracePromptStorage::default());
    // No native timing publisher: even an ambient diagnostic request must not
    // install a real clock or write a timing artifact during hosted preparation.
    let plan = lower_scheduled_with_storage_and_timing(
        run,
        context,
        workload,
        tokenizers,
        Arc::new(HostedMediaRefusal),
        None,
        storage.clone(),
        PreparationDiagnostics::TimeFree,
    )?;
    let CanonicalDatasetPlan::PreparedLinear(input) = &plan.dataset else {
        anyhow::bail!("hosted scheduled preparation did not produce a linear snapshot");
    };
    let rows = std::mem::take(
        &mut *storage
            .rows
            .lock()
            .map_err(|_| anyhow::anyhow!("hosted scheduling hint capture poisoned"))?,
    );
    let scheduling_hints = HostedSchedulingHints {
        dataset: input.dataset.clone(),
        rows,
    };
    Ok(HostedScheduledPlan {
        plan,
        scheduling_hints,
    })
}

pub fn lower_scheduled<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    let mut publisher = DatasetLoadTimingPublisher::new(run);
    let outcome = lower_scheduled_with_timing(
        run,
        context,
        workload,
        tokenizers,
        media_generator_factory,
        publisher.recorder(),
    );
    match &outcome {
        Ok(_) => publisher.succeeded(),
        Err(error) => publisher.note_failure(error),
    }
    outcome
}

pub fn has_agentic_timing(run: &BenchmarkRun) -> bool {
    run.cfg
        .phases
        .as_deref()
        .into_iter()
        .flatten()
        .any(|phase| {
            phase
                .common
                .timing_mode
                .as_deref()
                .is_some_and(|mode| mode.eq_ignore_ascii_case("agentic_replay"))
        })
}

/// Whether this run selects the scheduled raw-content Mooncake consumer.
pub fn scheduled_agentic_replay_requested(run: &BenchmarkRun) -> Result<bool> {
    if !has_agentic_timing(run) {
        return Ok(false);
    }
    let format = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(aiperf_core::config::model::workload_kind::dataset_format_token);
    let is_untyped_agentx = matches!(
        run.cfg.scenario.as_deref(),
        Some("agentx" | "inferencex-agentx-mvp")
    ) && format.is_none()
        && aiperf_core::config::model::replay_engine::ReplayEngine::parse(
            run.cfg.replay_engine.as_deref(),
        )
        .map_err(|error| anyhow!(error))?
            != Some(aiperf_core::config::model::replay_engine::ReplayEngine::Graph);
    Ok(format == Some("mooncake_trace") || is_untyped_agentx)
}

pub fn validate_scheduled_agentic_entry(
    run: &BenchmarkRun,
    workload: &ScheduledWorkloadConfigV2,
) -> Result<()> {
    if !has_agentic_timing(run) {
        return Ok(());
    }
    ensure!(
        scheduled_agentic_replay_requested(run)?,
        "scheduled agentic_replay currently requires a mooncake_trace dataset"
    );
    validate_scheduled_agentic_composition(run, workload)
}

/// Validate the scheduled AgenticReplay composition before mutating prepared state.
pub fn validate_scheduled_agentic_composition(
    run: &BenchmarkRun,
    workload: &ScheduledWorkloadConfigV2,
) -> Result<()> {
    let authored = run.cfg.phases.as_deref().unwrap_or(&[]);
    ensure!(
        authored.len() == workload.phases.len(),
        "scheduled agentic_replay requires one resolved phase per authored phase"
    );
    for (index, _) in workload
        .phases
        .iter()
        .enumerate()
        .filter(|(_, phase)| !phase.common().is_warmup())
    {
        ensure!(
            authored[index]
                .common
                .timing_mode
                .as_deref()
                .is_some_and(|mode| mode.eq_ignore_ascii_case("agentic_replay")),
            "scheduled agentic_replay cannot mix agentic and non-agentic profiling phases (phase {index})"
        );
    }
    ensure!(
        dispatch_for_run(run) == aiperf_core::config::model::DispatchMode::Centralized,
        "agentic_replay requires centralized dispatch (runtime.dispatch = centralized)"
    );
    ensure!(
        !run.cfg.finite_replay.unwrap_or(false),
        "finite_replay requires the trajectory WEKA agentic engine; scheduled Mooncake replay does not execute finite replay"
    );
    ensure!(
        !run.cfg.ignore_trace_delays,
        "--ignore-trace-delays is unsupported with scheduled Mooncake agentic_replay"
    );
    Ok(())
}

fn dataset_allows_wrap(dataset: &Value) -> bool {
    dataset
        .pointer("/synthesis/allow_dataset_wrap")
        .filter(|value| !value.is_null())
        .or_else(|| dataset.pointer("/options/allow_dataset_wrap"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Recover Agentic marker ownership from the authored scheduled dataset.
/// Unlike the ordinary scheduled projection, this preserves explicit `none`.
pub fn scheduled_agentic_cache_bust_policy(
    workload: &ScheduledWorkloadConfigV2,
) -> Result<(
    aiperf_core::model::exchange::cache_bust::CacheBustTarget,
    bool,
)> {
    let dataset_json: Value = serde_json::from_str(workload.dataset.get())?;
    let target = [
        "/synthesis/cache_bust_target",
        "/cache_bust/target",
        "/prompts/cache_bust/target",
    ]
    .into_iter()
    .find_map(|pointer| {
        dataset_json
            .pointer(pointer)
            .filter(|value| !value.is_null())
    })
    .cloned()
    .map(|target| {
        serde_json::from_value::<aiperf_core::model::exchange::cache_bust::CacheBustTarget>(target)
            .context("invalid scheduled agentic cache-bust target")
    })
    .transpose()?
    .unwrap_or(aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix);
    let allow_dataset_wrap = dataset_allows_wrap(&dataset_json);
    Ok((target, allow_dataset_wrap))
}

/// Build the complete prepared-input contract required by scheduled
/// `PhaseSpec::AgenticReplay`: cache identity, tree facts, lane plan, and the
/// typed cross-phase warmup carrier. Canonical source programs preserve the
/// authored message bodies while scheduling metadata is reconstructed here.
pub fn prepare_scheduled_agentic_inputs(
    run: &BenchmarkRun,
    workload: &ScheduledWorkloadConfigV2,
    dataset: &mut crate::input::dataset_input::PreparedDatasetInput,
) -> Result<()> {
    if !scheduled_agentic_replay_requested(run)? {
        return Ok(());
    }
    validate_scheduled_agentic_entry(run, workload)?;
    ensure!(
        dataset.full_view().sampling_strategy() == "sequential",
        "scheduled agentic_replay requires sequential dataset sampling"
    );
    let (cache_bust_target, allow_dataset_wrap) = scheduled_agentic_cache_bust_policy(workload)?;
    dataset.cache_bust_target = None;
    dataset.agentic_cache_bust_target = Some(cache_bust_target);
    if dataset
        .dataset
        .conversations()
        .iter()
        .flat_map(|conversation| &conversation.turns)
        .any(|turn| turn.message_program.is_none())
    {
        let published = aiperf_core::segment_store::LayeredSegmentBuilder::new()
            .finish_with_programs(aiperf_core::segment_store::program::ProgramBuilder::new())?;
        let replacement = crate::dataset::Dataset::new(
            Vec::new(),
            published.store,
            published.programs,
            "sequential",
            crate::dataset::model::ConversationContextMode::DeltasWithResponses,
        )?;
        let canonical = std::sync::Arc::try_unwrap(std::mem::replace(
            &mut dataset.dataset,
            std::sync::Arc::new(replacement),
        ))
        .map_err(|_| anyhow!("scheduled Mooncake dataset was shared before agentic preparation"))?
        .into_agentic_mooncake(
            cache_bust_target,
            run.cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.extra.get("ignore_eos"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
                || run
                    .cfg
                    .scenario
                    .as_deref()
                    .and_then(crate::agentx::scenario::get_scenario)
                    .is_some_and(|spec| spec.require_ignore_eos),
        )
        .map_err(|error| anyhow!(error))?;
        dataset.dataset = std::sync::Arc::new(canonical);
    }

    let reconstructed: Vec<crate::agentx::loader::ReconstructedConversation> = dataset
        .dataset
        .conversations()
        .iter()
        .map(|conversation| {
            let session_id = conversation.session_id.clone();
            crate::agentx::loader::ReconstructedConversation {
                replay_scope_id: session_id.to_string(),
                parent_conversation_id: None,
                turns: conversation
                    .turns
                    .iter()
                    .enumerate()
                    .map(|(index, turn)| crate::agentx::loader::ReconstructedTurn {
                        timestamp_ms: turn.timestamp_ms,
                        delay_ms: turn.delay_ms,
                        api_time_ms: turn
                            .recorded_outcome
                            .and_then(|outcome| outcome.duration_e2e_ms),
                        source_trace_id: session_id.to_string(),
                        source_outer_idx: index as i64,
                        source_inner_idx: None,
                        source_kind: turn.source_kind.clone().unwrap_or_default(),
                        model: turn
                            .model
                            .clone()
                            .map(|model| model.to_string())
                            .unwrap_or_default(),
                        max_tokens: turn.max_tokens.unwrap_or(1) as i64,
                        raw_messages: Vec::new(),
                        reset_context: turn.reset_context,
                        theoretical_prefix_cache_hit_blocks: 0,
                        theoretical_prefix_cache_total_blocks: 0,
                        input_kind: None,
                        spawn_branch: Vec::new(),
                        join_prerequisite: Vec::new(),
                    })
                    .collect(),
                session_id: session_id.to_string(),
            }
        })
        .collect();
    let (start_min_ratio, start_max_ratio) = materialized_trajectory_window(&run.cfg)?;
    let profiling = workload
        .phases
        .iter()
        .find(|phase| !phase.common().is_warmup())
        .ok_or_else(|| anyhow!("scheduled agentic_replay requires a profiling phase"))?;
    let concurrency = profiling.concurrency().ok_or_else(|| {
        anyhow!("agentic_replay requires --concurrency for scheduled session-tree lanes")
    })?;
    let sampleable_root_count = dataset.full_view().sampleable_positions().count() as u64;
    let lane_options = crate::agentx::weka_dataset::TrajectoryLaneOptions {
        concurrency,
        base_seed: run.random_seed.unwrap_or(0),
        start_min_ratio,
        start_max_ratio,
        allow_dataset_wrap,
        cache_bust_enabled: cache_bust_target
            != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
        expected_num_sessions: profiling
            .common()
            .sessions
            .and_then(|sessions| sessions.resolve(Some(sampleable_root_count)))
            .map(|sessions| i64::try_from(sessions).unwrap_or(i64::MAX)),
        full_pass: profiling
            .common()
            .sessions
            .is_some_and(aiperf_core::config::model::phase::PhaseSessions::is_all),
        total_expected_requests: profiling
            .common()
            .requests
            .map(|requests| i64::try_from(requests).unwrap_or(i64::MAX)),
        expected_duration_sec: profiling.common().duration,
    };
    let lanes = crate::agentx::weka_dataset::select_trajectory_lanes(&reconstructed, &lane_options)
        .map_err(|error| anyhow!(error))?;
    ensure!(
        !lanes.lanes.is_empty(),
        "scheduled Mooncake produced no agentic profiling lanes"
    );
    dataset.agentic_trees = std::sync::Arc::new(crate::scheduling::agentic_tree::build_tree_specs(
        &reconstructed,
    )?);
    dataset.agentic_lanes = std::sync::Arc::new(crate::scheduling::agentic_tree::AgenticLanePlan {
        lanes: lanes.lanes,
        recycle_roots: lanes.recycle_roots,
        sampler_draws: lanes.sampler_draws,
        loop_layout: lanes.loop_layout,
    });
    dataset.warmup_handoff = crate::phase_decision::agentic_replay::new_warmup_handoff_carrier();
    Ok(())
}

/// Compose the mandatory warmup barrier and AgenticReplay profiling phases.
/// The returned origin map distinguishes the synthetic warmup from authored phases.
pub fn scheduled_agentic_replay_phases(
    run: &BenchmarkRun,
    workload: &ScheduledWorkloadConfigV2,
    agentic_lanes: &crate::scheduling::agentic_tree::AgenticLanePlan,
) -> Result<(Vec<PhaseSpec>, Vec<Option<usize>>)> {
    let phases = &workload.phases;
    if !scheduled_agentic_replay_requested(run)? {
        return Ok((phases.to_vec(), (0..phases.len()).map(Some).collect()));
    }
    let (start_min_ratio, start_max_ratio) = materialized_trajectory_window(&run.cfg)?;
    let dataset_json: Value = serde_json::from_str(workload.dataset.get())?;
    let idle_gap_cap_seconds = dataset_json
        .pointer("/synthesis/idle_gap_cap_seconds")
        .and_then(Value::as_f64);
    let profiling = phases
        .iter()
        .find(|phase| !phase.common().is_warmup())
        .ok_or_else(|| anyhow!("scheduled agentic_replay requires a profiling phase"))?;
    let concurrency = profiling.concurrency().ok_or_else(|| {
        anyhow!("agentic_replay requires --concurrency for scheduled session-tree lanes")
    })?;
    let warmup_count = agentic_lanes
        .lanes
        .iter()
        .flat_map(|lane| &lane.members)
        .filter(|member| member.next_turn_index > 0)
        .count();
    let mut warmup_common = profiling.common().clone();
    warmup_common.name = "warmup".to_string();
    warmup_common.kind = Some(aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup);
    warmup_common.exclude_from_results = true;
    warmup_common.agentic_cache_warmup_duration = warmup_agentic_cache_duration(phases);
    warmup_common.warmup_requests_per_lane = phases
        .iter()
        .find_map(|phase| phase.common().warmup_requests_per_lane);
    warmup_common.grace_period = resolve_agentic_warmup_grace(&warmup_common);
    warmup_common.agentic_warmup_grace_period = None;
    warmup_common.failed_request_threshold = None;
    warmup_common.requests = Some((warmup_count as u64).saturating_add(
        warmup_common.warmup_requests_per_lane.map_or(0, |quota| {
            (agentic_lanes.lanes.len() as u64).saturating_mul(u64::from(quota))
        }),
    ));
    warmup_common.sessions = None;
    warmup_common.duration = None;
    let agentic_phase =
        |common: aiperf_core::protocol::protocol_dto::PhaseCommonSpec| PhaseSpec::AgenticReplay {
            common,
            start_min_ratio,
            start_max_ratio,
            idle_gap_cap_seconds,
            system_idle_gap_cap_seconds: run.cfg.system_idle_gap_cap_seconds,
            burst_phase_starts: run.cfg.burst_phase_starts.unwrap_or(false),
            finite_replay: false,
            concurrency,
        };
    let projected = std::iter::once(agentic_phase(warmup_common))
        .chain(
            phases
                .iter()
                .filter(|phase| !phase.common().is_warmup())
                .map(|phase| agentic_phase(phase.common().clone())),
        )
        .collect();
    let authored_phase_indices = std::iter::once(None)
        .chain(
            phases
                .iter()
                .enumerate()
                .filter(|(_, phase)| !phase.common().is_warmup())
                .map(|(index, _)| Some(index)),
        )
        .collect();
    Ok((projected, authored_phase_indices))
}

/// Lower a scheduled workload into a canonical plan with an externally owned
/// timing recorder.
///
/// The caller owns the recorder's lifetime and publishes the record, which is
/// what lets `prepare_with_context` include the concurrently running readiness
/// probe in the same envelope.
pub fn lower_scheduled_with_timing<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    lower_scheduled_with_storage_and_timing(
        run,
        context,
        workload,
        tokenizers,
        media_generator_factory,
        timing,
        Arc::new(MaterializedTracePromptStorage),
        PreparationDiagnostics::Native,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn lower_scheduled_with_storage_and_timing<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    trace_prompt_storage: Arc<dyn TracePromptStoragePolicy>,
    diagnostics: PreparationDiagnostics,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    validate_scheduled_agentic_entry(run, workload)?;
    let LoadedScheduledDataset {
        dataset,
        prepared_endpoint,
        endpoint_id,
        primary_model_name,
        tokenizer,
        prepared_tokenizer,
    } = load_scheduled_dataset(
        run,
        context,
        workload,
        tokenizers,
        media_generator_factory,
        timing,
        trace_prompt_storage,
        diagnostics,
    )?;
    let mut dataset = dataset;
    prepare_scheduled_agentic_inputs(run, workload, &mut dataset)?;
    let dataset = {
        let _bind = timing.map(|timing| timing.span("resident_bind"));
        bind_resident_scheduled_dataset(
            dataset,
            prepared_endpoint,
            endpoint_id,
            &primary_model_name,
            timing,
            workload
                .phases
                .iter()
                .any(|phase| phase.common().is_warmup())
                || scheduled_agentic_replay_requested(run)?,
            diagnostics,
        )?
    };
    let reuse_prepared_tokenizer = tokenizer.server_url.is_none();
    let (phases, authored_phase_indices) =
        scheduled_agentic_replay_phases(run, workload, &dataset.agentic_lanes)?;
    let mut plan = build_common_plan(
        run,
        workload.worker_count,
        CanonicalDatasetPlan::PreparedLinear(dataset),
        tokenizer,
        &phases,
        crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            context.endpoint_profiles_handle(),
        ),
        CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
        workload.failure_policy,
        context,
    )?;
    plan.authored_phase_indices = authored_phase_indices;
    // Hand execution the tokenizer this load already opened, so the
    // response-tokenizer path does not re-open the same vocabulary. A
    // server-side spec selects a server tokenizer in execution, so it keeps
    // its own path.
    if reuse_prepared_tokenizer {
        plan.prepared_tokenizer = Some(prepared_tokenizer);
    }
    Ok(plan)
}

/// Bind a materialized scheduled dataset to a freshly prepared endpoint's
/// resident representation.
///
/// Shared by ordinary source loading ([`lower_scheduled`]) and cache
/// restoration ([`bind_restored_scheduled_dataset`]): a restored dataset is
/// bit-for-bit the same shape [`load_scheduled_dataset`] would have produced
/// before resident binding (`resident_endpoint_binding: None`), so both paths
/// must publish it through the identical one-time resident-endpoint
/// preparation rather than let a restore path diverge from it.
pub fn bind_resident_scheduled_dataset(
    mut dataset: crate::input::dataset_input::PreparedDatasetInput,
    prepared_endpoint: Box<dyn aiperf_core::endpoints::PreparedEndpoint>,
    endpoint_id: aiperf_core::registry::registry_id::RegistryId,
    primary_model_name: &str,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    has_warmup_phase: bool,
    diagnostics: PreparationDiagnostics,
) -> Result<crate::input::dataset_input::PreparedDatasetInput> {
    let mut preparation_table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let preparation_key = preparation_table
        .push(prepared_endpoint)
        .context("recording the default prepared endpoint for resident dataset binding")?;
    let preparation_table = Arc::new(preparation_table);
    let resident_endpoint_binding =
        crate::input::dataset_input::ResidentDatasetEndpointBinding::new(
            preparation_table,
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: preparation_key,
                endpoint_id,
            },
        );
    let preparation_resolver = resident_endpoint_binding
        .resolver()
        .context("building the default resident dataset endpoint resolver")?;
    let dataset_to_prepare = Arc::try_unwrap(dataset.dataset).map_err(|_| {
        anyhow!("scheduled dataset was shared before endpoint preparation completed")
    })?;
    let dataset_to_prepare = if dataset.skip_inputs_json {
        dataset_to_prepare.without_authored_input_programs()
    } else {
        dataset_to_prepare
    };
    use aiperf_core::model::report::oracle_log::dataset::ResidentDatasetPreparing;
    use aiperf_core::model::report::oracle_log::dataset::ResidentDatasetReady;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        aiperf_core::oracle_log!(ResidentDatasetPreparing);
    }
    dataset.dataset = crate::multiturn::prepare_resident_dataset_with_timing(
        dataset_to_prepare,
        preparation_resolver.as_ref(),
        primary_model_name,
        &crate::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
        timing,
        has_warmup_phase,
    )?;
    dataset.resident_endpoint_binding = Some(resident_endpoint_binding);
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        aiperf_core::oracle_log!(ResidentDatasetReady);
    }
    Ok(dataset)
}

/// Bind a dataset restored from a portable prepared-input archive to fresh
/// endpoint/runtime state without reopening its original source.
///
/// This mirrors [`lower_scheduled`] exactly except that the dataset itself is
/// already materialized (decoded from the archive by the caller), so no
/// dataset source, RNG root, or tokenizer-impl-driven composition runs here.
#[allow(clippy::too_many_arguments)]
pub fn bind_restored_scheduled_dataset<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &ScheduledWorkloadConfigV2,
    prepared_endpoint: Box<dyn aiperf_core::endpoints::PreparedEndpoint>,
    endpoint_id: aiperf_core::registry::registry_id::RegistryId,
    primary_model_name: String,
    tokenizer: TokenizerSpec,
    dataset: crate::input::dataset_input::PreparedDatasetInput,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    validate_scheduled_agentic_entry(run, workload)?;
    // The caller resolved the endpoint and tokenizer; configuration is
    // announced before the resident dataset binds, as for a fresh load.
    context.announce_configuration();
    let mut dataset = dataset;
    prepare_scheduled_agentic_inputs(run, workload, &mut dataset)?;
    let dataset = {
        let _bind = timing.map(|timing| timing.span("resident_bind"));
        bind_resident_scheduled_dataset(
            dataset,
            prepared_endpoint,
            endpoint_id,
            &primary_model_name,
            timing,
            workload
                .phases
                .iter()
                .any(|phase| phase.common().is_warmup())
                || scheduled_agentic_replay_requested(run)?,
            PreparationDiagnostics::Native,
        )?
    };
    let (phases, authored_phase_indices) =
        scheduled_agentic_replay_phases(run, workload, &dataset.agentic_lanes)?;
    let mut plan = build_common_plan(
        run,
        workload.worker_count,
        CanonicalDatasetPlan::PreparedLinear(dataset),
        tokenizer,
        &phases,
        crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            context.endpoint_profiles_handle(),
        ),
        CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
        workload.failure_policy,
        context,
    )?;
    plan.authored_phase_indices = authored_phase_indices;
    Ok(plan)
}

/// Bind a graph dataset restored from a portable prepared-input archive to
/// fresh endpoint/runtime state without reopening its original source.
///
/// Unlike [`bind_restored_scheduled_dataset`], a restored graph plan needs no
/// resident-endpoint binding step: [`GraphDatasetPlan`] carries no
/// per-endpoint resident representation the way a scheduled dataset does, so
/// the decoded plan is already in its final executable shape.
///
/// The trajectory weka path (`replay_engine: trajectory`) restores through
/// `bind_agentic_replay_dataset` at its own call site, so a
/// [`CanonicalDatasetPlan::PreparedLinear`] reaching this function fails
/// closed. A `recorded_agent_default` run also fails closed here: its
/// provenance validation needs a freshly loaded bundle.
pub fn bind_restored_graph_dataset<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizer: TokenizerSpec,
    dataset: CanonicalDatasetPlan<A>,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    // The one restore choke point: the cache-archive restore and the
    // published-corpus restore both bind here, and neither snapshot holds the
    // loop plan.
    refuse_graph_loop_route(
        run,
        workload,
        "a restored prepared-input cache or published corpus",
    )?;
    ensure!(
        !workload.recorded_agent_default,
        "prepared-input cache restoration does not yet support recorded-agent-default runs: \
         their provenance validation requires a freshly loaded bundle"
    );
    // The caller supplies the exact spec it validated for this restore; never
    // resolve a second identity here.
    let mut plan = match dataset {
        CanonicalDatasetPlan::Graph(mut graph) => {
            // A request-only replay archive already holds the bundle shaped by
            // the sessions budget and ramp exclusions, under phases the
            // archive's materialization digest binds. Restore re-applies only
            // the executed-phase work lowering does on top of that shaping.
            let request_only_phases = if graph.input.is_request_replay() {
                Some(request_only_executed_phases(workload)?)
            } else {
                None
            };
            // Output destinations are execution-local, never portable archive data.
            let dataset: Value = serde_json::from_str(workload.dataset.get())
                .context("decoding restored graph execution settings")?;
            graph.playback_output = dataset
                .pointer("/graph/playback_output")
                .and_then(Value::as_str)
                .map(PathBuf::from);
            build_common_plan(
                run,
                workload.worker_count,
                CanonicalDatasetPlan::Graph(graph),
                tokenizer,
                request_only_phases.as_deref().unwrap_or(&workload.phases),
                crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
                    context.endpoint_profiles_handle(),
                ),
                CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
                workload.failure_policy,
                context,
            )?
        }
        CanonicalDatasetPlan::PreparedLinear(_) => bail!(
            "prepared-input archive holds an AgentX trajectory (scheduled-shaped) dataset; \
             restoring the trajectory WEKA path is not yet supported for workload \"graph\""
        ),
        CanonicalDatasetPlan::StaticAccuracy(_) | CanonicalDatasetPlan::Agent(_) => {
            bail!("prepared-input archive does not contain a graph dataset for workload \"graph\"")
        }
    };
    plan.planned_replay_traces = workload.planned_replay_traces.clone();
    Ok(plan)
}

// Token-only hosting cannot synthesize processor geometry from media bytes.
// Refuse before constructing native generators, including FFmpeg's real-time
// safety watchdog. Native execution keeps its generators and watchdog intact.
pub struct HostedMediaRefusal;

impl SyntheticMediaGeneratorFactory for HostedMediaRefusal {
    fn image(
        &self,
        _config: &SyntheticImageConfig,
        _root: RngRoot,
    ) -> crate::dataset::error::Result<Box<dyn SyntheticMediaGenerator>> {
        Err(crate::dataset::error::DatasetError::Validation(
            "hosted token-only preparation does not support synthetic images".into(),
        ))
    }

    fn audio(
        &self,
        _config: &SyntheticAudioConfig,
        _root: RngRoot,
    ) -> crate::dataset::error::Result<Box<dyn SyntheticMediaGenerator>> {
        Err(crate::dataset::error::DatasetError::Validation(
            "hosted token-only preparation does not support synthetic audio".into(),
        ))
    }

    fn video(
        &self,
        _config: &SyntheticVideoConfig,
        _root: RngRoot,
    ) -> crate::dataset::error::Result<Box<dyn SyntheticMediaGenerator>> {
        Err(crate::dataset::error::DatasetError::Validation(
            "hosted token-only preparation does not support synthetic video".into(),
        ))
    }
}

pub fn graph_corpus_request(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
    tokenizer: &TokenizerSpec,
) -> Result<[u8; 32]> {
    // Bind every authored preparation policy and the effective class-selection
    // identity, not process-local endpoint tables, benchmark identity or output
    // directory. Only the digest is persisted.
    let legacy_selection = if selects_trajectory_weka_lowering(run, workload)? {
        ensure!(
            dispatch_for_run(run) == aiperf_core::config::model::DispatchMode::Centralized,
            "agentic_replay requires centralized dispatch (runtime.dispatch = centralized)"
        );
        ensure!(
            !workload
                .phases
                .iter()
                .any(|phase| matches!(phase, PhaseSpec::FixedSchedule { .. })),
            "published trajectory WEKA corpus cannot honor fixed_schedule"
        );
        let tool_shaped_messages =
            aiperf_core::config::model::dataset::weka_tool_shaped_messages_enabled(
                run.cfg
                    .datasets
                    .as_deref()
                    .and_then(|datasets| datasets.first()),
            )
            .map_err(|error| anyhow!("{error}"))?;
        let fork_parent_messages =
            aiperf_core::config::model::dataset::weka_fork_parent_messages_enabled(
                run.cfg
                    .datasets
                    .as_deref()
                    .and_then(|datasets| datasets.first()),
            )
            .map_err(|error| anyhow!("{error}"))?;
        let phase = workload
            .phases
            .iter()
            .find(|phase| !phase.common().is_warmup())
            .ok_or_else(|| anyhow!("trajectory WEKA run has no authored phase to profile"))?;
        Some(serde_json::json!({
            "concurrency": phase.concurrency(), "requests": phase.common().requests,
            "sessions": phase.common().sessions, "duration": phase.common().duration,
            "trajectory_start_min_ratio": run.cfg.trajectory_start_min_ratio,
            "trajectory_start_max_ratio": run.cfg.trajectory_start_max_ratio,
            "finite_replay": run.cfg.finite_replay,
            "burst_phase_starts": run.cfg.burst_phase_starts.unwrap_or(false),
            "ignore_trace_delays": run.cfg.ignore_trace_delays,
            "tool_shaped_messages": tool_shaped_messages,
            "fork_parent_messages": fork_parent_messages,
        }))
    } else {
        None
    };
    let dataset = corpus_request_dataset(workload.dataset.get())?;
    let tokenizer_config: Value = serde_json::from_str(workload.tokenizer.get())?;
    let bytes = serde_json::to_vec(&serde_json::json!({
        "random_seed": run.random_seed,
        "dataset": dataset, "tokenizer": tokenizer_config,
        "effective_tokenizer": crate::precache::tokenizer_identity_json(tokenizer),
        // `legacy_selection` binds per-phase `concurrency`, `requests` and
        // `sessions` — values worker-group partitioning DOES rewrite. It is safe
        // only because the digest requires centralized dispatch and trajectory WEKA
        // under centralized dispatch is always controller-owned, so
        // `build_worker_group_run` never partitions it. That is an invariant, not
        // a property of this field: if trajectory WEKA ever becomes worker-owned, this
        // must stop binding those values.
        "legacy_selection": legacy_selection, "replay_engine": workload.replay_engine,
        "source_paced_concurrency": source_paced_concurrency(&workload.phases)?,
        // Finite eager generated_agent preparation emits additional warmup trees
        // when a warmup phase exists. This is safe to bind because *presence* is
        // invariant: worker-group partitioning rewrites per-phase budgets and
        // concurrency, never whether a warmup phase exists. Do not add a budget or
        // concurrency value here — see `scheduled_corpus_request` for why.
        "has_warmup_phase": workload.phases.iter().any(|phase| phase.common().is_warmup()),
        "endpoint": run.cfg.endpoint, "models": run.cfg.models,
        "burst_phase_starts": workload.burst_phase_starts,
        "system_idle_gap_cap_seconds": workload.system_idle_gap_cap_seconds,
        "ignore_trace_delays": workload.ignore_trace_delays,
        "recorded_agent_default": workload.recorded_agent_default,
    }))?;
    Ok(*blake3::hash(&bytes).as_bytes())
}

pub fn lower_graph<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    // The recorder's envelope is the load itself: the publisher closes — and
    // writes — before post-load plan assembly, so `total_ns` never absorbs that
    // work and a failed load still leaves a record.
    let (prepared, tokenizer, dataset_value) = {
        let mut publisher = DatasetLoadTimingPublisher::new(run);
        // Marker whose `start_ns` is the offset from the recorder's origin to
        // the first product work: it is the recorder's own construction cost
        // (env/cache probes, thread census), which is inside `total_ns` but is
        // not product load work. The marker's duration is near-zero (exactly 0
        // under a virtual clock): `span()` captures `start_ns` at creation and
        // `close_phase` re-reads the clock on drop, so on a real clock
        // `phase_totals_ns["preparation_start"]` is a small non-zero duration
        // and only the span's `start_ns` carries the signal. Scoped so its
        // guard releases the recorder borrow before the publisher is mutated
        // below.
        {
            let _envelope_start = publisher
                .recorder()
                .map(|timing| timing.span("preparation_start"));
        }
        let outcome = (|| -> Result<(
            crate::input::graph_input::PreparedRunnerGraphInput,
            TokenizerSpec,
            Value,
        )> {
            let (endpoint_id, endpoint_requires_raw_token_ids) = {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("endpoint_prepare"));
                let default_endpoint = context.default_endpoint_profile()?;
                let endpoint_id = default_endpoint.endpoint_id.to_string();
                // The endpoint type is the only switch for a source that plans
                // token-exact prompts: its declared raw-token capability, never a
                // source option.
                let endpoint_requires_raw_token_ids = context

                    .endpoints()
                    .resolve_factory(&default_endpoint.endpoint_id)
                    .context("resolving the default endpoint for graph input preparation")?
                    .descriptor()
                    .requires_raw_token_ids;
                (endpoint_id, endpoint_requires_raw_token_ids)
            };
            let tokenizer = {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("tokenizer_prepare"));
                lower_workload_tokenizer(run, context.endpoints(), context.endpoint_profiles_slice(), &workload.tokenizer, tokenizers)?
            };
            let dataset_input = {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("dataset_prepare"));
                dataset_input_for_preparation(context.source_overrides(), run, &workload.dataset)?
            };
            let dataset_value: Value = {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("dataset_decode"));
                serde_json::from_str(dataset_input.get())
                    .context("decoding graph dataset for runtime preparation")?
            };
            {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("configuration_announce"));
                context.announce_configuration();
            }
            use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoaded;
            use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoading;
            aiperf_core::oracle_log!(TokenizerLoading);
            let tokenizer_load_anchor = aiperf_core::clock::RealClockAnchor::now();
            let tokenizer_impl = {
                let _load = publisher
                    .recorder()
                    .map(|timing| timing.span("tokenizer_load"));
                context.load_spec_tokenizer(&tokenizer)?
            };
            aiperf_core::oracle_log!(TokenizerLoaded {
                seconds: tokenizer_load_anchor.now_ns().max(0) as f64 / 1_000_000_000.0,
            });
            let (runtime, local) = {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("preparation_runtime"));
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .context("creating direct graph preparation runtime")?;
                let local = tokio::task::LocalSet::new();
                (runtime, local)
            };
            // Resolve the execution policy *before* opening the `graph_load`
            // span. It is a fallible argument to the adapter call, so Rust would
            // otherwise evaluate it while the guard is alive: a
            // `source_paced_concurrency` failure (two `source_paced` phases
            // authoring different overrides) would drop the guard and record a
            // near-zero `graph_load` for a load the adapter never saw. This
            // single-process route has no earlier validation of that
            // consistency, so the failure is reachable here.
            let execution_policy = graph_input_execution_policy(
                workload,
                endpoint_requires_raw_token_ids,
                context.source_overrides().expected_recorded_corpus_digest(),
            )?;
            let prepared = {
                let _phase = publisher
                    .recorder()
                    .map(|timing| timing.span("graph_load"));
                local
                    .block_on(
                        &runtime,
                        crate::input::graph_input::load_execution_graph_input(
                            context.graph_inputs(),
                            &dataset_input,
                            &GraphInputContext {
                                tokenizer: tokenizer_impl.as_ref(),
                                run_random_seed: run.random_seed,
                                // The same recorder reaches the adapter twice: here
                                // for the source identity it notes before reading,
                                // and as the timed argument owning the load
                                // envelope span.
                                load_timing: publisher.recorder(),
                            },
                            &endpoint_id,
                            execution_policy,
                            publisher.recorder(),
                        ),
                    )
                    .context("loading direct authored graph input")?
            };
            Ok((prepared, tokenizer, dataset_value))
        })();
        match &outcome {
            Ok(_) => publisher.succeeded(),
            Err(error) => publisher.note_failure(error),
        }
        outcome?
    };
    finish_graph_plan(run, context, workload, prepared, tokenizer, dataset_value)
}

/// Refuse the graph loop route ([`graph_loop_requested`]) on a preparation
/// route that cannot carry its loop plan.
///
/// The plan is laid out over the lowered roots by [`finish_graph_plan`] in
/// every process that runs the loop: the single process that drives every
/// lane, or, across worker groups, the controller (which drives the lanes)
/// and each worker group (which rebuilds the lane instances it is handed),
/// each from the authored source. No prepared-input snapshot, cache archive
/// or published corpus carries it, so a loop run prepared there would replay
/// as an ordinary graph run still labelled with the loop scenario. Every such
/// route calls this before it prepares anything. Hosted (embed) preparation
/// is not one of them: it lowers the authored source itself and lays the plan
/// out through the same [`finish_graph_plan`], so it must not call this.
pub fn refuse_graph_loop_route(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
    route: &str,
) -> Result<()> {
    ensure!(
        graph_loop_requested(run, workload)?.is_none(),
        "scenario {:?} on --replay-engine graph does not support {route}: its loop plan is laid \
         out over the authored dag_jsonl source in every process that runs the loop, and \
         {route} does not carry it. Run the scenario directly from the authored source",
        run.cfg.scenario.as_deref().unwrap_or_default()
    );
    Ok(())
}

/// The single selection point of the graph engine's loop route: the loop
/// rules to replay when the run resolves to the graph engine
/// (`--replay-engine graph`) on a `dag_jsonl` source and its scenario declares
/// `loop_rules` (AgentPerf v2), else `None` and the graph workload is
/// unchanged. The same scenario on the default trajectory engine runs its loop
/// through the `dag_jsonl` agentic lowering instead.
pub fn graph_loop_requested(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
) -> Result<Option<crate::agentx::scenario::LoopRules>> {
    if resolved_replay_engine(run, workload)?
        != aiperf_core::config::model::replay_engine::ReplayEngine::Graph
        || crate::input::graph_input::graph_input_format(&workload.dataset)? != "dag_jsonl"
    {
        return Ok(None);
    }
    Ok(crate::agentx::scenario::loop_rules_for(
        run.cfg.scenario.as_deref(),
    ))
}

/// Static admission for a run on the graph engine: refuse agentic intent the
/// graph engine would otherwise silently drop. Shared by `config validate`
/// and `profile`.
///
/// - A loop scenario replays its loop only over a `dag_jsonl` source.
/// - A non-loop `dag_jsonl` run under agentic timing (`timing_mode:
///   agentic_replay`, authored or scenario-locked) belongs to the trajectory
///   engine: the graph engine would replay the authored graph and ignore the
///   agentic lane placement, priming and recycling.
pub fn validate_graph_engine_route(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
) -> Result<()> {
    if resolved_replay_engine(run, workload)?
        != aiperf_core::config::model::replay_engine::ReplayEngine::Graph
    {
        return Ok(());
    }
    let format = crate::input::graph_input::graph_input_format(&workload.dataset)?;
    let scenario = run.cfg.scenario.as_deref();
    if crate::agentx::scenario::is_loop_scenario(scenario) {
        ensure!(
            format == "dag_jsonl",
            "scenario {:?} replays a timestamped dag_jsonl dataset on its loop; the graph input \
             resolved format {format:?}",
            scenario.unwrap_or_default()
        );
        return Ok(());
    }
    ensure!(
        format != "dag_jsonl"
            || !aiperf_core::config::model::workload_kind::authored_agentic_timing(&run.cfg),
        "--replay-engine graph cannot honor timing_mode agentic_replay on a dag_jsonl dataset: \
         the graph engine replays the authored graph and would ignore agentic lane placement, \
         priming and recycling. Omit --replay-engine (or pass --replay-engine trajectory) to \
         replay it as agentic replay, or remove timing_mode agentic_replay to run the graph; only \
         a loop scenario (agentperf-v2) runs agentic dag_jsonl on the graph engine"
    );
    Ok(())
}

/// Lay the scenario's loop out over the lowered roots, or `None` for a run
/// that does not select the graph loop route ([`graph_loop_requested`]).
///
/// The loop is the only execution of such a run on the graph engine: a source
/// other than `dag_jsonl` ([`validate_graph_engine_route`]), a non-centralized
/// dispatch, a second phase or a phase without a lane count fails closed
/// rather than replaying the corpus some other way, as does a dataset without
/// the scenario's first-turn-prefix cache bust.
pub fn graph_loop_plan(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
    prepared: &crate::input::graph_input::PreparedRunnerGraphInput,
) -> Result<Option<Arc<crate::graph::loop_plan::GraphLoopPlan>>> {
    validate_graph_engine_route(run, workload)?;
    let Some(rules) = graph_loop_requested(run, workload)? else {
        return Ok(None);
    };
    let scenario = run.cfg.scenario.as_deref().unwrap_or_default();
    ensure!(
        prepared.bundle.metadata.format == "dag_jsonl",
        "scenario {scenario:?} replays a timestamped dag_jsonl dataset on its loop; the graph \
         input resolved format {:?}",
        prepared.bundle.metadata.format
    );
    ensure!(
        dispatch_for_run(run) == aiperf_core::config::model::DispatchMode::Centralized,
        "scenario {scenario:?} requires centralized dispatch (runtime.dispatch = centralized)"
    );
    ensure!(
        workload.phases.len() == 1 && !workload.phases[0].common().is_warmup(),
        "scenario {scenario:?} runs exactly one profiling phase and primes its own lanes; \
         remove authored warmup or additional phases"
    );
    let concurrency = workload.phases[0].concurrency().ok_or_else(|| {
        anyhow!("scenario {scenario:?} needs --concurrency: one loop lane per concurrency slot")
    })?;
    if crate::agentx::scenario::get_scenario(scenario).is_some_and(|spec| {
        spec.require_cache_bust
            == Some(aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix)
    }) {
        ensure!(
            prepared.cache_bust_target
                == crate::input::graph_input::CacheBustTarget::FirstTurnPrefix,
            "scenario {scenario:?} requires the first_turn_prefix cache bust on its dataset"
        );
    }
    crate::graph::loop_plan::GraphLoopPlan::build(
        &prepared.bundle.programs,
        &rules,
        concurrency,
        workload.burst_phase_starts,
    )
    .with_context(|| format!("laying out the {scenario:?} loop over the graph roots"))
    .map(|plan| Some(Arc::new(plan)))
}

/// Compose the graph loop's WARMUP barrier and authored PROFILING phase.
/// Sharing the ordinary phase lifecycle keeps priming outside the measured
/// window and gives controller routing, sidecars and artifacts one phase map.
///
/// The warmup is primer-only: a nonempty primer population is its request bound
/// (an empty one stays unbounded because zero is not a valid request bound) and
/// every other bound or control the authored phase carried is dropped, so it
/// ends exactly when the primers drain rather than on a duration, session,
/// ramp, adaptive or cancellation trigger. Distributed activation mirrors this
/// after DTO translation, clearing its issuer-side equivalents of these fields.
pub(crate) fn graph_loop_phases(authored: &[PhaseSpec], primer_requests: usize) -> Vec<PhaseSpec> {
    let profiling = authored[0].clone();
    let mut warmup = profiling.clone();
    let common = warmup.common_mut();
    common.name = "warmup".to_owned();
    common.kind = Some(aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup);
    common.exclude_from_results = true;
    common.requests = (primer_requests > 0).then_some(primer_requests as u64);
    common.sessions = None;
    common.duration = None;
    common.grace_period = None;
    common.seamless = false;
    common.concurrency_ramp = None;
    common.prefill_ramp = None;
    common.rate_ramp = None;
    common.cancellation = None;
    common.adaptive_scale = None;
    common.agentic_cache_warmup_duration = None;
    common.warmup_requests_per_lane = None;
    common.agentic_warmup_grace_period = None;
    common.failed_request_threshold = None;
    vec![warmup, profiling]
}

/// Whether this preparation binds the resolved dataset output fallback to every
/// request body's generation slot for a node that authored no per-node limit.
///
/// Three facts must hold together:
///
/// - `dataset_value`'s `type` is `public`. An authored `file` dataset keeps its
///   previous body behavior.
/// - The prepared route lowers an authored graph. A `type: "public"` dataset
///   reaches the recorded public preparation for every recorded format
///   (`weka_trace`, `dynamo_trace`, `tracelab`, `aiperf_trace`), so the `type`
///   discriminator is the source's own, not the route's. Only an authored-graph
///   route lowers nodes that can omit an authored per-node limit; a recorded
///   replay compiler emits its own per-node limit for every node.
/// - `dataset.osl` is authored. An absent `osl` resolves the loader's one-token
///   fallback, which must not become a body budget.
pub fn binds_public_authored_dataset_fallback(dataset_value: &Value, route_format: &str) -> bool {
    dataset_value.get("type").and_then(Value::as_str) == Some("public")
        && is_authored_graph_format(route_format)
        && dataset_value.get("osl").is_some_and(|osl| !osl.is_null())
}

/// Assemble an acquired graph using the same policy as native preparation.
pub fn finish_graph_plan<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    mut prepared: crate::input::graph_input::PreparedRunnerGraphInput,
    tokenizer: TokenizerSpec,
    dataset_value: Value,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    let loop_plan = graph_loop_plan(run, workload, &prepared)?;
    if workload.burst_phase_starts && loop_plan.is_none() {
        collapse_graph_bundle_phase_start_offsets(&mut prepared.bundle);
    }
    let request_only_phases = if prepared.bundle.is_request_replay() {
        Some(prepare_request_only_replay(&mut prepared.bundle, workload)?)
    } else {
        None
    };
    let recorded_replay_provenance = if workload.recorded_agent_default {
        validate_recorded_agent_default_bundle_structure(&prepared.bundle)?;
        Some(validate_recorded_agent_default_runtime_locks(
            run, workload, &prepared,
        )?)
    } else {
        None
    };
    validate_graph_endpoint_profile_references(&prepared.bundle, context)?;
    // Every dataset field below is read from the same source the graph loader
    // consumed. The preparation source differs from the authored one only in
    // its landed path/replay-root overrides, which none of these fields carry,
    // so one decode serves both the loader and the plan.
    let trace_idle_gap_cap_seconds = dataset_value
        .pointer("/synthesis/idle_gap_cap_seconds")
        .and_then(Value::as_f64);
    if let Some(cap) = trace_idle_gap_cap_seconds
        && workload.system_idle_gap_cap_seconds.is_none()
    {
        tracing::warn!(
            trace_idle_gap_cap_seconds = cap,
            "Dataset trace_idle_gap_cap_seconds is set without profiling system_idle_gap_cap_seconds. Per-trace replay gaps are bounded, but aggregate benchmark idleness remains unbounded."
        );
    }
    let bind_default_output_tokens =
        binds_public_authored_dataset_fallback(&dataset_value, &prepared.bundle.metadata.format);
    let is_loop = loop_plan.is_some();
    let phases = if let Some(plan) = loop_plan.as_deref() {
        graph_loop_phases(&workload.phases, plan.primer_requests())
    } else if let Some(phases) = request_only_phases {
        phases
    } else {
        workload.phases.clone()
    };
    let dataset = GraphDatasetPlan {
        input: Arc::new(prepared.bundle),
        remote_provenance: prepared.remote_provenance,
        random_seed: prepared.random_seed,
        default_output_tokens: prepared.default_output_tokens,
        bind_default_output_tokens,
        allow_dataset_wrap: prepared.allow_dataset_wrap,
        t_star_window: prepared.t_star_window,
        cache_bust_target: prepared.cache_bust_target,
        cache_bust_media_uuids: prepared.cache_bust_media_uuids,
        system_prompt: dataset_value
            .get("system_prompt")
            .and_then(Value::as_str)
            .map(str::to_owned),
        ignore_trace_delays: workload.ignore_trace_delays,
        system_idle_gap_cap_seconds: workload.system_idle_gap_cap_seconds,
        trace_idle_gap_cap_seconds,
        replay_resume: dataset_value
            .pointer("/graph/resume")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        playback_output: dataset_value
            .pointer("/graph/playback_output")
            .and_then(Value::as_str)
            .map(std::path::PathBuf::from),
        plan_fidelity_gate: dataset_value
            .pointer("/options/plan_fidelity_gate")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        catalog: prepared.catalog,
        lazy_recipe: prepared.lazy_recipe,
        loop_plan,
    };
    let mut plan = build_common_plan(
        run,
        workload.worker_count,
        CanonicalDatasetPlan::Graph(Box::new(dataset)),
        tokenizer,
        &phases,
        crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            context.endpoint_profiles_handle(),
        ),
        CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
        workload.failure_policy,
        context,
    )?;
    plan.planned_replay_traces = workload.planned_replay_traces.clone();
    plan.recorded_replay_provenance = recorded_replay_provenance;
    if is_loop {
        plan.authored_phase_indices = vec![None, Some(0)];
    }
    Ok(plan)
}

/// Apply a Hermès/EXO request-only replay's run policy to its per-call graph
/// traces and return the phases the graph runtime executes.
///
/// The replay fails fast and runs one profiling phase. A `sessions` budget
/// counts recorded traces, so it selects whole recorded traces here and is
/// cleared from the executed phase (the graph runtime would otherwise count
/// per-call traces). Under a concurrency ramp, the first `concurrency` calls
/// in canonical order — the graph admission order of these single-call
/// traces — are reported as ramp samples and the next one as the boundary
/// sample, all in the warmup metric phase.
pub fn prepare_request_only_replay(
    bundle: &mut aiperf_core::model::graph::input::GraphInputBundle,
    workload: &GraphWorkloadConfigV2,
) -> Result<Vec<PhaseSpec>> {
    let phases = request_only_executed_phases(workload)?;
    let [phase] = workload.phases.as_slice() else {
        bail!("request-only replay requires exactly one profiling phase");
    };
    let common = phase.common();
    if let Some(sessions) = common.sessions {
        let sessions = sessions.count().unwrap_or(bundle.programs.len() as u64);
        crate::input::graph_input::limit_request_replay_sessions(bundle, sessions);
    }
    ensure!(
        !bundle.programs.is_empty(),
        "request-only replay owns no recorded calls after its sessions budget"
    );
    if let PhaseSpec::Concurrency { concurrency, .. } = phase
        && common.concurrency_ramp.is_some()
    {
        for (ordinal, program) in bundle.programs.iter_mut().enumerate() {
            let exclusion = match ordinal.cmp(concurrency) {
                std::cmp::Ordering::Less => "ramp",
                std::cmp::Ordering::Equal => "boundary",
                std::cmp::Ordering::Greater => break,
            };
            for node in Arc::make_mut(&mut program.profiling.graph.nodes).values_mut() {
                if let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(llm) = node {
                    llm.metadata.insert(
                        aiperf_core::model::graph::input::REQUEST_REPLAY_EXCLUSION_METADATA.into(),
                        Value::from(exclusion),
                    );
                }
            }
        }
    }
    Ok(phases)
}

/// Validate a request-only replay's run policy and return the phases the graph
/// runtime executes: the authored profiling phase with its `sessions` budget
/// cleared, because the graph runtime would count per-call traces rather than
/// recorded traces. The budget itself is applied to the bundle at lowering
/// and is part of a restored archive's bundle.
pub fn request_only_executed_phases(workload: &GraphWorkloadConfigV2) -> Result<Vec<PhaseSpec>> {
    ensure!(
        workload.failure_policy != Some(aiperf_core::config::failure::OnFailure::Continue),
        "request-only replay fails fast on the first failed call and does not support failure_policy=continue"
    );
    let [phase] = workload.phases.as_slice() else {
        bail!("request-only replay requires exactly one profiling phase");
    };
    let common = phase.common();
    ensure!(
        !common.is_warmup() && !common.exclude_from_results,
        "request-only replay requires a profiling phase"
    );
    let mut phases = workload.phases.clone();
    phases[0].common_mut().sessions = None;
    Ok(phases)
}

pub fn graph_input_execution_policy(
    workload: &GraphWorkloadConfigV2,
    endpoint_requires_raw_token_ids: bool,
    expected_recorded_corpus_digest: Option<crate::graph::recorded_agent::RecordedCorpusDigest>,
) -> Result<GraphInputExecutionPolicy> {
    Ok(GraphInputExecutionPolicy {
        endpoint_requires_raw_token_ids,
        expected_recorded_corpus_digest,
        suppress_preparation_timing: false,
        recorded_agent_default: workload.recorded_agent_default,
        source_paced_concurrency: source_paced_concurrency(&workload.phases)?,
        has_warmup_phase: workload
            .phases
            .iter()
            .any(|phase| phase.common().is_warmup()),
    })
}

/// The stream-count override the `source_paced` phases author, if any.
///
/// A generated_agent run plans one tree set that its warmup and profiling
/// phases share, and a warmup root keeps its profiling stream slot, so every
/// phase that authors an override must author the same one.
pub fn source_paced_concurrency(phases: &[PhaseSpec]) -> Result<Option<usize>> {
    let mut selected: Option<usize> = None;
    for phase in phases {
        if let PhaseSpec::SourcePaced {
            concurrency: Some(concurrency),
            ..
        } = phase
        {
            ensure!(
                selected.is_none_or(|selected| selected == *concurrency),
                "source_paced phases author different concurrency overrides ({} and \
                 {concurrency}); a generated_agent run plans one stream set its phases share",
                selected.unwrap_or_default()
            );
            selected = Some(*concurrency);
        }
    }
    Ok(selected)
}

pub fn collapse_graph_bundle_phase_start_offsets(
    bundle: &mut aiperf_core::model::graph::input::GraphInputBundle,
) {
    for program in &mut bundle.programs {
        program.profiling.graph =
            crate::graph::scheduler::collapse_leading_start_offsets(&program.profiling.graph);
        program.profiling.arrival_offset_ns = Some(0);
        if let Some(warmup) = &mut program.warmup {
            warmup.graph = crate::graph::scheduler::collapse_leading_start_offsets(&warmup.graph);
            warmup.arrival_offset_ns = Some(0);
        }
    }
    if let Some(windows) = &mut bundle.concurrent_windows {
        for window in windows {
            window.partial_graph =
                crate::graph::scheduler::collapse_leading_start_offsets(&window.partial_graph);
        }
    }
}

/// Reject malformed recorded-replay bundles before scenario admission.
///
/// Fixture comparisons intentionally remain in
/// [`apply_recorded_agent_scenario_locks`], whose `unsafe_override` contract
/// can admit those violations as non-comparable. This preflight therefore
/// verifies only that the loaded corpus has the metadata needed to construct
/// the scenario's real task-order and digest inputs.
pub fn validate_recorded_agent_default_bundle_structure(
    bundle: &aiperf_core::model::graph::input::GraphInputBundle,
) -> Result<()> {
    ensure!(
        !bundle.programs.is_empty(),
        "recorded-agent-default requires at least one recorded replay program"
    );
    for program in &bundle.programs {
        ensure!(
            program.replay.is_some(),
            "recorded-agent-default requires recorded replay metadata"
        );
    }
    Ok(())
}

/// Project the session-admission envelope, not its initial pool size or an
/// observed sample. Concurrency ramps start at one but can reach their target;
/// adaptive concurrency replaces that target with its resolved upper bound.
/// Rate and prefill controls do not bound whole trace sessions. Every executed
/// phase matters, including excluded/warmup phases and later profiling phases.
/// An uncapped phase stays uncapped rather than acquiring a made-up ceiling.
fn recorded_agent_active_trace_limit(phases: &[PhaseSpec]) -> Result<Option<usize>> {
    use aiperf_core::protocol::protocol_dto::AdaptiveControlVariableSpec;

    let mut maximum = Some(0);
    for phase in phases {
        let limit = match phase.common().adaptive_scale.as_ref() {
            Some(adaptive)
                if matches!(
                    adaptive.control_variable,
                    AdaptiveControlVariableSpec::Concurrency
                ) =>
            {
                Some(crate::phase_decision::ramp::integer_adaptive_bound(
                    adaptive.maximum_as_f64().map_err(anyhow::Error::msg)?,
                    "recorded-agent concurrency maximum",
                )?)
            }
            _ => phase.concurrency(),
        };
        maximum = maximum
            .zip(limit)
            .map(|(previous, limit)| previous.max(limit));
    }
    Ok(maximum)
}

/// Apply the complete registry-owned recorded-agent scenario policy to the
/// actual graph input that canonical lowering admitted.
///
/// This deliberately runs after structural corpus admission: the generic
/// scenario evaluator receives identities and recording digests extracted from
/// the loaded corpus, rather than fixture-seeded placeholders.
/// The optional manifest digest is supplied only by the recorded-agent adapter
/// that read it, so arbitrary external graph formats never gain a filename- or
/// path-based recorded-agent classification.
pub fn validate_recorded_agent_default_runtime_locks(
    run: &BenchmarkRun,
    workload: &GraphWorkloadConfigV2,
    prepared: &crate::input::graph_input::PreparedRunnerGraphInput,
) -> Result<RecordedReplayProvenanceFacts> {
    use crate::agentx::scenario::{
        RecordedAgentScenarioInputs, apply_recorded_agent_scenario_locks,
    };
    use aiperf_core::config::model::dataset::Dataset;
    use aiperf_core::config::model::transport::Transport;

    let fixture = crate::graph::recorded_agent::CanonicalReplayFixture::load()
        .map_err(|error| anyhow!("loading canonical recorded-agent fixture: {error}"))?;
    let task_order = prepared
        .bundle
        .programs
        .iter()
        .map(|program| {
            program
                .replay
                .as_ref()
                .map(|replay| replay.identity.clone())
                .ok_or_else(|| anyhow!("recorded-agent-default requires recorded replay metadata"))
        })
        .collect::<Result<Vec<_>>>()?;
    let recording_digests = prepared
        .bundle
        .programs
        .iter()
        .map(|program| {
            let replay = program.replay.as_ref().ok_or_else(|| {
                anyhow!("recorded-agent-default requires recorded replay metadata")
            })?;
            Ok((
                format!("{}:{}", replay.identity.adapter, replay.identity.task_id),
                replay.source_digest.clone(),
            ))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    let graph = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(|dataset| match dataset {
            Dataset::File(dataset) => dataset.graph.as_ref(),
            Dataset::Synthetic(_) | Dataset::Public(_) | Dataset::AgentTasks(_) => None,
        });
    let endpoint = run.cfg.endpoint.as_ref();
    let virtual_clock = run
        .cfg
        .transport
        .as_ref()
        .is_some_and(|transport| match transport {
            Transport::DryRun(_) => true,
            Transport::Http
            | Transport::SageMaker
            | Transport::Grpc
            | Transport::Websocket(_)
            | Transport::Plugin { .. } => false,
        });
    let mut inputs = RecordedAgentScenarioInputs::canonical(&fixture);
    inputs.dataset_format = prepared.bundle.metadata.format.clone();
    inputs.manifest_digest = prepared
        .recorded_agent_manifest_digest
        .clone()
        .unwrap_or_default();
    inputs.recording_digests = recording_digests.clone();
    inputs.task_order = task_order;
    inputs.virtual_clock = virtual_clock;
    inputs.workers = u32::try_from(workload.worker_count).unwrap_or(u32::MAX);
    inputs.worker_groups = run
        .cfg
        .runtime
        .as_ref()
        .map_or(1, |runtime| runtime.worker_groups);
    inputs.allow_wrap = prepared.allow_dataset_wrap;
    inputs.shuffle = !matches!(
        prepared.t_star_window.sampling_strategy,
        crate::graph::tstar::GraphSamplingStrategy::Sequential
    );
    inputs.active_traces = recorded_agent_active_trace_limit(&workload.phases)?;
    inputs.streaming = endpoint.is_some_and(|endpoint| endpoint.streaming);
    inputs.use_server_token_count =
        endpoint.is_some_and(|endpoint| endpoint.use_server_token_count);
    inputs.input_truncation = false;
    inputs.sketch_metrics = run
        .cfg
        .metrics
        .as_ref()
        .and_then(|metrics| metrics.sketch)
        .unwrap_or(false);
    // Recorded replay owns its checkpoint namespace with a first-message
    // prefix, independently from the generic graph-input cache-bust marker.
    inputs.cache_isolation_mode = "first_message_prefix".to_string();
    inputs.execute_tools = graph.is_some_and(|graph| graph.execute_tools);
    inputs.pinch_image = graph
        .and_then(|graph| graph.pinch_image.clone())
        .unwrap_or_default();
    inputs.warmup = graph.is_some_and(|graph| graph.emit_warmup);
    inputs.hardware_description = run
        .cfg
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.hardware.clone());
    inputs.resume = graph.is_some_and(|graph| graph.resume);
    // Completeness is a terminal result property. Admission proves that this
    // run starts from the whole canonical manifest; execution still records
    // per-task completion independently in its replay artifacts.
    inputs.complete = true;
    inputs.unsafe_override = run.cfg.unsafe_override;
    if !inputs.unsafe_override {
        let has_canonical_task_order = inputs.task_order.iter().eq(fixture
            .manifest
            .tasks
            .iter()
            .map(|task| &task.identity));
        ensure!(
            inputs.recording_digests == fixture.digest_index.recordings && has_canonical_task_order,
            "recorded-agent-default requires the canonical manifest task order and recording digests"
        );
    }
    let outcome =
        apply_recorded_agent_scenario_locks(&inputs, &fixture).map_err(anyhow::Error::from)?;
    let request_profile_digests = prepared
        .bundle
        .programs
        .iter()
        .map(|program| {
            let replay = program.replay.as_ref().ok_or_else(|| {
                anyhow!("recorded-agent-default requires recorded replay metadata")
            })?;
            let digest = blake3::hash(
                serde_json::to_vec(&program.profiling)
                    .map_err(|error| anyhow!("serializing replay request profile: {error}"))?
                    .as_slice(),
            )
            .to_hex()
            .to_string();
            Ok((
                format!("{}:{}", replay.identity.adapter, replay.identity.task_id),
                digest,
            ))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    let environment_digests = prepared
        .bundle
        .programs
        .iter()
        .map(|program| {
            let replay = program.replay.as_ref().ok_or_else(|| {
                anyhow!("recorded-agent-default requires recorded replay metadata")
            })?;
            let digest = blake3::hash(
                serde_json::to_string(&program.environment)
                    .map_err(|error| anyhow!("serializing replay environment identity: {error}"))?
                    .as_bytes(),
            )
            .to_hex()
            .to_string();
            Ok((
                format!("{}:{}", replay.identity.adapter, replay.identity.task_id),
                digest,
            ))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    Ok(RecordedReplayProvenanceFacts {
        manifest_digest: prepared
            .recorded_agent_manifest_digest
            .clone()
            .unwrap_or_default(),
        recording_digests,
        request_profile_digests,
        environment_digests,
        hardware_description: inputs.hardware_description,
        submission_valid: outcome.submission_valid == Some(true),
        debug_overrides: outcome.submission_invalid_reasons,
    })
}

/// Recover the authored accelerated cache-warmup duration
/// (`--agentic-cache-warmup-duration`) from a trajectory WEKA run's authored phases.
///
/// The CLI stamps the flag onto a phase's `agentic_cache_warmup_duration`; the
/// trajectory path synthesizes its own WARMUP phase and replaces the authored ones,
/// so the value is recovered here (first authored phase carrying it) and threaded
/// onto the synthesized warmup phase. Returns `None` when unset.
pub fn warmup_agentic_cache_duration(phases: &[PhaseSpec]) -> Option<f64> {
    phases
        .iter()
        .find_map(|phase| phase.common().agentic_cache_warmup_duration)
}

/// Resolve synthesized agentic-warmup grace from the profiling phase common.
///
/// `None` leaves the phase on the warmup default (infinite grace).
pub fn resolve_agentic_warmup_grace(
    profiling: &aiperf_core::protocol::protocol_dto::PhaseCommonSpec,
) -> Option<f64> {
    aiperf_core::config::model::phase::resolve_agentic_warmup_grace(
        profiling.agentic_warmup_grace_period,
        profiling.agentic_cache_warmup_duration,
        profiling.grace_period,
    )
}

/// Read the materialized trajectory-start window the AgentX trajectory arm
/// replays with, and range-check it with
/// [`aiperf_core::protocol::validate_trajectory_start_window`].
///
/// The materializer owns the authored → scenario-lock → documented-default
/// resolution (`BasePhaseConfig.trajectory_start_*_ratio` via
/// `_apply_trajectory_ratios`), so the canonical wire always carries the
/// concrete pair; the direct
/// `--execute-v2` boundary requires it non-null, and this range check is the
/// out-of-range gate before `timestamped_t_star_ms`.
pub fn materialized_trajectory_window(
    cfg: &aiperf_core::config::model::config::BenchmarkConfig,
) -> anyhow::Result<(f64, f64)> {
    aiperf_core::protocol::validate_trajectory_start_window(
        ("trajectory_start_min_ratio", cfg.trajectory_start_min_ratio),
        ("trajectory_start_max_ratio", cfg.trajectory_start_max_ratio),
    )
    .map_err(anyhow::Error::msg)?;
    let (Some(min), Some(max)) = (
        cfg.trajectory_start_min_ratio,
        cfg.trajectory_start_max_ratio,
    ) else {
        return Err(anyhow::anyhow!(
            "run.cfg.trajectory_start_min_ratio and run.cfg.trajectory_start_max_ratio must be materialized"
        ));
    };
    Ok((min, max))
}

/// Lower an AgentX trajectory weka run into a scheduled `CanonicalWorkloadPlan` driven by the
/// `agentic_replay` timing mode. Reconstructs the WEKA trajectories with the
/// byte-exact AgentX loader, composes them into a verbatim-replay linear dataset,
/// translates the phases to `agentic_replay`, and reuses the shared scheduled
/// execution (`prepare_native_operation`) for transport/metrics/records/report.
pub fn collect_legacy_reconstruction_results<TraceIds, Results, T, TraceId, Error>(
    trace_ids: TraceIds,
    results: Results,
) -> Result<Vec<T>>
where
    TraceIds: IntoIterator<Item = TraceId>,
    Results: IntoIterator<Item = std::result::Result<Vec<T>, Error>>,
    TraceId: fmt::Display,
    Error: fmt::Display,
{
    let mut trace_ids = trace_ids.into_iter();
    let mut conversations = Vec::new();
    for result in results {
        let trace_id = trace_ids.next().ok_or_else(|| {
            anyhow!("trajectory WEKA reconstruction returned more results than traces")
        })?;
        match result {
            Ok(reconstructed) => conversations.extend(reconstructed),
            Err(error) => {
                return Err(anyhow!(
                    "trajectory WEKA reconstruction failed for trace {trace_id}: {error}"
                ));
            }
        }
    }
    ensure!(
        trace_ids.next().is_none(),
        "trajectory WEKA reconstruction returned fewer results than traces"
    );
    Ok(conversations)
}

#[derive(Debug)]
pub enum LegacyWekaSource {
    File {
        path: Option<PathBuf>,
        records: Option<Box<RawValue>>,
        entries: Option<usize>,
        basis: Option<WekaNestedTimestampBasis>,
    },
    HuggingFace {
        name: String,
        subset: Option<String>,
        split: String,
        revision: Option<String>,
        entries: Option<usize>,
        basis: Option<WekaNestedTimestampBasis>,
    },
}

/// Parse the authored `weka_nested_timestamp_basis` spelling into the shared
/// policy enum, failing closed on any other value.
pub fn parse_legacy_weka_basis(value: Option<&str>) -> Result<Option<WekaNestedTimestampBasis>> {
    value
        .map(|value| {
            WekaNestedTimestampBasis::parse(value).map_err(|error| anyhow!(error.to_string()))
        })
        .transpose()
        .context("invalid weka_nested_timestamp_basis on trajectory WEKA dataset descriptor")
}

#[derive(Deserialize)]
pub struct LegacyWekaRawRecords {
    #[serde(default)]
    records: Option<Box<RawValue>>,
}

pub fn legacy_weka_raw_records(descriptor: &RawValue) -> Result<Option<Box<RawValue>>> {
    serde_json::from_str::<LegacyWekaRawRecords>(descriptor.get())
        .map(|value| value.records)
        .context("decoding raw trajectory WEKA records")
}

pub fn legacy_weka_source(raw: &RawValue) -> Result<(LegacyWekaSource, Option<String>)> {
    legacy_weka_source_from_parts(raw, None)
}

fn legacy_weka_source_from_parts(
    raw: &RawValue,
    localized: Option<&Value>,
) -> Result<(LegacyWekaSource, Option<String>)> {
    // The exact records text is probed from the raw descriptor; the `Value`
    // view below is metadata-only and would round wide integer lexemes.
    let raw_records = legacy_weka_raw_records(raw)?;
    let mut descriptor = match localized {
        Some(descriptor) => descriptor.clone(),
        None => serde_json::from_str(raw.get())
            .context("decoding trajectory WEKA dataset descriptor")?,
    };
    let source_type = descriptor
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("trajectory WEKA dataset descriptor requires a source type"))?;
    descriptor
        .as_object_mut()
        .ok_or_else(|| anyhow!("trajectory WEKA dataset descriptor must be an object"))?
        .remove("type");
    match source_type.as_str() {
        "file" => {
            let mut file: FileDatasetSpec = serde_json::from_value(descriptor)
                .context("decoding local trajectory WEKA dataset descriptor")?;
            // Presence/exclusivity comes from the typed decode; the exact
            // authored text comes from the raw probe (never a re-encoded
            // `Value`, which would round wide identifiers).
            file.records = raw_records;
            ensure!(
                file.format == "weka_trace",
                "trajectory WEKA file source requires dataset.format=\"weka_trace\""
            );
            ensure!(
                file.path.is_some() ^ file.records.is_some(),
                "trajectory WEKA file source requires exactly one of path or records"
            );
            ensure!(
                file.entries != Some(0),
                "trajectory WEKA file source entries must be positive when configured"
            );
            ensure!(
                file.sampling.eq_ignore_ascii_case("sequential"),
                "trajectory WEKA file source requires sequential selection"
            );
            ensure!(
                file.path.as_ref().is_none_or(|path| path.is_absolute()),
                "trajectory WEKA file source path must be absolute"
            );
            let basis = parse_legacy_weka_basis(file.weka_nested_timestamp_basis.as_deref())?;
            let prompt_corpus = file.prompts.and_then(|prompts| prompts.corpus);
            Ok((
                LegacyWekaSource::File {
                    path: file.path,
                    records: file.records,
                    entries: file.entries,
                    basis,
                },
                prompt_corpus,
            ))
        }
        "public" => {
            let public: PublicDatasetSpec = serde_json::from_value(descriptor)
                .context("decoding public trajectory WEKA dataset descriptor")?;
            ensure!(
                public.format == "weka_trace",
                "trajectory WEKA public source requires dataset.format=\"weka_trace\""
            );
            ensure!(
                public.entries != Some(0),
                "trajectory WEKA public source entries must be positive when configured"
            );
            ensure!(
                public.sampling.eq_ignore_ascii_case("sequential"),
                "trajectory WEKA public source requires sequential selection"
            );
            let entries = crate::input::dataset_builders::explicit_public_dataset_entries(&public);
            let PublicDatasetSourceSpec::HuggingFace {
                dataset,
                subset,
                split,
                revision,
            } = public.source
            else {
                anyhow::bail!("trajectory WEKA requires a hugging_face public dataset source");
            };
            let basis = parse_legacy_weka_basis(public.weka_nested_timestamp_basis.as_deref())?;
            let prompt_corpus = public.prompts.and_then(|prompts| prompts.corpus);
            Ok((
                LegacyWekaSource::HuggingFace {
                    name: dataset,
                    subset: (subset != "default").then_some(subset),
                    split,
                    revision,
                    entries,
                    basis,
                },
                prompt_corpus,
            ))
        }
        other => {
            anyhow::bail!("trajectory WEKA requires a file or public dataset source, got {other:?}")
        }
    }
}

/// Resolve the weka agentic-replay content corpus and its hash-id RNG base
/// seed from the authored `prompts.corpus` selection.
///
/// Matches Python `resolve_prompt_generator(corpus, default_corpus="coding")` (pinned ai-dynamo/aiperf @ 62510dc2b):
/// an absent selection uses the coding corpus. The hash-id RNG base-seed
/// namespace follows the selected corpus (coding and sonnet alike)
/// because per-hash-id block draws are seeded from it. The oracle rejects an
/// unknown corpus name at config validation,
/// so one reaching this boundary fails closed with the same spelling as the
/// synthetic-prompt path. `random` carries no tokenized corpus in the oracle
/// (it leaves `_tokenized_corpus` unset, and the weka loader's
/// `randrange(0)` then raises), so it fails closed here at lowering instead.
pub fn legacy_weka_corpus(
    selection: Option<&str>,
    tokenizer: &dyn aiperf_core::model::exchange::TextTokenizer,
    root_seed: u64,
) -> Result<(Vec<u32>, u64)> {
    use aiperf_core::rng::compat::python_random::PythonRandomGenerator;

    match selection {
        None | Some("coding") => Ok((
            crate::dataset::synthesis::coding::build_coding_corpus(tokenizer, root_seed)
                .map_err(|error| anyhow!(error.to_string()))?,
            PythonRandomGenerator::derive_child_seed(
                root_seed,
                aiperf_core::rng::namespace::DATASET_CODING_CONTENT_CORPUS,
            ),
        )),
        Some("sonnet") => Ok((
            crate::dataset::synthesis::corpus::tokenize_sonnet_corpus(tokenizer)
                .map_err(|error| anyhow!(error.to_string()))?,
            PythonRandomGenerator::derive_child_seed(
                root_seed,
                aiperf_core::rng::namespace::DATASET_PROMPT_CORPUS,
            ),
        )),
        Some("random") => bail!(
            "prompt corpus \"random\" is unsupported on weka agentic replay: \
             the random corpus carries no tokenized content for hash-id block synthesis"
        ),
        Some(other) => {
            bail!("unknown prompt corpus {other:?}; expected sonnet, coding, or random")
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
pub static LEGACY_SOURCE_LOADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub async fn load_local_legacy_weka_traces(
    path: Option<PathBuf>,
    records: Option<Box<RawValue>>,
    entries: Option<usize>,
    max_context_length: Option<i64>,
    max_osl: Option<i64>,
    nested_timestamp_basis: Option<WekaNestedTimestampBasis>,
) -> Result<Vec<(String, crate::agentx::trace::WekaTrace)>> {
    #[cfg(any(test, feature = "test-util"))]
    LEGACY_SOURCE_LOADS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let (documents, source_name) = match (path, records) {
        (Some(path), None) => {
            let source_name = path.display().to_string();
            let load = crate::dataset::LoadConfig::new(crate::dataset::DatasetSource::Path(path));
            let documents = crate::graph::recorded_trace::source::load_weka_documents(&load)
                .await
                .map_err(|error| anyhow!(error.to_string()))
                .context("loading local trajectory WEKA source")?;
            (
                documents
                    .into_iter()
                    .map(|document| document.raw)
                    .collect::<Vec<_>>(),
                source_name,
            )
        }
        (None, Some(records)) => {
            let documents = match serde_json::from_str::<Vec<Box<RawValue>>>(records.get()) {
                Ok(documents) => documents,
                Err(_) => vec![records],
            };
            (documents, "inline trajectory WEKA records".to_string())
        }
        _ => bail!("a trajectory WEKA dataset requires exactly one of path or records"),
    };
    let (traces, _) = crate::agentx::loader::load_weka_traces_from_documents(
        documents,
        &source_name,
        entries,
        max_context_length,
        max_osl,
        nested_timestamp_basis,
    )
    .map_err(|error| anyhow!(error))?;
    Ok(traces)
}

#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct LegacyWekaReplayOptions {
    pub inter_turn_delay_cap_seconds: Option<f64>,
    #[serde(default)]
    pub use_think_time_only: bool,
    pub max_conversations: Option<usize>,
    // Admission only: reconstruction and provenance resolve the effective value
    // from the typed dataset through weka_tool_shaped_messages_enabled, including
    // the environment fallback. A loader default must not override that owner.
    #[serde(default, rename = "tool_shaped_messages")]
    _tool_shaped_messages: bool,
    // Admission-only, just like tool shaping; effective defaults/precedence
    // belong to the shared resolver, not these deserialization placeholders.
    #[serde(default, rename = "fork_parent_messages")]
    _fork_parent_messages: bool,
    #[serde(default, rename = "allow_dataset_wrap")]
    _allow_dataset_wrap: Option<bool>,
}

pub fn legacy_weka_replay_options(dataset: &Value) -> Result<LegacyWekaReplayOptions> {
    ensure!(
        dataset
            .get("options")
            .and_then(|options| options.get("fork_parent_messages"))
            .is_none_or(Value::is_boolean),
        "options.fork_parent_messages must be a boolean (true or false)"
    );
    ensure!(
        dataset
            .get("options")
            .and_then(|options| options.get("tool_shaped_messages"))
            .is_none_or(Value::is_boolean),
        "options.tool_shaped_messages must be a boolean (true or false)"
    );
    ensure!(
        dataset.get("type").and_then(Value::as_str) != Some("file")
            || dataset
                .get("options")
                .and_then(|value| value.get("max_conversations"))
                .is_none(),
        "file WEKA datasets do not support options.max_conversations; use entries instead"
    );
    let options: LegacyWekaReplayOptions = serde_json::from_value(
        dataset
            .get("options")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({})),
    )
    .context("invalid WEKA loader options")?;
    ensure!(
        options
            .inter_turn_delay_cap_seconds
            .is_none_or(|cap| cap.is_finite() && cap >= 0.0),
        "--inter-turn-delay-cap-seconds (inter_turn_delay_cap_seconds) value {:?} is outside the finite non-negative range [0, f64::MAX]",
        options.inter_turn_delay_cap_seconds
    );
    ensure!(
        options.max_conversations != Some(0)
            && !dataset
                .get("options")
                .and_then(|value| value.get("max_conversations"))
                .is_some_and(Value::is_null),
        "max_conversations must be positive"
    );
    Ok(options)
}

/// Refuse or disclose a trajectory WEKA `synthesis.dataset_sampling_strategy`.
///
/// The AgentX trajectory engine replays sequentially and never consumes
/// `synthesis.dataset_sampling_strategy`: `FileDatasetSpec.synthesis` decodes
/// the field, but this path reads only `idle_gap_cap_seconds`,
/// `use_think_time_only`, `cache_bust_target`, `max_osl`, and
/// `max_context_length` from it. Without this guard a config-authored strategy
/// on `format: weka_trace` with the default engine was accepted and silently
/// ignored, so this guard refuses or discloses the control instead.
///
/// An unknown spelling is refused with the same named error the recorded-graph
/// doors raise (`GraphSamplingStrategy::parse`); a known non-sequential strategy
/// is disclosed as an accepted-but-ignored control through the same
/// `recorded_replay_control_ignored` warning the graph doors emit, instead of
/// being dropped silently. The CLI-flag path is already refused earlier by the
/// `sampling == sequential` guard in `legacy_weka_source`, so this runs only
/// after that guard and leaves that path's behavior unchanged.
pub fn legacy_weka_sampling_strategy(
    dataset: &Value,
) -> Result<crate::graph::tstar::GraphSamplingStrategy> {
    let strategy = crate::graph::tstar::GraphSamplingStrategy::parse(
        dataset
            .get("synthesis")
            .and_then(|synthesis| synthesis.get("dataset_sampling_strategy"))
            .and_then(Value::as_str),
    )?;
    if strategy != crate::graph::tstar::GraphSamplingStrategy::Sequential {
        tracing::warn!(
            code = "recorded_replay_control_ignored",
            format = "weka_trace",
            control = "synthesis.dataset_sampling_strategy",
            "recorded replay control has no effect: the trajectory replay engine replays \
             sequentially; dataset_sampling_strategy {} is not applied",
            strategy.as_wire_str()
        );
    }
    Ok(strategy)
}

/// The composed agentic sequence shares one lane plan and one
/// recycle policy, so every applicable (non-warmup) phase must agree on
/// `finite_replay`. A run-level opt-in applies to every phase; warmup phases
/// never participate in the agreement because the synthesized barrier carries
/// `finite_replay = false`, but it still runs. Finite replay with either
/// accelerated-warmup knob is refused below.
pub fn agentic_finite_replay_agreement(
    phases: &[PhaseSpec],
    run_level_finite: bool,
) -> Result<bool> {
    let mut agreed: Option<bool> = None;
    for phase in phases.iter().filter(|phase| !phase.common().is_warmup()) {
        let finite = run_level_finite
            || matches!(
                phase,
                PhaseSpec::AgenticReplay {
                    finite_replay: true,
                    ..
                }
            );
        if let Some(existing) = agreed {
            ensure!(
                existing == finite,
                "agentic_replay phases disagree on finite_replay; every applicable \
                 phase must agree because they share one lane plan and recycle policy"
            );
        } else {
            agreed = Some(finite);
        }
    }
    if agreed == Some(true) || run_level_finite {
        for phase in phases {
            ensure!(
                phase.common().agentic_cache_warmup_duration.is_none()
                    && phase.common().warmup_requests_per_lane.is_none(),
                "agentic_replay finite_replay cannot be combined with accelerated cache \
                 warmup (agentic_cache_warmup_duration / warmup_requests_per_lane); \
                 finite replay requires the standard warmup or none"
            );
        }
    }
    Ok(agreed.unwrap_or(run_level_finite))
}

/// Build the trajectory WEKA reconstruction options for `run`.
///
/// The tool-shaping control is resolved here, by the same owner that reports
/// it in AgentX provenance, so the emitted message shape and the artifact
/// cannot disagree. `MainReconstructOptions::default()` leaves shaping off.
pub fn legacy_reconstruct_options(
    run: &BenchmarkRun,
    idle_gap_cap_seconds: Option<f64>,
    think_time_only: bool,
    delay_cap_seconds: Option<f64>,
    max_osl: Option<i64>,
) -> Result<crate::agentx::loader::MainReconstructOptions> {
    let tool_shaped_messages =
        aiperf_core::config::model::dataset::weka_tool_shaped_messages_enabled(
            run.cfg
                .datasets
                .as_deref()
                .and_then(|datasets| datasets.first()),
        )
        .map_err(|error| anyhow!("{error}"))?;
    let fork_parent_messages =
        aiperf_core::config::model::dataset::weka_fork_parent_messages_enabled(
            run.cfg
                .datasets
                .as_deref()
                .and_then(|datasets| datasets.first()),
        )
        .map_err(|error| anyhow!("{error}"))?;
    Ok(crate::agentx::loader::MainReconstructOptions {
        ignore_delays: run.cfg.ignore_trace_delays,
        idle_gap_cap_seconds,
        think_time_only,
        delay_cap_seconds,
        max_osl,
        tool_shaped_messages,
        fork_parent_messages,
    })
}

/// Lower a hosted trajectory-engine run through exactly the live lowerer the
/// run selects: the `dag_jsonl` agentic lowering (including an AgentPerf v2
/// loop's lane placement and [`crate::scheduling::agentic_tree::AgenticLanePlan::loop_layout`])
/// for a `dag_jsonl` source, the WEKA AgentX lowering otherwise.
///
/// The returned tokenizer is the one the lowerer used. This entry point adds no
/// scheduling policy: hosted and live lowering must remain behavior-identical,
/// including synthesized phases, lane selection, loop layout, handoff and
/// refusals.
pub fn lower_hosted_trajectory(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<(
    CanonicalWorkloadPlan,
    Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
)> {
    if dag_agentic::wants_dag_agentic(run, workload)? {
        return dag_agentic::lower_dag_agentic_with_diagnostics(
            run,
            context,
            workload,
            tokenizers,
            PreparationDiagnostics::TimeFree,
        );
    }
    lower_legacy_agentic_with_tokenizer_and_diagnostics(
        run,
        context,
        workload,
        tokenizers,
        PreparationDiagnostics::TimeFree,
    )
}

pub fn lower_legacy_agentic<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    lower_legacy_agentic_with_tokenizer(run, context, workload, tokenizers).map(|(plan, _)| plan)
}

/// Lower trajectory agentic input with native preparation diagnostics.
pub fn lower_legacy_agentic_with_tokenizer<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
) -> Result<(
    CanonicalWorkloadPlan<A, N>,
    Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
)> {
    lower_legacy_agentic_with_tokenizer_and_diagnostics(
        run,
        context,
        workload,
        tokenizers,
        PreparationDiagnostics::Native,
    )
}

/// [`lower_legacy_agentic`] plus the tokenizer it loaded, so a controller that
/// keeps the lowering for its agentic driver does not load it a second time.
pub fn lower_legacy_agentic_with_tokenizer_and_diagnostics<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizers: &dyn OnlineTokenizerSourceResolver,
    diagnostics: PreparationDiagnostics,
) -> Result<(
    CanonicalWorkloadPlan<A, N>,
    Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
)> {
    use crate::agentx::config::WekaConfig;
    use crate::agentx::hf_dataset::{HfDatasetRef, load_hf_weka_traces};

    // Defense-in-depth, fail-closed: agentic_replay's join gating and cross-lane
    // alignment live in one driver, so the run needs centralized dispatch. A
    // multi-worker-group run is supported: distributed admission refuses every
    // other dispatch mode with this same wording, then the controller runs this
    // lowering to drive the driver and every worker group runs it to rebuild
    // the nodes it is handed (`ControllerOwnedAgentic` routing). This check
    // still rejects a different dispatch mode rather than trusting either
    // earlier guard.
    ensure!(
        dispatch_for_run(run) == aiperf_core::config::model::DispatchMode::Centralized,
        "agentic_replay requires centralized dispatch (runtime.dispatch = centralized)"
    );
    // Fail closed on a recorded fixed schedule instead of silently rewriting it
    // to agentic lanes: the trajectory engine's lane scheduling cannot reproduce
    // per-request recorded timestamps. A protocol-v2 producer can author this
    // phase kind directly, bypassing the CLI's promotion probe.
    ensure!(
        !workload
            .phases
            .iter()
            .any(|phase| matches!(phase, PhaseSpec::FixedSchedule { .. })),
        "the trajectory replay engine cannot honor an authored fixed_schedule phase; its agentic lane \
         scheduling would silently replay the recorded schedule as lanes. Pass \
         --no-fixed-schedule or use a timing mode the trajectory replay engine supports"
    );
    let tokenizer = lower_workload_tokenizer(
        run,
        context.endpoints(),
        context.endpoint_profiles_slice(),
        &workload.tokenizer,
        tokenizers,
    )?;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        context.announce_configuration();
        // Announce the default trajectory engine: its execution model and load
        // phases differ from the explicitly selected graph engine.
        tracing::info!(
            engine = "trajectory",
            "replay engine: trajectory (author replay_engine: graph to select the graph engine)"
        );
    }
    // The publisher owns the recorder so preparation and dataset-load spans
    // share one timeline, including partial measurements when preparation fails.
    let mut publisher = DatasetLoadTimingPublisher::for_diagnostics(run, diagnostics);
    // Record a dataset-load envelope and its sub-phases. `timing_collected`
    // requires a span outside `NON_DATASET_PHASES`; resident binding stays
    // outside the envelope because it is preparation, not the load.
    let load_timing = publisher.recorder();
    use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoaded;
    use aiperf_core::model::report::oracle_log::tokenizer::TokenizerLoading;
    if matches!(diagnostics, PreparationDiagnostics::Native) {
        aiperf_core::oracle_log!(TokenizerLoading);
    }
    let tokenizer_load_anchor = diagnostics.capture(aiperf_core::clock::RealClockAnchor::now);
    let tokenizer_impl = {
        let _tokenizer_load = publisher
            .recorder()
            .map(|timing| timing.span("tokenizer_load"));
        match diagnostics {
            PreparationDiagnostics::Native => context.load_spec_tokenizer(&tokenizer)?,
            PreparationDiagnostics::TimeFree => load_spec_tokenizer_unmeasured(&tokenizer)?,
        }
    };
    if let Some(anchor) = tokenizer_load_anchor {
        aiperf_core::oracle_log!(TokenizerLoaded {
            seconds: anchor.now_ns().max(0) as f64 / 1_000_000_000.0,
        });
    }

    let authored_dataset: Value = serde_json::from_str(workload.dataset.get())
        .context("decoding trajectory WEKA dataset descriptor")?;
    let replay_options = legacy_weka_replay_options(&authored_dataset)?;
    // Validate source-level policies before any remote acquisition, not after
    // the resolver has already downloaded the referenced bytes.
    legacy_weka_sampling_strategy(&authored_dataset)?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("creating trajectory WEKA reconstruction runtime")?;
    let local = tokio::task::LocalSet::new();
    let endpoint_id = context.default_endpoint_profile()?.endpoint_id.clone();
    // One acquisition policy governs both the remote descriptor and the Hugging
    // Face trace load below, so a hosted run's injected Hub endpoint, cache and
    // credential policy reach the WEKA adapter instead of ambient environment.
    let acquisition = context.dataset_acquisition();
    let (dataset_json, remote_provenance) = local.block_on(
        &rt,
        crate::input::dataset_input::materialize_remote_file_value(
            &workload.dataset,
            &acquisition,
            Some(endpoint_id.as_str()),
        ),
    )?;
    let max_osl = dataset_json
        .get("synthesis")
        .and_then(|synthesis| synthesis.get("max_osl"))
        .and_then(Value::as_i64);
    let max_context_length = dataset_json
        .get("synthesis")
        .and_then(|synthesis| synthesis.get("max_context_length"))
        .and_then(Value::as_u64)
        .map(|value| value as i64);
    let (source, prompt_corpus) =
        legacy_weka_source_from_parts(&workload.dataset, Some(&dataset_json))?;

    // Reconstruct: HF load (async) → agentx byte-exact reconstruction.
    let root_seed = run.random_seed.unwrap_or(0);
    // The envelope covers the load proper and closes before the resident bind,
    // which is preparation and records its own phase.
    let legacy_load = load_timing.map(|timing| timing.span(LEGACY_WEKA_LOAD_PHASE));
    let (corpus, hash_base_seed) = {
        let _corpus = load_timing.map(|timing| timing.span("legacy_weka_corpus"));
        legacy_weka_corpus(prompt_corpus.as_deref(), tokenizer_impl.as_ref(), root_seed)?
    };
    let corpus: std::sync::Arc<[u32]> = corpus.into();

    let source_span = load_timing.map(|timing| timing.span("legacy_weka_source"));
    let (traces, _stats) = match source {
        LegacyWekaSource::HuggingFace {
            name,
            subset,
            split,
            revision,
            entries,
            basis,
        } => local
            .block_on(
                &rt,
                load_hf_weka_traces(
                    HfDatasetRef {
                        name,
                        subset,
                        split,
                        revision,
                        // Root limits apply after context filtering and corpus-wide basis inference.
                        max_rows: None,
                    },
                    &acquisition,
                    entries.or(replay_options.max_conversations),
                    max_context_length,
                    max_osl,
                    basis,
                ),
            )
            .map_err(|error| anyhow!(error))?,
        LegacyWekaSource::File {
            path,
            records,
            entries,
            basis,
        } => (
            local.block_on(
                &rt,
                load_local_legacy_weka_traces(
                    path,
                    records,
                    entries,
                    max_context_length,
                    max_osl,
                    basis,
                ),
            )?,
            Default::default(),
        ),
    };
    drop(source_span);

    // The canonical policy carves interleaved worker/flat chains out of the
    // main conversation via hash-LCP detection. The effective tool-shaping
    // control is resolved once, below, by the same owner that reports it in
    // AgentX provenance, so the emitted message shape and the artifact cannot
    // disagree.
    // Without ignore-delays, traces preserve their recorded timeline during
    // reconstruction; an authored cap is enforced only by the profiling
    // runtime watchdog. Ignore-delays nulls all per-turn timing here while
    // leaving spawn/join metadata intact.
    let synth = dataset_json.get("synthesis");
    let idle_gap_cap_seconds = synth
        .and_then(|s| s.get("idle_gap_cap_seconds"))
        .and_then(serde_json::Value::as_f64);
    let think_time_only = synth
        .and_then(|s| s.get("use_think_time_only"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let cache_bust_target = match synth
        .and_then(|s| s.get("cache_bust_target"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            dataset_json
                .get("cache_bust")
                .and_then(|c| c.get("target"))
                .and_then(serde_json::Value::as_str)
        }) {
        Some("none") => aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
        Some("system_prefix") => {
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix
        }
        Some("system_suffix") => {
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemSuffix
        }
        Some("first_turn_suffix") => {
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix
        }
        Some("first_turn_prefix") | None => {
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix
        }
        Some(_) => aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
    };
    let opts = legacy_reconstruct_options(
        run,
        idle_gap_cap_seconds,
        think_time_only || replay_options.use_think_time_only,
        replay_options.inter_turn_delay_cap_seconds,
        max_osl,
    )?;
    let cfg = WekaConfig {
        tool_shaped_messages: opts.tool_shaped_messages,
        ..WekaConfig::default()
    };
    let reconstruct_span = load_timing.map(|timing| timing.span("legacy_weka_reconstruct"));
    let results = legacy_reconstruction::reconstruct_traces(
        &traces,
        corpus,
        hash_base_seed,
        tokenizer_impl.clone(),
        &cfg,
        &opts,
    );
    let convs = collect_legacy_reconstruction_results(
        traces.iter().map(|(trace_id, _)| trace_id),
        results,
    )?;
    drop(reconstruct_span);
    ensure!(
        !convs.is_empty(),
        "trajectory WEKA reconstruction produced no conversations"
    );
    // Borrowed, metadata-only lane selection over the FULL canonical
    // conversations (the oracle `TrajectorySource` initial snapshot): each lane
    // draws its own t\* over every member's recorded span and records
    // original-index cursors, completed-prefix frontiers, and branch admission.
    // No sliced conversation copies, no rebased timestamps, and no synthetic
    // warmup/lane/recycle identities are produced here: runtime realization
    // (`agentic_replay`) selects original cursors, mints fresh UUID graphs, and
    // owns the cross-lane phase-start alignment, dispatch, and lane recycle.
    let (start_min_ratio, start_max_ratio) = materialized_trajectory_window(&run.cfg)?;
    let profiling_phase = workload
        .phases
        .iter()
        .find(|phase| !phase.common().is_warmup())
        .ok_or_else(|| anyhow!("trajectory WEKA run has no authored phase to profile"))?;
    let lane_concurrency = profiling_phase.concurrency().ok_or_else(|| {
        anyhow!("agentic_replay requires --concurrency: it sets how many session trees stay live")
    })?;
    ensure!(
        lane_concurrency > 0,
        "agentic_replay concurrency must be at least 1"
    );
    let allow_dataset_wrap = dataset_allows_wrap(&dataset_json);
    let authored_finite = run.cfg.finite_replay.unwrap_or(false);
    let profiling_bounds = profiling_phase.common();
    // Opt-in finite replay: each distinct root is selected once at its
    // recorded turn 0 and no recycle roots are published, so the runtime never
    // refills a drained lane and the phase ends after every tree drains.
    let finite_replay = agentic_finite_replay_agreement(&workload.phases, authored_finite)?;
    let root_count = {
        let roots = convs
            .iter()
            .filter(|conversation| conversation.parent_conversation_id.is_none())
            .count();
        if roots == 0 { convs.len() } else { roots }
    } as u64;
    let lane_options = crate::agentx::weka_dataset::TrajectoryLaneOptions {
        concurrency: lane_concurrency,
        base_seed: root_seed,
        start_min_ratio,
        start_max_ratio,
        allow_dataset_wrap,
        cache_bust_enabled: cache_bust_target
            != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
        expected_num_sessions: profiling_bounds.sessions.map(|sessions| {
            let sessions = sessions.resolve(Some(root_count)).unwrap_or(root_count);
            i64::try_from(sessions).unwrap_or(i64::MAX)
        }),
        full_pass: profiling_bounds
            .sessions
            .is_some_and(aiperf_core::config::model::phase::PhaseSessions::is_all),
        total_expected_requests: profiling_bounds
            .requests
            .map(|requests| i64::try_from(requests).unwrap_or(i64::MAX)),
        expected_duration_sec: profiling_bounds.duration,
    };
    let lanes_span = load_timing.map(|timing| timing.span("legacy_weka_lanes"));
    let lanes = if finite_replay {
        crate::agentx::weka_dataset::select_finite_trajectory_lanes(&convs, &lane_options)
    } else {
        crate::agentx::weka_dataset::select_trajectory_lanes(&convs, &lane_options)
    }
    .map_err(|error| anyhow!(error))?;
    drop(lanes_span);
    ensure!(
        !lanes.lanes.is_empty(),
        "trajectory WEKA replay produced no profiling turns at t*"
    );
    if lanes.lanes.len() < lane_concurrency {
        tracing::warn!(
            lanes = lanes.lanes.len(),
            concurrency = lane_concurrency,
            "the sampler could not supply enough spawnable traces; effective load is capped at the built lane count"
        );
    }
    // Mandatory primers are the live members whose original cursor sits past
    // turn 0 (the oracle's `warmup_credit_count`), derived from the live
    // snapshots — a lane with no primer contributes zero rather than being
    // skipped. Quota pressure remains per trajectory lane.
    // The runtime lane plan carries the exact selector metadata: full
    // original-index lane snapshots, real recycle roots in sampler order, and
    // the consumed draw count. No lossy session-id projection.
    let agentic_lanes = std::sync::Arc::new(crate::scheduling::agentic_tree::AgenticLanePlan {
        lanes: lanes.lanes,
        recycle_roots: lanes.recycle_roots,
        sampler_draws: lanes.sampler_draws,
        loop_layout: lanes.loop_layout,
    });

    // Compile ONE canonical session-neutral dataset over the FULL
    // conversations (delta-message linear dispatch). Replacement boundaries
    // compile into immutable source roots; original timestamps, the recorded
    // outcome, and source coordinates ride each turn. No benchmark-id or
    // source-marker bytes are baked in: marker identity is a runtime session
    // binding, and phase output caps bind at realization.
    let profile = context.default_endpoint_profile()?;
    let count_tokens =
        aiperf_core::model::exchange::TokenizerCountSource::new(tokenizer_impl.as_ref());
    let input_counts = if profile.config.use_server_token_count {
        crate::agentx::source_programs::SourceInputCounts::ServerAuthored
    } else {
        crate::agentx::source_programs::SourceInputCounts::Client(&count_tokens)
    };
    let compile_span = load_timing.map(|timing| timing.span("legacy_weka_compile"));
    let dataset = crate::agentx::source_programs::compile_dataset_with_timing(
        &convs,
        true,
        true,
        cache_bust_target,
        input_counts,
        load_timing,
    )?;
    // Rich static tree facts, built from the FULL canonical conversations
    // while original api_time and source branch starts remain available:
    // original owner/index, multi-join memberships, branch facts, and full
    // recorded intervals. Roots are emitted even when childless, so a
    // root-only run still realizes its lane identities.
    let agentic_trees =
        std::sync::Arc::new(crate::scheduling::agentic_tree::build_tree_specs(&convs)?);
    drop(compile_span);
    // The load ends here; the resident bind below is preparation and records
    // its own `resident_bind` phase.
    drop(legacy_load);
    // Programs and tree facts own everything needed by endpoint preparation.
    drop(convs);

    // Every trajectory agentic run carries the typed cross-phase handoff, not only
    // pressure warmup: the ordinary snapshot-primer WARMUP hands the realized
    // instance graph (same UUID graph/marker, original snapshot cursors) to
    // PROFILING exactly like an advanced-frontier pressure handoff does. The
    // carrier is run-scoped and borrowed by both phases; phases never mint
    // instances independently.
    let warmup_handoff: crate::scheduling::agentic_tree::WarmupHandoffCarrierAny =
        crate::phase_decision::agentic_replay::new_warmup_handoff_carrier();
    let prepared = crate::input::dataset_input::PreparedDatasetInput {
        dataset: Arc::new(dataset),
        resident_endpoint_binding: None,
        detected_input_format: None,
        random_seed: run.random_seed,
        default_output_tokens: 1,
        skip_inputs_json: true,
        cache_bust_target: None,
        cache_bust_media_uuids: dataset_json
            .get("cache_bust")
            .and_then(|cache_bust| cache_bust.get("media_uuids"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        agentic_cache_bust_target: Some(cache_bust_target),
        agentic_trees,
        agentic_lanes: agentic_lanes.clone(),
        warmup_handoff,
        // The trajectory agentic replay path drives DAG branches, which are never
        // ended on truncation.
        remote_provenance,
        end_conversation_on_truncation: false,
    };
    let plan = bind_agentic_replay_dataset(run, context, workload, tokenizer, prepared)?;
    // This is the trajectory WEKA load; the publisher writes its record when this
    // function returns. A worker that restores a published corpus never reaches
    // this function. An earlier `?` leaves the publisher's default `Failed`
    // outcome, so a reconstruction that stops part-way still publishes.
    publisher.succeeded();
    Ok((plan, tokenizer_impl))
}

/// Bind a prepared agentic replay corpus (trajectory WEKA or `dag_jsonl`) to its
/// resident endpoint and compose the synthesized warmup barrier plus the
/// AgenticReplay profiling phases.
pub fn bind_agentic_replay_dataset<A, N: Default>(
    run: &BenchmarkRun,
    context: &LoweringContext,
    workload: &GraphWorkloadConfigV2,
    tokenizer: TokenizerSpec,
    prepared: crate::input::dataset_input::PreparedDatasetInput,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    let agentic_lanes = prepared.agentic_lanes.clone();
    let lane_warmup_count = agentic_lanes
        .lanes
        .iter()
        .flat_map(|lane| &lane.members)
        .filter(|member| member.next_turn_index > 0)
        .count();
    let (start_min_ratio, start_max_ratio) = materialized_trajectory_window(&run.cfg)?;
    let profiling_phase = workload
        .phases
        .iter()
        .find(|phase| !phase.common().is_warmup())
        .ok_or_else(|| anyhow!("agentic replay run has no authored phase to profile"))?;
    let lane_concurrency = profiling_phase
        .concurrency()
        .ok_or_else(|| anyhow!("agentic_replay requires --concurrency"))?;
    let finite_replay =
        agentic_finite_replay_agreement(&workload.phases, run.cfg.finite_replay.unwrap_or(false))?;
    let dataset_json: Value = serde_json::from_str(workload.dataset.get())?;
    let idle_gap_cap_seconds = dataset_json
        .pointer("/synthesis/idle_gap_cap_seconds")
        .and_then(Value::as_f64);
    let burst_phase_starts = run.cfg.burst_phase_starts.unwrap_or(false);
    let profile = context.default_endpoint_profile()?;
    let endpoint = context
        .endpoints()
        .prepare(&profile.endpoint_id, profile.config.clone())
        .context("preparing the default endpoint for agentic replay resident dataset binding")?;
    prepared
        .dataset
        .validate_for_endpoint(endpoint.descriptor())
        .context("validating the agentic replay dataset for the endpoint before scheduling")?;
    let prepared = bind_resident_scheduled_dataset(
        prepared,
        endpoint,
        profile.endpoint_id.clone(),
        models_for_run(run)?
            .items
            .first()
            .ok_or_else(|| anyhow!("trajectory scheduled execution requires at least one model"))?
            .name
            .as_str(),
        // The trajectory agentic replay path records no dataset phase of its own,
        // and its resident bind is preparation rather than the load, so the
        // recorder stays out of it: reporting those spans as collected would
        // present a load whose dominant reconstruction phase was never measured
        // as measured.
        None,
        // This path synthesizes its WARMUP phase *after* binding (see below),
        // so the warmup programs must be compiled here even though the authored
        // phase list carries none.
        true,
        PreparationDiagnostics::Native,
    )?;

    // Translate each authored phase to the agentic_replay timing mode, and
    // prepend a WARMUP phase (Python runs warmup as a separate barrier before
    // profiling) so the turn-(n-1) primes dispatch and drain first. The warmup
    // phase excludes itself from results and carries no stop bound (it drains).
    let profiling_common = workload
        .phases
        .first()
        .map(|p| p.common().clone())
        .ok_or_else(|| anyhow!("agentic replay run has no authored phase to profile"))?;
    let mut warmup_common = profiling_common.clone();
    warmup_common.name = "warmup".to_string();
    warmup_common.kind = Some(aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup);
    warmup_common.exclude_from_results = true;
    // Thread the accelerated cache-warmup duration onto the synthesized WARMUP
    // phase (`--agentic-cache-warmup-duration`). The CLI stamps it on an authored
    // phase's common; this synthesized warmup replaces those, so recover the
    // authored value from any authored phase and carry it forward so
    // `dataset_build` can populate `AgenticReplayConfig.cache_warmup_duration_s`.
    warmup_common.agentic_cache_warmup_duration = warmup_agentic_cache_duration(&workload.phases);
    warmup_common.warmup_requests_per_lane = workload
        .phases
        .iter()
        .find_map(|phase| phase.common().warmup_requests_per_lane);
    // Warmup barrier grace is independent of profiling `--benchmark-grace-period`. Explicit
    // `--agentic-warmup-grace-period` wins; otherwise accelerated cache-warmup
    // gets a bounded default; plain snapshot warmup keeps infinite grace.
    let mut grace_source = profiling_common.clone();
    if grace_source.agentic_cache_warmup_duration.is_none() {
        grace_source.agentic_cache_warmup_duration = warmup_common.agentic_cache_warmup_duration;
    }
    warmup_common.grace_period = resolve_agentic_warmup_grace(&grace_source);
    warmup_common.agentic_warmup_grace_period = None;
    warmup_common.failed_request_threshold = None;
    // The warmup phase dispatches each warmup conversation exactly once (no
    // recycle), so its record count is known. Set `requests` to that count so the
    // per-phase record-ordinal base of the following PROFILING phase is offset past
    // the warmup range (`compute_phase_ordinal_bases` strides by `requests`);
    // otherwise both phases get base 0 and their records collide at absolute slot 0
    // under the striding issuer (centralized / distributed). `enforce_stop=false` means
    // this does not gate warmup dispatch — it only offsets the ordinal space.
    // Warmup primes only the mid-flight members of the `--concurrency` lanes
    // (oracle `warmup_credit_count`); quota pressure is per trajectory lane.
    let warmup_count = lane_warmup_count;
    let pressure_lanes = agentic_lanes.lanes.len() as u64;
    warmup_common.requests = Some(
        (warmup_count as u64).saturating_add(
            warmup_common
                .warmup_requests_per_lane
                .map_or(0, |quota| pressure_lanes.saturating_mul(u64::from(quota))),
        ),
    );
    warmup_common.sessions = None;
    warmup_common.duration = None;
    let agentic_replay_phase = |common: aiperf_core::protocol::protocol_dto::PhaseCommonSpec,
                                finite_replay: bool| {
        PhaseSpec::AgenticReplay {
            common,
            start_min_ratio,
            start_max_ratio,
            idle_gap_cap_seconds,
            system_idle_gap_cap_seconds: workload.system_idle_gap_cap_seconds,
            burst_phase_starts,
            finite_replay,
            concurrency: lane_concurrency,
        }
    };
    let mut agentic_phases: Vec<PhaseSpec> = vec![agentic_replay_phase(warmup_common, false)];
    // Extend with the authored PROFILING phases only. `--agentic-cache-warmup-duration`
    // makes the CLI author its own warmup phase (named "warmup"); the synthesized
    // warmup above already represents the warmup barrier and carries the recovered
    // duration, so re-emitting an authored warmup here would produce a duplicate
    // phase id "warmup". Drop any authored warmup-role phase; keep profiling.
    agentic_phases.extend(
        workload
            .phases
            .iter()
            .filter(|p| !p.common().is_warmup())
            .map(|p| agentic_replay_phase(p.common().clone(), finite_replay)),
    );
    // Authored-phase origin map for the composed execution sequence: the
    // synthesized warmup barrier has no authored source (`None`); each
    // retained profiling phase keeps its ORIGINAL index in the authored
    // `workload.phases` sequence — a dropped authored warmup still consumes
    // its index, matching the oracle's `enumerate(cfg.phases)` identity.
    // Execution phase_index, RNG derivation, and issuance are unaffected.
    let authored_phase_indices: Vec<Option<usize>> = std::iter::once(None)
        .chain(
            workload
                .phases
                .iter()
                .enumerate()
                .filter(|(_, phase)| !phase.common().is_warmup())
                .map(|(index, _)| Some(index)),
        )
        .collect();

    // agentic_replay runs under `centralized`: ONE issuer scheduling loop is
    // the single central driver, and `worker_count` is the size of the
    // transport-thread pool it routes requests to. With several worker groups
    // that driver runs on the controller and routes each turn to a group as a
    // node credit; other dispatch modes are refused at distributed admission.
    let mut plan = build_common_plan(
        run,
        workload.worker_count,
        CanonicalDatasetPlan::PreparedLinear(prepared),
        tokenizer,
        &agentic_phases,
        crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            context.endpoint_profiles_handle(),
        ),
        CanonicalSidecarPlan::Prepared(context.sidecar_inputs_handle()),
        workload.failure_policy,
        context,
    )?;
    plan.authored_phase_indices = authored_phase_indices;
    // Resolve admission only on the trajectory execution plan, without mutating
    // shared validation profiles. Readiness consumes these same resolved clients.
    let crate::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(profiles) =
        &mut plan.endpoint;
    for profile in Arc::make_mut(profiles) {
        profile.client.sse_error_policy =
            aiperf_core::model::exchange::measure::SseErrorPolicy::NamedEventsOnly;
    }
    Ok(plan)
}

#[allow(clippy::too_many_arguments)]
pub fn build_common_plan<A, N: Default>(
    run: &BenchmarkRun,
    workers: usize,
    dataset: CanonicalDatasetPlan<A>,
    tokenizer: TokenizerSpec,
    phases: &[PhaseSpec],
    endpoint: CanonicalEndpointPlan,
    sidecars: CanonicalSidecarPlan,
    failure_policy: Option<OnFailure>,
    context: &LoweringContext,
) -> Result<CanonicalWorkloadPlan<A, N>> {
    let models = models_for_run(run)?;
    let metrics = metrics_for_run(run)?;
    let artifacts = artifacts_for_run(run)?;
    // The coordinator normalizes an unauthored root onto `run.random_seed`
    // before preparation. Exported `input_config` copies echo only what the
    // user authored, so lower the plan's export against the recorded authored
    // seed rather than reading the normalized root back as an authored one.
    let mut export = export_for_run_with_authored_seed(
        run,
        context.authored_random_seed().resolve(run.random_seed),
    )?;
    // The live payload (MLflow params, phase summaries) must not carry an
    // env-sourced secret behind a benign name; redact the plan's export copies
    // against the actual restored inventory. Runtime routing controls
    // (otel.endpoint / mlflow.tracking_uri / wandb.sync_url) keep their real
    // execution values — only the emitted report/payload copies redact.
    export.redact_secret_values(context.source_overrides().secret_values());
    Ok(CanonicalWorkloadPlan {
        benchmark_id: run.benchmark_id.clone(),
        random_seed: run.random_seed,
        planned_replay_traces: std::collections::BTreeSet::new(),
        workers,
        artifact_dir: run.artifact_dir.clone(),
        models,
        endpoint,
        dataset,
        tokenizer,
        // A lowering that opened the run's tokenizer sets this on the returned
        // plan; every other lowering leaves execution to load it.
        prepared_tokenizer: None,
        phases: phases.to_vec(),
        // A lowering that emits exactly the authored phase sequence carries
        // the identity origin map; a lowerer that synthesizes or drops phases
        // (trajectory agentic) overwrites this before returning.
        authored_phase_indices: (0..phases.len()).map(Some).collect(),
        metrics,
        live_stats_interval:
            aiperf_core::config::model::runtime::Runtime::realtime_metrics_interval_of(
                run.cfg.runtime.as_ref(),
            )
            .ok_or_else(|| {
                anyhow::anyhow!("runtime.stats_interval must be finite and within 0..=1000")
            })?,
        artifacts: ArtifactSpec {
            records_path: artifacts.records_path.clone(),
            records_parquet_path: artifacts.records_parquet_path.clone(),
            records_csv_path: artifacts.records_csv_path.clone(),
            raw_path: artifacts.raw_path.clone(),
            outputs_path: artifacts.outputs_path.clone(),
            inputs_path: artifacts.inputs_path.clone(),
            trace: artifacts.trace,
            export_stem: artifacts.export_stem.clone(),
            // The selected profile artifact contract rides the execution plan
            // so the runtime observes the same selection as the wire (absence
            // and explicit `native` alike stay native; a selected contract is
            // already refused by `artifacts_for_run`'s gate until its
            // renderers land).
            profile_contract: artifacts.profile_contract,
            dataset_analysis_path: artifacts.dataset_analysis_path.clone(),
            dataset_analysis_block_size: artifacts.dataset_analysis_block_size,
            dataset_analysis_cache_blocks: artifacts.dataset_analysis_cache_blocks,
            dataset_analysis_per_conversation: artifacts.dataset_analysis_per_conversation,
            graph_tool_time_path: artifacts.graph_tool_time_path.clone(),
            graph_trace_summary_path: artifacts.graph_trace_summary_path.clone(),
            graph_replay_metrics_path: artifacts.graph_replay_metrics_path.clone(),
            graph_replay_metrics_csv_path: artifacts.graph_replay_metrics_csv_path.clone(),
            graph_replay_failures_path: artifacts.graph_replay_failures_path.clone(),
            graph_replay_provenance_path: artifacts.graph_replay_provenance_path.clone(),
            graph_replay_backend_metadata_path: artifacts
                .graph_replay_backend_metadata_path
                .clone(),
            // User files ride the plan's sibling `user_files` field into
            // `materialize_user_files`; nothing consumes them through this
            // in-plan DTO, which exists for the artifact paths.
            user_files: Vec::new(),
        },
        export,
        sidecars,
        user_files: artifacts.user_files.clone(),
        failure_policy,
        ignore_trace_delays: run.cfg.ignore_trace_delays,
        native: N::default(),
        dispatch_mode: dispatch_for_run(run),
        virtual_worker_width: None,
        scenario: run.cfg.scenario.clone(),
        requested_workers: workers,
        worker_reduction_reasons: Vec::new(),
        recorded_replay_provenance: None,
        // Only the dashboard renders live sweep metrics. The `--api-port`
        // browser view renders the rows it receives (see
        // `MetricsConfig::live_sweeps`).
        live_sweeps: live_sweeps_for_runtime(run.cfg.runtime.as_ref()),
    })
}

pub fn validate_graph_endpoint_profile_references(
    bundle: &aiperf_core::model::graph::input::GraphInputBundle,
    context: &LoweringContext,
) -> Result<()> {
    context.default_endpoint_profile()?;
    for program in &bundle.programs {
        let plan = &program.profiling;
        for (node_id, node) in plan.graph.nodes.iter() {
            let aiperf_core::model::graph::model::ExecutableGraphNode::Llm(node) = node else {
                continue;
            };
            if let Some(profile_id) = node.metadata.get("endpoint").and_then(Value::as_str) {
                context.endpoint_profile(profile_id).with_context(|| {
                    format!(
                        "graph trace {:?} node {node_id:?} endpoint profile",
                        plan.trace.id
                    )
                })?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
