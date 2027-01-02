// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runner-owned direct graph input adapters.
//!
//! The resolver reads only the format identity; the selected adapter owns strict
//! decoding and lowers directly to [`GraphInputBundle`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::dataset::dataset_timing::{LoadContentIdentity, LoadSource};
use crate::dataset::graph_input_config::GraphInputConfig;
use crate::dataset::loader::AcquisitionPolicy;
use crate::graph::aiperf_trace::compile_aiperf_trace_input;
use crate::graph::conditional::compile_conditional_graph_input_classified;
use crate::graph::dynamo_trace::compile_dynamo_trace_input;
use crate::graph::input::compile_dag_jsonl_input;
use crate::graph::recorded_trace::weka_timestamps::WekaNestedTimestampBasis;
use crate::graph::supplement::PlannedReplayTraceInstance;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::input::GraphInputMetadata;
use aiperf_core::model::graph::input::GraphInputWarning;
use aiperf_core::model::graph::input::GraphRefusalSet;
use aiperf_core::model::graph::input::validate_inspection_bundle;
use aiperf_core::model::graph::input::validate_lowered_bundle;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
use anyhow::{Context, Result, anyhow, bail, ensure};
use async_trait::async_trait;
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Map, Value, value::RawValue};
use {crate::dataset::DatasetSource, crate::dataset::LoadConfig};
use {
    crate::graph::recorded_agent::BuiltinReplayRequestProfileResolver,
    crate::graph::recorded_agent::ImportedAgentReadSet,
    crate::graph::recorded_agent::ImportedAgentSelectionRequest,
    crate::graph::recorded_agent::ImportedAgentSource,
    crate::graph::recorded_agent::RecordedCorpusDigest,
    crate::graph::recorded_agent::RecordedEnvironmentRequest,
    crate::graph::recorded_agent::ValidatedHermesReplayCorpus,
    crate::graph::recorded_agent::detect_imported_agent_source,
    crate::graph::recorded_agent::discover_hermes_request_replay_input,
    crate::graph::recorded_agent::discover_imported_agent_read_set,
    crate::graph::recorded_agent::discover_recorded_agent_input_auto,
    crate::graph::recorded_agent::lower_hermes_request_replay_corpus,
    crate::graph::recorded_agent::lower_imported_agent_sessions,
    crate::graph::recorded_agent::lower_recorded_agent_corpus,
    crate::graph::recorded_agent::parse_imported_agent_sessions,
    crate::graph::recorded_agent::parse_imported_agent_sessions_with_preloaded,
    crate::graph::recorded_agent::resolve_recorded_environment,
};
use {
    crate::graph::recorded_trace::PromptCorpus,
    crate::graph::recorded_trace::RecordedTraceInputConfig,
};
use {
    crate::graph::tools::CommandTimeoutOverride, crate::graph::tools::ContainerLifecycleBounds,
    crate::graph::tools::PinchWorkspaceStager, crate::graph::tools::ToolExecutionBackend,
    crate::graph::tools::WorkspaceEntrySource, crate::graph::tools::WorkspaceTreeStager,
};
use {crate::graph::tstar::GraphSamplingStrategy, crate::graph::tstar::TStarWindow};
use {
    crate::graph::weka_trace::compile_tracelab_trace_input,
    crate::graph::weka_trace::compile_weka_trace_input_timed,
};
use {
    aiperf_core::config::model::dataset::AtifAggregatedStepPolicy,
    aiperf_core::config::model::dataset::RecordedAgentGraphConfig,
    aiperf_core::config::model::dataset::RecordedAgentSourceFormat,
};

use crate::dataset::loaders::format_resolution::TRAJECTORY_WINDOW_FORMATS;
use crate::input::dataset_builders::distribution;
use crate::input::dataset_input::DatasetCacheBustSpec;
use crate::input::dataset_input::checked_default_output_tokens;
use aiperf_core::config::model::workload_kind::builtin_graph_formats;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use {
    crate::input::dataset_input::DistributionSpec, crate::input::dataset_input::FileDatasetSpec,
    crate::input::dataset_input::PromptSelectionSpec,
    crate::input::dataset_input::PublicDatasetSourceSpec,
    crate::input::dataset_input::PublicDatasetSpec,
    crate::input::dataset_input::TraceSynthesisSpec,
};

pub mod agentic;
pub(crate) mod generated_agent;
mod otel_genai;
pub mod recorded_schedule;
use agentic::AgenticRunnerGraphInputAdapter;
use generated_agent::GeneratedAgentRunnerGraphInputAdapter;
pub use generated_agent::load_generated_agent_planner;
use otel_genai::OtelGenaiRunnerGraphInputAdapter;

/// Recorded-graph cache-bust marker target.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBustTarget {
    /// No marker; recorded content is sent verbatim.
    #[default]
    None,
    /// Prepend a per-conversation `[rid:<digest>]\n\n` marker to the first user
    /// message of every request.
    FirstTurnPrefix,
    /// Constant warmup-only marker at the system message.
    WarmupIsolationSystem,
    /// Constant warmup-only marker at the first user message.
    WarmupIsolationFirstTurn,
}

impl CacheBustTarget {
    /// Resolve the projected `cache_bust_target` string. Unknown/absent values
    /// fall back to [`CacheBustTarget::None`] (fail-open to byte-unchanged
    /// replay rather than inventing a target).
    pub fn parse(value: Option<&str>) -> Self {
        match value {
            Some("first_turn_prefix") => Self::FirstTurnPrefix,
            Some("warmup_isolation_system") => Self::WarmupIsolationSystem,
            Some("warmup_isolation_first_turn") => Self::WarmupIsolationFirstTurn,
            _ => Self::None,
        }
    }

    /// Whether a marker must be materialized for this target.
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    /// The cache-isolation transform identity recorded in replay provenance:
    /// the declared policy actually applied to the wire. `None` labels `off`
    /// — provenance must never claim an isolation the run did not apply.
    pub fn replay_cache_isolation_mode(self) -> &'static str {
        match self {
            Self::None => "off",
            Self::FirstTurnPrefix => "first_message_prefix",
            Self::WarmupIsolationSystem => "warmup_isolation_system",
            Self::WarmupIsolationFirstTurn => "warmup_isolation_first_turn",
        }
    }
}

/// Map a recorded-agent source's declared cache-isolation policy to its wire
/// transform. Absent keeps recorded content byte-verbatim (profile's own
/// recorded-agent replay is unchanged); `aiperf eval replay` always declares
/// its policy. `warm` reuses a source's recorded namespace and is refused
/// when the source records none rather than silently degrading to `fresh`.
fn recorded_agent_cache_bust_target(
    policy: Option<aiperf_core::config::model::dataset::EvalReplayCacheIsolation>,
) -> Result<CacheBustTarget> {
    use aiperf_core::config::model::dataset::EvalReplayCacheIsolation;
    match policy {
        None | Some(EvalReplayCacheIsolation::Off) => Ok(CacheBustTarget::None),
        Some(EvalReplayCacheIsolation::Fresh) => Ok(CacheBustTarget::FirstTurnPrefix),
        Some(EvalReplayCacheIsolation::Warm) => {
            bail!(
                "this recorded-agent source records no cache namespace; cache isolation warm is meaningless and refused"
            )
        }
    }
}

/// The plan-on-demand recipe a duration-bounded `generated_agent` stream
/// carries instead of lowered programs.
///
/// Opaque outside the runtime: the phase runtime builds a lazily planned trace
/// source from it and nothing else reads it. It is a public field type only
/// because [`PreparedRunnerGraphInput`] and the native graph plan are
/// constructed outside this crate.
#[derive(Clone)]
pub struct LazyGraphRecipe(pub(crate) Arc<generated_agent::lazy_source::LazyGeneratedAgentRecipe>);

impl std::fmt::Debug for LazyGraphRecipe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LazyGraphRecipe")
    }
}

impl LazyGraphRecipe {
    /// Give one participant independent catalog writers while sharing the
    /// immutable prepared base. The returned catalog must accompany the source.
    pub fn fresh(
        &self,
    ) -> anyhow::Result<(Self, aiperf_core::segment_store::catalog::SegmentCatalog)> {
        let (recipe, catalog) = self.0.fresh()?;
        Ok((Self(Arc::new(recipe)), catalog))
    }

    /// Bind the recipe to the run's tokenizer and results root, yielding the
    /// factory the phase runtime builds each phase's lazily planned source from.
    ///
    /// `results_root` is where the cut-short tree report is published; `None`
    /// skips that publication.
    #[must_use]
    pub fn source_factory(
        &self,
        tokenizer: Arc<dyn TextTokenizer>,
        results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
    ) -> std::rc::Rc<dyn LazyGraphTraceSourceFactory> {
        std::rc::Rc::new(
            generated_agent::lazy_source::LazyGeneratedAgentSourceFactory::new(
                Arc::clone(&self.0),
                tokenizer,
                results_root,
            ),
        )
    }
}

/// Builds one phase's trace source when its trees are planned on demand.
///
/// The phase runtime owns the pacing, clock and instance seams; the
/// implementation owns the recipe. Each call returns a fresh source, so two
/// phases of one run never share pacing state.
pub trait LazyGraphTraceSourceFactory {
    /// Build the phase's source.
    fn build(
        &self,
        is_warmup: bool,
        clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
        board: crate::graph::stream_source::StreamAnchorBoard,
        instances: crate::graph::workload::GraphTraceInstanceSequence,
        session_limit: Option<u64>,
        request_limit: Option<u64>,
    ) -> Result<std::rc::Rc<dyn crate::graph::workload::GraphTraceSource>>;
}

/// Canonical result retained after one selected graph-input adapter load.
pub struct PreparedRunnerGraphInput {
    /// Complete executable graph roots plus their frozen segment arena.
    pub bundle: GraphInputBundle,
    /// Redacted remote source identity and downloaded-file provenance.
    pub remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    /// Dataset-local seed overriding the run root.
    pub random_seed: Option<u64>,
    /// Fallback output-token limit for nodes without an authored value.
    pub default_output_tokens: usize,
    /// Whether phase admission may recycle a finite recorded root corpus.
    pub allow_dataset_wrap: bool,
    /// Trajectory-start (`t*`) window for the warmup/profiling snapshot split.
    pub t_star_window: TStarWindow,
    /// Cache-bust marker target selecting which recorded message the marker
    /// prefixes, if any.
    pub cache_bust_target: CacheBustTarget,
    /// Whether recorded chat media UUIDs receive the trace's RID digest.
    pub cache_bust_media_uuids: bool,
    /// Digest of the manifest that selected a loaded recorded-agent corpus.
    ///
    /// `None` means the selected graph-input adapter did not load a manifest-backed
    /// recorded-agent corpus. This preserves the adapter's format identity instead
    /// of inferring corpus provenance from a filename or path spelling.
    pub recorded_agent_manifest_digest: Option<String>,
    /// The growable segment catalog a lazily planned source publishes one
    /// layer per tree into, so workers can read trees planned after
    /// preparation. `None` when `bundle.segments` holds every tree up front.
    pub catalog: Option<aiperf_core::segment_store::catalog::SegmentCatalog>,
    /// The plan-on-demand recipe a duration-bounded `generated_agent` stream
    /// carries instead of lowered programs.
    ///
    /// `None` for every source that lowers its whole corpus up front. When it
    /// is set, `bundle.programs` is empty and the phase runtime installs a
    /// source built from this recipe.
    pub lazy_recipe: Option<LazyGraphRecipe>,
    /// Whether the adapter already established the execution refusal set over
    /// every plan in `bundle`.
    ///
    /// The execution boundary runs [`validate_lowered_bundle`] only when this is
    /// [`GraphRefusalSet::Unchecked`]. An adapter declares
    /// [`GraphRefusalSet::Empty`] only when its own lowering already refused
    /// every `graph-cycle`, `non-finite-timing` and `out-of-range-timing`
    /// finding — or a strict superset — over the same plans, so skipping the
    /// boundary pass removes a duplicate decision, never the decision itself.
    pub refusal_set: GraphRefusalSet,
}

// `GraphInputBundle` holds an `Arc<dyn SegmentStore>` that is not `Debug`, so
// this summarizes the prepared bundle rather than deriving over it.
impl fmt::Debug for PreparedRunnerGraphInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedRunnerGraphInput")
            .field("plans", &self.bundle.programs.len())
            .field("format", &self.bundle.metadata.format)
            .field("random_seed", &self.random_seed)
            .field("default_output_tokens", &self.default_output_tokens)
            .field("allow_dataset_wrap", &self.allow_dataset_wrap)
            .field("t_star_window", &self.t_star_window)
            .field("refusal_set", &self.refusal_set)
            .finish_non_exhaustive()
    }
}

/// Inputs shared by every direct graph-source adapter.
pub struct GraphInputContext<'a> {
    /// Fully prepared tokenizer used during segment interning and token counts.
    pub tokenizer: &'a dyn TextTokenizer,
    /// Run-root seed used by recorded content reconstruction.
    pub run_random_seed: Option<u64>,
    /// Opt-in product-path load recorder; `None` outside a measured run.
    ///
    /// The graph equivalent of `DatasetInputContext::load_timing`: an adapter
    /// reports the authored source it is about to read through this recorder,
    /// so a graph load artifact names its input instead of leaving `source`
    /// null and unclassifiable.
    pub load_timing: Option<&'a crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
}

/// Report a local-path graph source before the adapter reads it.
///
/// `kind` is `file` only because the source genuinely is a local path; a
/// directory of trace files is reported by [`LoadContentIdentity::for_local_path`]
/// without a byte count or digest.
fn note_local_path_source(context: &GraphInputContext<'_>, path: &Path, seed: Option<u64>) {
    let Some(timing) = context.load_timing else {
        return;
    };
    timing.note_source(LoadSource {
        kind: "file",
        path: Some(path.to_string_lossy().into_owned()),
        is_remote_ref: false,
        resolved_path: None,
        name: None,
        seed,
        content: LoadContentIdentity::for_local_path(path),
    });
}

/// Report an authored path-or-records graph source before it is loaded.
fn note_authored_source(
    context: &GraphInputContext<'_>,
    path: Option<&Path>,
    records: Option<&RawValue>,
    seed: Option<u64>,
) {
    match (path, records) {
        (Some(path), _) => note_local_path_source(context, path, seed),
        (None, Some(records)) => {
            let Some(timing) = context.load_timing else {
                return;
            };
            timing.note_source(LoadSource {
                kind: "records",
                path: None,
                is_remote_ref: false,
                resolved_path: None,
                name: None,
                seed,
                content: LoadContentIdentity::for_inline_records(
                    u64::try_from(records.get().len()).unwrap_or(u64::MAX),
                ),
            });
        }
        // Every caller validates `path` XOR `records` before noting. A source
        // that authored neither records nothing rather than inventing a kind.
        (None, None) => {}
    }
}

/// Report a public catalog graph source before it is fetched.
fn note_public_source(context: &GraphInputContext<'_>, name: &str, seed: Option<u64>) {
    let Some(timing) = context.load_timing else {
        return;
    };
    timing.note_source(LoadSource {
        kind: "public",
        path: None,
        is_remote_ref: false,
        resolved_path: None,
        name: Some(name.to_owned()),
        seed,
        content: LoadContentIdentity::unobserved(LoadContentIdentity::PUBLIC_NOT_OBSERVED),
    });
}

/// Runner-owned policy that is not part of an adapter's authored dataset object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphInputExecutionPolicy {
    /// Hosted acquisition must not sample clocks for format-level diagnostics.
    /// Native defaults retain all existing diagnostic timing behavior.
    pub suppress_preparation_timing: bool,
    /// Whether the public canonical recorded-agent scenario selected this input.
    pub recorded_agent_default: bool,
    /// A `source_paced` phase's stream-count override. A streams profile
    /// plans with it in place of `load.concurrent_sessions`, so planning,
    /// worker-group slot partitioning and admission agree; an arrival profile
    /// refuses it. It bounds root sessions in flight, not requests.
    pub source_paced_concurrency: Option<usize>,
    /// Whether the run has a warmup phase. A source that plans a separate
    /// warmup tree set plans it only then: with no warmup phase those trees
    /// would never run, yet they would still consume the run-wide eager
    /// budget and be reported as planned roots.
    pub has_warmup_phase: bool,
    /// Whether the selected endpoint declares `requires_raw_token_ids`. A source
    /// that plans token-exact prompts supplies each node's IDs on a typed
    /// handle for such an endpoint and plans ordinary messages otherwise, so
    /// the endpoint type is the only switch. Inspection has no endpoint and
    /// leaves this `false`.
    pub endpoint_requires_raw_token_ids: bool,
    /// The recorded-corpus digest a distributed controller planned against.
    ///
    /// Set only on a worker group, from its authenticated admission. A
    /// request-only recorded source recomputes the digest from the exact bytes
    /// it acquires for lowering and refuses on any difference; any other
    /// source refuses a planned digest outright. `None` (a single-process run,
    /// or a run with no recorded corpus) checks nothing.
    pub expected_recorded_corpus_digest: Option<RecordedCorpusDigest>,
}

/// Dataset phase every direct graph-input adapter records for its own load.
///
/// One span covers the adapter's entire decode, source preparation and lowering
/// pass. It is deliberately coarse: the instrument's contract is that a graph
/// load always contributes a dataset phase, and a per-format phase vocabulary
/// would make that contract something each adapter has to remember. A format
/// that owns natural sub-phases records them nested inside this envelope.
pub const GRAPH_INPUT_LOAD_PHASE: &str = "graph_input_load";

/// One direct authored graph-source adapter.
#[async_trait(?Send)]
pub trait GraphInputAdapter: fmt::Debug + Send + Sync {
    /// Stable authored format discriminator.
    fn format(&self) -> &'static str;

    /// Strictly decode and load one authored source exactly once.
    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput>;

    /// Strictly decode and load one authored source for a selected endpoint.
    async fn load_for_endpoint(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        _endpoint_id: &str,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load(raw, context).await
    }

    /// Load with runner-owned execution policy kept outside adapter-authored input.
    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        _policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint(raw, context, endpoint_id).await
    }

    /// Load with an opt-in product-load phase recorder.
    ///
    /// Records [`GRAPH_INPUT_LOAD_PHASE`] around the adapter's whole
    /// decode/prepare/lower pass, so every built-in format contributes at least
    /// one dataset phase and a format that forgets about the recorder cannot
    /// silently produce a sequence of preparation-only spans. The span lives
    /// here, in the default, so every built-in format records at least one
    /// dataset phase. An adapter that owns natural sub-phases (a recorded-trace
    /// compiler) overrides this method and adds them **inside** this envelope;
    /// an override must bind the envelope span itself, because overriding this
    /// method replaces the default that would otherwise record it.
    async fn load_for_endpoint_with_policy_timed(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<PreparedRunnerGraphInput> {
        let timing = timing.filter(|_| !policy.suppress_preparation_timing);
        let _load = timing.map(|recorder| recorder.span(GRAPH_INPUT_LOAD_PHASE));
        self.load_for_endpoint_with_policy(raw, context, endpoint_id, policy)
            .await
    }
}

/// Injected open resolver for direct graph-input adapters.
#[async_trait(?Send)]
pub trait GraphInputAdapterResolver: fmt::Debug + Send + Sync {
    /// Registered graph-input format identifiers in their shared authored order.
    fn supported_formats(&self) -> Vec<&str> {
        Vec::new()
    }

    /// Validate only that the open format identity selects a linked adapter.
    ///
    /// Adapter-owned fields remain untouched. Full strict decoding is deferred
    /// to [`Self::load`], which is invoked exactly once during preparation.
    fn validate_identity(&self, raw: &RawValue) -> Result<()>;

    /// Select the format adapter and retain its canonical graph output.
    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput>;

    /// Select the format adapter and retain its canonical graph output for
    /// a selected endpoint.
    async fn load_for_endpoint(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        _endpoint_id: &str,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load(raw, context).await
    }

    /// Select and load with runner-owned execution policy.
    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        _policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint(raw, context, endpoint_id).await
    }

    /// Select and load with an opt-in product-load phase recorder.
    async fn load_for_endpoint_with_policy_timed(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
        _timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint_with_policy(raw, context, endpoint_id, policy)
            .await
    }
}

/// Deterministic built-in graph-input adapter composition.
pub struct BuiltinRunnerGraphInputAdapterResolver {
    adapters: BTreeMap<&'static str, Arc<dyn GraphInputAdapter>>,
}

impl fmt::Debug for BuiltinRunnerGraphInputAdapterResolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BuiltinRunnerGraphInputAdapterResolver")
            .field("formats", &self.adapters.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl Default for BuiltinRunnerGraphInputAdapterResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl BuiltinRunnerGraphInputAdapterResolver {
    /// Compose the built-in direct graph formats with network acquisition.
    pub fn new() -> Self {
        Self::with_acquisition(AcquisitionPolicy::default())
    }

    /// Compose direct graph formats under one explicit acquisition policy.
    pub fn with_acquisition(acquisition: AcquisitionPolicy) -> Self {
        let adapters: [Arc<dyn GraphInputAdapter>; 11] = [
            Arc::new(DagJsonlRunnerGraphInputAdapter {
                acquisition: acquisition.clone(),
            }),
            Arc::new(ConditionalGraphRunnerGraphInputAdapter {
                acquisition: acquisition.clone(),
            }),
            Arc::new(WekaTraceRunnerGraphInputAdapter {
                acquisition: acquisition.clone(),
            }),
            Arc::new(DynamoTraceRunnerGraphInputAdapter),
            Arc::new(AIPerfTraceRunnerGraphInputAdapter {
                acquisition: acquisition.clone(),
            }),
            Arc::new(TraceLabRunnerGraphInputAdapter { acquisition }),
            Arc::new(RecordedAgentRunnerGraphInputAdapter),
            Arc::new(OtelGenaiRunnerGraphInputAdapter),
            Arc::new(GeneratedAgentRunnerGraphInputAdapter),
            Arc::new(AgenticRunnerGraphInputAdapter("agentic_mooncake")),
            Arc::new(AgenticRunnerGraphInputAdapter("applied_compute_agentic")),
        ];
        debug_assert_eq!(
            adapters
                .iter()
                .map(|adapter| adapter.format())
                .collect::<BTreeSet<_>>(),
            builtin_graph_formats()
                .iter()
                .copied()
                .collect::<BTreeSet<_>>(),
            "built-in graph adapters must match the shared graph-format inventory"
        );
        Self {
            adapters: adapters
                .into_iter()
                .map(|adapter| (adapter.format(), adapter))
                .collect(),
        }
    }

    fn selected(&self, raw: &RawValue) -> Result<&dyn GraphInputAdapter> {
        // This intentionally reads only the open discriminator. The selected
        // adapter below remains the sole owner of the full authored object.
        self.selected_format(&graph_input_format(raw)?)
    }

    fn selected_format(&self, format: &str) -> Result<&dyn GraphInputAdapter> {
        self.adapters.get(format).map(Arc::as_ref).ok_or_else(|| {
            anyhow!(
                "no direct graph input adapter is registered for format {:?}",
                format
            )
        })
    }
}

/// Decode graph input from raw JSON without `arbitrary_precision`.
fn decode_graph_input<T>(raw: &RawValue) -> serde_json::Result<T>
where
    T: serde::de::DeserializeOwned,
{
    serde_json::from_str(raw.get())
}

#[async_trait(?Send)]
impl GraphInputAdapterResolver for BuiltinRunnerGraphInputAdapterResolver {
    fn supported_formats(&self) -> Vec<&str> {
        builtin_graph_formats()
            .iter()
            .filter_map(|format| {
                debug_assert!(
                    self.adapters.contains_key(format),
                    "shared graph format {format:?} has no built-in adapter"
                );
                self.adapters.contains_key(format).then_some(*format)
            })
            .collect()
    }

    fn validate_identity(&self, raw: &RawValue) -> Result<()> {
        self.selected(raw).map(drop)
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.selected(raw)?.load(raw, context).await
    }

    async fn load_for_endpoint(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
    ) -> Result<PreparedRunnerGraphInput> {
        self.selected(raw)?
            .load_for_endpoint(raw, context, endpoint_id)
            .await
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        self.selected(raw)?
            .load_for_endpoint_with_policy(raw, context, endpoint_id, policy)
            .await
    }

    async fn load_for_endpoint_with_policy_timed(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.selected(raw)?
            .load_for_endpoint_with_policy_timed(raw, context, endpoint_id, policy, timing)
            .await
    }
}

/// Load and finalize a graph bundle at the execution boundary.
pub async fn load_execution_graph_input(
    resolver: &dyn GraphInputAdapterResolver,
    raw: &RawValue,
    context: &GraphInputContext<'_>,
    endpoint_id: &str,
    policy: GraphInputExecutionPolicy,
    timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
) -> Result<PreparedRunnerGraphInput> {
    let timing = timing.filter(|_| !policy.suppress_preparation_timing);
    let mut prepared = resolver
        .load_for_endpoint_with_policy_timed(raw, context, endpoint_id, policy, timing)
        .await?;
    // An adapter that already refused every code in the execution refusal set
    // over these same plans has made this decision; re-walking them would
    // repeat it. See `GraphRefusalSet`.
    if prepared.refusal_set == GraphRefusalSet::Unchecked {
        let _validate = timing.map(|timing| timing.span("graph_bundle_validate"));
        prepared.bundle =
            validate_lowered_bundle(prepared.bundle).map_err(|error| anyhow!(error))?;
    }
    Ok(prepared)
}

#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::expect_used,
    reason = "test-util fixture: the literal cyclic graph and run documents decode"
)]
pub mod graph_cycle_test_support {

    use super::*;

    use {
        aiperf_core::model::graph::model::GraphRecord,
        aiperf_core::model::graph::model::GraphTracePlan,
        aiperf_core::model::graph::model::GraphTraceProgram,
        aiperf_core::model::graph::model::TraceRecord,
    };

    pub const CYCLE_ERROR: &str = "graph-cycle: \"a\" -> \"b\" -> \"a\"";

    #[derive(Debug)]
    pub struct CyclicResolver;

    #[async_trait(?Send)]
    impl GraphInputAdapterResolver for CyclicResolver {
        fn validate_identity(&self, _raw: &RawValue) -> Result<()> {
            Ok(())
        }

        async fn load(
            &self,
            _raw: &RawValue,
            _context: &GraphInputContext<'_>,
        ) -> Result<PreparedRunnerGraphInput> {
            let graph = serde_json::from_value::<GraphRecord>(serde_json::json!({
                "state": {"a": {}, "b": {}},
                "nodes": {"a": {"output": "a"}, "b": {"output": "b"}},
                "edges": [
                    {"source": "START", "target": "a"},
                    {"source": "a", "target": "b"},
                    {"source": "b", "target": "a"}
                ]
            }))
            .expect("cyclic graph fixture");
            Ok(PreparedRunnerGraphInput {
                bundle: GraphInputBundle {
                    programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
                        graph,
                        trace: TraceRecord {
                            id: "cycle".into(),
                            graph_ref: None,
                            initial_state: BTreeMap::new(),
                        },
                        arrival_offset_ns: None,
                    })],
                    segments: Arc::new(
                        aiperf_core::segment_store::layered::LayeredSegmentStore::default(),
                    ),
                    metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                        format: "custom".into(),
                        root_count: 1,
                        node_count: 2,
                        warning_facts: Vec::new(),
                    },
                    concurrent_windows: None,
                },
                remote_provenance: None,
                random_seed: None,
                default_output_tokens: 1,
                allow_dataset_wrap: false,
                t_star_window: TStarWindow::default(),
                cache_bust_target: CacheBustTarget::None,
                cache_bust_media_uuids: false,
                recorded_agent_manifest_digest: None,
                catalog: None,
                lazy_recipe: None,
                refusal_set: GraphRefusalSet::Unchecked,
            })
        }
    }

    pub fn run() -> aiperf_core::config::model::BenchmarkRun {
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "graph-cycle-test",
            "artifact_dir": "/tmp/graph-cycle-test",
            "cli_command": null, "label": "graph-cycle-test", "random_seed": null,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {},
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                "endpoint": {
                    "type": "chat", "urls": ["http://127.0.0.1:9"], "url_strategy": "round_robin",
                    "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                    "proxy_from_env": false,
                    "use_legacy_max_tokens": false, "use_server_token_count": false,
                    "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
                    "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                },
                "transport": {"type": "http"},
                "datasets": [{"type": "file", "format": "dag_jsonl", "sampling": "sequential", "options": {}}],
                "phases": []
            }
        }))
        .expect("minimal typed graph run fixture")
    }
}

/// Load one local graph-inspection input through the selected resolver once.
///
/// This helper only constructs the canonical file dataset wire shape. It leaves
/// strict decoding and all source reads to the resolver's single load call.
pub async fn prepare_local_graph_inspection_input(
    resolver: &dyn GraphInputAdapterResolver,
    source: &Path,
    format: &str,
    tokenizer: &dyn TextTokenizer,
    endpoint_id: &str,
    source_format: Option<RecordedAgentSourceFormat>,
    seed: u64,
) -> Result<PreparedRunnerGraphInput> {
    let mut input = serde_json::json!({
        "type": "file",
        "format": format,
        "path": source,
        "sampling": "sequential",
    });
    if let Some(source_format) = source_format {
        // Serialize the whole config rather than a hand-written subset: the
        // recorded-agent decoder is strict (`deny_unknown_fields`, and the
        // replay-policy fields carry no serde default), so a partial `graph`
        // object fails to decode and every `aiperf graph` inspection of an
        // `agent_recording` source that passes `--source-format` reports
        // InputDecodeFailed (without the flag the block is never emitted).
        input["graph"] = serde_json::to_value(RecordedAgentGraphConfig {
            source_format,
            ..Default::default()
        })?;
    }
    let raw = serde_json::value::to_raw_value(&input)?;
    let mut prepared = resolver
        .load_for_endpoint(
            &raw,
            &GraphInputContext {
                tokenizer,
                run_random_seed: Some(seed),
                load_timing: None,
            },
            endpoint_id,
        )
        .await?;
    prepared.bundle =
        validate_inspection_bundle(prepared.bundle).map_err(|error| anyhow!(error))?;
    Ok(prepared)
}

#[derive(Deserialize)]
// Keeping only the discriminator makes Serde skip unknown fields through
// `IgnoredAny` instead of allocating an adapter-owned `Value` tree.
struct GraphInputIdentity {
    format: String,
}

/// Read the normalized input format without materializing adapter-owned data.
pub fn graph_input_format(raw: &RawValue) -> Result<String> {
    let identity: GraphInputIdentity =
        serde_json::from_str(raw.get()).context("decoding graph-input adapter discriminator")?;
    Ok(identity.format)
}

/// Discriminator-only probe for strict per-variant source dispatch.
#[derive(Deserialize)]
struct GraphInputTypeIdentity {
    #[serde(rename = "type")]
    input_type: String,
}

/// Built-in `dag_jsonl` authored adapter and sole product format boundary.
#[derive(Debug)]
pub struct DagJsonlRunnerGraphInputAdapter {
    acquisition: AcquisitionPolicy,
}

#[async_trait(?Send)]
impl GraphInputAdapter for DagJsonlRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "dag_jsonl"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint(raw, context, "").await
    }

    async fn load_for_endpoint(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
    ) -> Result<PreparedRunnerGraphInput> {
        // The internally tagged enum buffers through serde Content, which
        // cannot carry the exact-text `records` token; dispatch on the
        // discriminator and decode the file variant directly (the recorded
        // adapters' pattern), leaving the public arm on the tagged decode.
        let identity: GraphInputTypeIdentity =
            decode_graph_input(raw).context("decoding direct dag_jsonl graph input")?;
        #[cfg(not(feature = "remote-datasets"))]
        let _ = (endpoint_id, &self.acquisition);
        #[cfg_attr(not(feature = "remote-datasets"), allow(unused_mut))]
        let mut input = if identity.input_type == "file" {
            DagJsonlDatasetInput::File(
                decode_graph_input(raw).context("decoding direct dag_jsonl graph input")?,
            )
        } else {
            decode_graph_input(raw).context("decoding direct dag_jsonl graph input")?
        };
        #[cfg(feature = "remote-datasets")]
        let remote_provenance = if let DagJsonlDatasetInput::File(spec) = &mut input {
            crate::input::dataset_input::materialize_remote_path(
                &mut spec.path,
                &mut spec.format,
                &mut spec.options,
                crate::input::dataset_input::RemotePathContext {
                    // The scheduled profiling stop is validated by the outer
                    // pin/controller. Graph replay itself supplies the bound;
                    // only the graph-family refusal belongs to this loader seam.
                    authored_profiling_stop: true,
                    ..crate::input::dataset_input::RemotePathContext::new(
                        (!endpoint_id.is_empty()).then_some(endpoint_id),
                        spec.resolved_version.as_deref(),
                        spec.resolved_sha256.as_deref(),
                        &self.acquisition,
                    )
                },
            )
            .await?
        } else {
            None
        };
        #[cfg(not(feature = "remote-datasets"))]
        if let DagJsonlDatasetInput::File(spec) = &input {
            let _ = (&spec.resolved_version, &spec.resolved_sha256);
            require_graph_remote_feature(spec.path.as_deref(), "dag_jsonl")?;
        }
        #[cfg(not(feature = "remote-datasets"))]
        let remote_provenance = None;
        match &input {
            DagJsonlDatasetInput::File(spec) => note_authored_source(
                context,
                spec.path.as_deref(),
                spec.records.as_deref(),
                spec.random_seed.or(context.run_random_seed),
            ),
            DagJsonlDatasetInput::Public(spec) => note_public_source(
                context,
                &spec.name,
                spec.random_seed.or(context.run_random_seed),
            ),
        }
        self.load_decoded(input, context, remote_provenance).await
    }
}

impl DagJsonlRunnerGraphInputAdapter {
    async fn load_decoded(
        &self,
        input: DagJsonlDatasetInput,
        context: &GraphInputContext<'_>,
        remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    ) -> Result<PreparedRunnerGraphInput> {
        // The graph route places only a first-turn-prefix marker and refuses
        // every other active target before acquiring the source.
        let cache_bust_target = input.graph_cache_bust_target(self.format())?;
        let prepared = match input {
            DagJsonlDatasetInput::File(spec) => spec.prepare(self.format())?,
            DagJsonlDatasetInput::Public(spec) => {
                prepare_public(spec, self.format(), &self.acquisition).await?
            }
        };
        let t_star_window = prepared.t_star_window(context.run_random_seed);
        let bundle = compile_dag_jsonl_input(prepared.input, context.tokenizer)
            .await
            .context("loading and lowering direct authored dag_jsonl graph input")?;
        ensure!(
            !bundle.programs.is_empty(),
            "authored graph input contains no root traces after root limiting"
        );
        ensure!(
            bundle.metadata.format == self.format(),
            "graph adapter {:?} returned bundle format {:?}",
            self.format(),
            bundle.metadata.format
        );
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance,
            random_seed: prepared.random_seed,
            default_output_tokens: prepared.default_output_tokens,
            allow_dataset_wrap: prepared.allow_dataset_wrap,
            // Authored `dag_jsonl` programs carry no recorded timing, so the
            // Trajectory-start splitting never engages: the default window replays
            // every plan unchanged in both phases. Authored programs supply
            // their own message content verbatim; a marker is applied only
            // when the dataset authors a first-turn-prefix cache bust (the
            // agentperf-v2 scenario lock).
            t_star_window,
            cache_bust_target,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            // `dag_jsonl` lowering bounds authored delays to finite and
            // non-negative but never bounds the converted microsecond value, so
            // an authored `timestamp_ms` can still reach the graph out of range.
            // Its adapter therefore does not compute the refusal set.
            refusal_set: GraphRefusalSet::Unchecked,
        })
    }
}

/// One authored `dag_jsonl` source prepared for agentic replay instead of
/// graph lowering.
pub struct DagJsonlReplayInput {
    /// Complete-source load configuration and authored root limit.
    pub input: GraphInputConfig,
    /// Redacted remote source identity and downloaded-file provenance.
    pub remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    /// Dataset-local seed overriding the run seed.
    pub random_seed: Option<u64>,
    /// Output-length fallback for turns without an authored `max_tokens`.
    pub default_output_tokens: usize,
    /// Authored `synthesis.allow_dataset_wrap`, absent when not authored.
    pub allow_dataset_wrap: Option<bool>,
    /// Authored `cache_bust.target` name, absent when not authored.
    pub cache_bust_target: Option<String>,
    /// Verbatim run system prompt (`dataset.system_prompt`, which
    /// `--system-prompt` fills), absent when not authored.
    pub system_prompt: Option<String>,
}

/// Take the trajectory-start window off a source's synthesis block.
///
/// Agentic replay reads its window from the run
/// (`run.cfg.trajectory_start_{min,max}_ratio`), and the plan mirrors that pair
/// onto every replay dataset's synthesis block (with a null idle-gap cap),
/// file and public alike. The mirror is not a synthesis transform, so it is
/// taken off before the shared envelope's no-synthesis check; the caller
/// holds it to the run's pair.
fn take_projected_trajectory_window(
    input: &mut DagJsonlDatasetInput,
) -> (Option<f64>, Option<f64>) {
    let synthesis = match input {
        DagJsonlDatasetInput::File(spec) => &mut spec.synthesis,
        DagJsonlDatasetInput::Public(spec) => &mut spec.synthesis,
    };
    synthesis.as_mut().map_or((None, None), |synthesis| {
        (
            synthesis.trajectory_start_min_ratio.take(),
            synthesis.trajectory_start_max_ratio.take(),
        )
    })
}

/// The authored `dag_jsonl` source variant, decoded through the same strict
/// identity dispatch as the graph adapter.
fn decode_dag_jsonl_input(raw: &RawValue) -> Result<DagJsonlDatasetInput> {
    let identity: GraphInputTypeIdentity =
        decode_graph_input(raw).context("decoding dag_jsonl agentic replay input")?;
    Ok(if identity.input_type == "file" {
        DagJsonlDatasetInput::File(
            decode_graph_input(raw).context("decoding dag_jsonl agentic replay input")?,
        )
    } else {
        decode_graph_input(raw).context("decoding dag_jsonl agentic replay input")?
    })
}

/// The verbatim run system prompt (`dataset.system_prompt`) an authored
/// `dag_jsonl` agentic replay source carries, decoded without acquiring it.
pub fn dag_jsonl_replay_system_prompt(raw: &RawValue) -> Result<Option<String>> {
    Ok(match decode_dag_jsonl_input(raw)? {
        DagJsonlDatasetInput::File(spec) => spec.system_prompt,
        DagJsonlDatasetInput::Public(spec) => spec.system_prompt,
    })
}

/// The authored `cache_bust.target` of a `dag_jsonl` source. As in the
/// oracle, which reads only `dataset.cache_bust.target` for this format, the
/// recorded-graph `synthesis.cache_bust_target` spelling is not an alias here:
/// the shared envelope refuses it.
fn dag_jsonl_cache_bust_target(input: &DagJsonlDatasetInput) -> Option<&str> {
    match input {
        DagJsonlDatasetInput::File(spec) => spec.cache_bust.as_ref(),
        DagJsonlDatasetInput::Public(spec) => spec.cache_bust.as_ref(),
    }
    .and_then(|cache_bust| cache_bust.target.as_deref())
}

/// Authored `(allow_dataset_wrap, cache-bust target name)` of a source.
fn dag_jsonl_replay_policy(input: &DagJsonlDatasetInput) -> (Option<bool>, Option<String>) {
    let synthesis = match input {
        DagJsonlDatasetInput::File(spec) => spec.synthesis.as_ref(),
        DagJsonlDatasetInput::Public(spec) => spec.synthesis.as_ref(),
    };
    (
        synthesis.and_then(|spec| spec.allow_dataset_wrap),
        dag_jsonl_cache_bust_target(input).map(str::to_owned),
    )
}

/// Statically validate an authored `dag_jsonl` dataset for agentic replay
/// without acquiring it, returning its authored cache-bust target name.
///
/// Applies the same strict source envelope as the graph adapter, so the two
/// routes accept the same documents; only the graph route refuses an active
/// cache-bust target, because only agentic replay can place the marker.
///
/// `run_window` is the run's `(trajectory_start_min_ratio,
/// trajectory_start_max_ratio)`. A file source may carry the plan's mirror of
/// it in its synthesis block, and only an exact mirror: agentic replay reads
/// the run's window, so a different dataset window would be silently ignored.
pub fn validate_dag_jsonl_replay_input(
    raw: &RawValue,
    run_window: (Option<f64>, Option<f64>),
) -> Result<Option<String>> {
    let mut input = decode_dag_jsonl_input(raw)?;
    let (min, max) = take_projected_trajectory_window(&mut input);
    ensure!(
        min.is_none_or(|min| Some(min) == run_window.0)
            && max.is_none_or(|max| Some(max) == run_window.1),
        "dag_jsonl agentic_replay reads the run's trajectory-start window; the dataset's \
         synthesis window ({min:?}, {max:?}) differs from the run's ({:?}, {:?})",
        run_window.0,
        run_window.1
    );
    match &input {
        DagJsonlDatasetInput::File(spec) => spec.validate("dag_jsonl")?,
        DagJsonlDatasetInput::Public(spec) => validate_public(spec, "dag_jsonl")?.2,
    };
    Ok(dag_jsonl_replay_policy(&input).1)
}

/// Decode, validate and acquire an authored `dag_jsonl` dataset for agentic
/// replay. A public single-file source (`agentperf_v2`) is fetched into the
/// shared hub cache exactly as the graph route fetches it.
///
/// Acquisition carries the authored cache-bust target name through without
/// applying the graph route's target policy: agentic replay places every
/// target its own parse admits, so the caller resolves the name.
pub async fn prepare_dag_jsonl_replay_input(
    raw: &RawValue,
    acquisition: &AcquisitionPolicy,
    endpoint_type: Option<&str>,
) -> Result<DagJsonlReplayInput> {
    let mut input = decode_dag_jsonl_input(raw)?;
    // Held to the run's window by `validate_dag_jsonl_replay_input`.
    take_projected_trajectory_window(&mut input);
    #[cfg(feature = "remote-datasets")]
    let remote_provenance = if let DagJsonlDatasetInput::File(spec) = &mut input {
        crate::input::dataset_input::materialize_remote_path(
            &mut spec.path,
            &mut spec.format,
            &mut spec.options,
            crate::input::dataset_input::RemotePathContext {
                // Agentic replay is bounded by its trajectory tree, not the
                // scheduled profiling request cap. Keep graph-family validation
                // without requiring an additional profiling stop condition.
                authored_profiling_stop: true,
                ..crate::input::dataset_input::RemotePathContext::new(
                    endpoint_type,
                    spec.resolved_version.as_deref(),
                    spec.resolved_sha256.as_deref(),
                    acquisition,
                )
            },
        )
        .await?
    } else {
        None
    };
    #[cfg(not(feature = "remote-datasets"))]
    let remote_provenance = {
        if let DagJsonlDatasetInput::File(spec) = &input {
            let _ = (
                acquisition,
                endpoint_type,
                &spec.resolved_version,
                &spec.resolved_sha256,
            );
            require_graph_remote_feature(spec.path.as_deref(), "dag_jsonl")?;
        }
        None
    };
    let (allow_dataset_wrap, cache_bust_target) = dag_jsonl_replay_policy(&input);
    let (prepared, system_prompt) = match input {
        DagJsonlDatasetInput::File(mut spec) => {
            let system_prompt = spec.system_prompt.take();
            (spec.prepare("dag_jsonl")?, system_prompt)
        }
        DagJsonlDatasetInput::Public(mut spec) => {
            let system_prompt = spec.system_prompt.take();
            (
                prepare_public(spec, "dag_jsonl", acquisition).await?,
                system_prompt,
            )
        }
    };
    Ok(DagJsonlReplayInput {
        input: prepared.input,
        remote_provenance,
        random_seed: prepared.random_seed,
        default_output_tokens: prepared.default_output_tokens,
        allow_dataset_wrap,
        cache_bust_target,
        system_prompt,
    })
}

/// Built-in authored conditional-graph adapter: model-independent branching plus
/// recorded replay content folded into the flat graph at lowering.
#[derive(Debug)]
pub struct ConditionalGraphRunnerGraphInputAdapter {
    acquisition: AcquisitionPolicy,
}

#[async_trait(?Send)]
impl GraphInputAdapter for ConditionalGraphRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "conditional_graph"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        // Authored conditional graphs share the generic authored-graph file
        // envelope (`path`/`records`, sequential selection) with `dag_jsonl`.
        // Same strict identity dispatch: serde Content cannot carry the
        // exact-text `records` token through the internally tagged enum.
        let identity: GraphInputTypeIdentity =
            decode_graph_input(raw).context("decoding direct conditional_graph input")?;
        let input = if identity.input_type == "file" {
            DagJsonlDatasetInput::File(
                decode_graph_input(raw).context("decoding direct conditional_graph input")?,
            )
        } else {
            decode_graph_input(raw).context("decoding direct conditional_graph input")?
        };
        match &input {
            DagJsonlDatasetInput::File(spec) => note_authored_source(
                context,
                spec.path.as_deref(),
                spec.records.as_deref(),
                spec.random_seed.or(context.run_random_seed),
            ),
            DagJsonlDatasetInput::Public(spec) => note_public_source(
                context,
                &spec.name,
                spec.random_seed.or(context.run_random_seed),
            ),
        }
        // Conditional graphs place no marker: refuse any before acquisition.
        input.graph_cache_bust_target(self.format())?;
        let prepared = match input {
            DagJsonlDatasetInput::File(spec) => spec.prepare(self.format())?,
            DagJsonlDatasetInput::Public(spec) => {
                prepare_public(spec, self.format(), &self.acquisition).await?
            }
        };
        let t_star_window = prepared.t_star_window(context.run_random_seed);
        let workload_seed = context.run_random_seed.unwrap_or(0);
        let (bundle, refusal_set) = compile_conditional_graph_input_classified(
            prepared.input,
            context.tokenizer,
            workload_seed,
        )
        .await
        .context("loading and lowering direct authored conditional_graph input")?;
        ensure!(
            !bundle.programs.is_empty(),
            "authored conditional_graph input contains no traces after root limiting"
        );
        ensure!(
            bundle.metadata.format == self.format(),
            "graph adapter {:?} returned bundle format {:?}",
            self.format(),
            bundle.metadata.format
        );
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: prepared.random_seed,
            default_output_tokens: prepared.default_output_tokens,
            allow_dataset_wrap: prepared.allow_dataset_wrap,
            // Authored programs supply verbatim content and carry no recorded
            // timing, so the trajectory window replays the full program with
            // the authored sequential/shuffle corpus draw.
            t_star_window,
            cache_bust_target: CacheBustTarget::None,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            refusal_set,
        })
    }
}

/// Built-in native WEKA recorded-trace adapter.
#[derive(Debug)]
pub struct WekaTraceRunnerGraphInputAdapter {
    acquisition: AcquisitionPolicy,
}

/// Built-in native Dynamo recorded-trace adapter.
#[derive(Debug)]
pub struct DynamoTraceRunnerGraphInputAdapter;

/// Built-in native `aiperf.trace.v1` recorded-trace adapter.
#[derive(Debug)]
pub struct AIPerfTraceRunnerGraphInputAdapter {
    acquisition: AcquisitionPolicy,
}

/// Built-in native TraceLab recorded-trace adapter.
#[derive(Debug)]
pub struct TraceLabRunnerGraphInputAdapter {
    acquisition: AcquisitionPolicy,
}

/// Built-in native `agent_recording` adapter: strict Mini-SWE-Agent recording
/// corpora plus imported Codex CLI and Claude Code sessions.
#[derive(Debug)]
pub struct RecordedAgentRunnerGraphInputAdapter;

#[async_trait(?Send)]
impl GraphInputAdapter for RecordedAgentRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "agent_recording"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint(raw, context, "chat").await
    }

    async fn load_for_endpoint(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint_with_policy(
            raw,
            context,
            endpoint_id,
            GraphInputExecutionPolicy::default(),
        )
        .await
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        let input: RecordedAgentDatasetInput =
            decode_graph_input(raw).context("decoding direct agent_recording graph input")?;
        // The recording corpus is always a local path: a directory of session
        // files for a strict corpus, or the one file an imported source names.
        note_local_path_source(context, &input.path, context.run_random_seed);
        input.prepare(self.format(), endpoint_id, context.tokenizer, None, policy)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedAgentDatasetInput {
    #[serde(rename = "type")]
    input_type: String,
    format: String,
    path: PathBuf,
    /// Verbatim conversation system prompt. The graph route reads the prompt
    /// from the resolved plan, not from this source DTO; a request-only
    /// Hermès/EXO replay sends each recorded history verbatim and refuses an
    /// authored prompt in [`Self::validate_request_only_options`].
    #[serde(default, rename = "system_prompt")]
    system_prompt: Option<String>,
    #[serde(default = "default_agent_recording_sampling")]
    sampling: String,
    #[serde(default)]
    options: Map<String, Value>,
    /// Recorded-agent replay policy projected from `dataset.graph`.
    #[serde(default)]
    graph: Option<RecordedAgentGraphConfig>,
    #[serde(default)]
    replay_root: Option<PathBuf>,
    #[serde(default)]
    execute_tools: bool,
    #[serde(default)]
    use_recorded_model: bool,
    #[serde(default)]
    use_recorded_sampling: bool,
    #[serde(default = "default_true")]
    streaming: bool,
    #[serde(default)]
    fallback_max_tokens: Option<usize>,
    #[serde(default)]
    standard_scenario: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinchTaskPackManifest {
    tasks: Vec<PinchTaskPackEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinchTaskPackEntry {
    task_id: String,
    path: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinchTaskFile {
    #[serde(default, rename = "id")]
    _id: Option<String>,
    #[serde(default, rename = "name")]
    _name: Option<String>,
    #[serde(default, rename = "category")]
    _category: Option<String>,
    #[serde(default, rename = "grading_type")]
    _grading_type: Option<String>,
    // Exact hybrid task sources include this metadata, but the pinned Open LAB
    // loader ignores it. Replay validates the source shape without using it.
    #[serde(default, rename = "grading_weights")]
    _grading_weights: Option<PinchGradingWeights>,
    #[serde(default, rename = "timeout_seconds")]
    _timeout_seconds: Option<u64>,
    workspace_files: Vec<PinchWorkspaceFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinchGradingWeights {
    #[serde(rename = "automated")]
    _automated: f64,
    #[serde(rename = "llm_judge")]
    _llm_judge: f64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PinchWorkspaceFile {
    Literal(PinchWorkspaceLiteral),
    Asset(PinchWorkspaceAsset),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinchWorkspaceLiteral {
    path: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PinchWorkspaceAsset {
    source: String,
    dest: String,
}

fn default_agent_recording_sampling() -> String {
    "sequential".to_string()
}

impl RecordedAgentDatasetInput {
    fn imported_selection_request(&self) -> Result<Option<ImportedAgentSelectionRequest>> {
        if self.format != "agent_recording" {
            return Ok(None);
        }
        let replay_root = self
            .graph
            .as_ref()
            .and_then(|graph| graph.replay_root.as_deref())
            .or(self.replay_root.as_deref());
        let source_format = self
            .graph
            .as_ref()
            .map_or(RecordedAgentSourceFormat::Auto, |graph| graph.source_format);
        let include_subagents = self
            .graph
            .as_ref()
            .and_then(|graph| graph.include_subagents);
        if matches!(
            source_format,
            RecordedAgentSourceFormat::MiniSweAgent
                | RecordedAgentSourceFormat::Hermes
                | RecordedAgentSourceFormat::ExoHermesSanityChecks
        ) {
            ensure!(
                include_subagents.is_none(),
                "dataset.graph.include_subagents is only applicable to source_format=claude_code"
            );
            return Ok(None);
        }
        let candidate = replay_root.map_or_else(|| self.path.clone(), |root| root.join(&self.path));
        let is_jsonl = candidate
            .extension()
            .is_some_and(|extension| extension == "jsonl");
        if source_format == RecordedAgentSourceFormat::Auto && include_subagents.is_some() {
            if is_jsonl {
                bail!("include_subagents applies only to Claude Code sources");
            }
            bail!(
                "dataset.graph.include_subagents is only applicable to imported Claude Code sources"
            );
        }
        // Auto routes `.jsonl` session streams and only those `.json`
        // documents the bounded detector proves are ATIF into imported
        // discovery. Every other `.json` stays with strict recording/manifest
        // resolution, which owns its existing routing and refusal behavior.
        let is_atif_json = source_format == RecordedAgentSourceFormat::Auto
            && candidate
                .extension()
                .is_some_and(|extension| extension == "json")
            && matches!(
                detect_imported_agent_source(&candidate),
                Ok(ImportedAgentSource::HarborAtif)
            );
        let is_imported = matches!(
            source_format,
            RecordedAgentSourceFormat::Codex
                | RecordedAgentSourceFormat::ClaudeCode
                | RecordedAgentSourceFormat::AiperfTrajectory
                | RecordedAgentSourceFormat::HarborAtif
        ) || (source_format == RecordedAgentSourceFormat::Auto
            && (is_jsonl || is_atif_json));
        if !is_imported {
            // A trial directory is an explicit-source import: auto does
            // not sniff it, and the strict corpus cannot read it. Name the
            // route instead of falling through.
            if source_format == RecordedAgentSourceFormat::Auto
                && candidate.is_dir()
                && candidate.join("trajectory.jsonl").is_file()
            {
                bail!(
                    "the selected directory is an aiperf.trajectory/1 attempt directory; select source_format: aiperf_trajectory"
                );
            }
            return Ok(None);
        }
        ImportedAgentSelectionRequest::new(
            self.path.clone(),
            replay_root.map(Path::to_path_buf),
            source_format,
            include_subagents,
        )
        .map(Some)
        .map_err(anyhow::Error::from)
        .context("configuring imported recorded-agent session input")
    }

    /// Prepare one bound eval run replay: import every admitted trial's
    /// sealed trajectory, lower them with tools executed, and attach each
    /// trial's restored environment. The binding descriptor carries the
    /// binding contract's decisions; this arm re-validates shape and owns
    /// execution safety (trajectory integrity, environment validity).
    fn prepare_eval_run_replay(
        self,
        expected_format: &str,
        endpoint_id: &str,
        tokenizer: &dyn TextTokenizer,
    ) -> Result<PreparedRunnerGraphInput> {
        ensure!(
            endpoint_id == "chat",
            "eval_run replay requires endpoint type chat"
        );
        ensure!(
            self.options.is_empty(),
            "eval_run replay rejects unsupported dataset.options keys"
        );
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| anyhow!("eval_run replay requires dataset.graph"))?;
        let binding = graph
            .eval_run
            .as_ref()
            .ok_or_else(|| anyhow!("eval_run replay requires dataset.graph.eval_run binding"))?;
        ensure!(
            binding.schema == aiperf_core::config::model::dataset::EVAL_REPLAY_BINDING_SCHEMA,
            "eval_run binding schema {:?} is unsupported",
            binding.schema
        );
        ensure!(
            !binding.trials.is_empty(),
            "eval_run binding admits no trials"
        );
        let run_dir = self
            .path
            .canonicalize()
            .with_context(|| format!("eval run directory {}", self.path.display()))?;
        // The runtime re-verifies the binding it consumes: the CLI's bind
        // runs in another process, and a post-bind swap (or a hand-authored
        // binding) must never replay under a sealed identity it cannot prove.
        let plan_sha256 = hash_bounded_file(&run_dir.join("plan.json"), 64 * 1024 * 1024)
            .context("re-verifying the eval run plan")?;
        ensure!(
            plan_sha256 == binding.plan_sha256,
            "eval run plan.json diverges from the replay binding (a post-bind swap or a \
             hand-authored binding): refuse to replay under an unverified plan identity"
        );
        let fallback_max_tokens = self.fallback_max_tokens.unwrap_or(32_768);
        ensure!(
            fallback_max_tokens > 0,
            "agent_recording fallback_max_tokens must be positive"
        );
        let resolver = BuiltinReplayRequestProfileResolver::new(
            self.streaming,
            fallback_max_tokens,
            true,
            false,
            false,
            false,
        )
        .map_err(anyhow::Error::from)?;
        let lifecycle = ContainerLifecycleBounds::from_seconds(
            graph.container_stop_timeout_seconds,
            graph.session_close_grace_seconds,
        )
        .map_err(anyhow::Error::from)
        .context("resolving eval replay container lifecycle deadlines")?;
        let command_timeout = CommandTimeoutOverride::from_seconds(graph.command_timeout_seconds)
            .map_err(anyhow::Error::from)
            .context("resolving the eval replay per-command deadline")?;
        let warmup_passes = recorded_agent_warmup_passes(self.graph.as_ref())?;
        // Every trial runs the same timing-warmup prompt: serialize and
        // tokenize it once, then intern it into each trial's fresh arena.
        let warmup_prompt = WarmupPrompt::build(tokenizer)?;

        let mut store = LayeredSegmentBuilder::new();
        let mut node_count = 0usize;
        let mut programs = Vec::with_capacity(binding.trials.len());
        let mut warning_facts = BTreeSet::new();
        for trial in &binding.trials {
            let trial_dir = safe_run_relative_trial_dir(&run_dir, &trial.trial_dir)?;
            let trajectory_path = trial_dir.join("trajectory.jsonl");
            // Read the log once: the seal check hashes these exact bytes and the
            // parser decodes the same buffer instead of reopening the file. The
            // seal check still precedes lowering and still refuses a post-bind
            // swap; only the second read is dropped.
            let trajectory_wire =
                read_bounded_file(&trajectory_path, MAX_EVAL_TRAJECTORY_LOG_BYTES)
                    .with_context(|| format!("re-verifying trial {} trajectory", trial.trial))?;
            let trajectory_sha256 = sha256_hex(&trajectory_wire);
            ensure!(
                trajectory_sha256 == trial.trajectory_sha256,
                "trial {} trajectory diverges from the replay binding's seal (a post-bind \
                 swap or a hand-authored binding)",
                trial.trial
            );
            let read_set = discover_imported_agent_read_set(
                &trial_dir,
                None,
                RecordedAgentSourceFormat::AiperfTrajectory,
                None,
            )
            .map_err(anyhow::Error::from)
            .with_context(|| format!("discovering trial {}", trial.trial))?;
            // The read set names canonical paths; key the preloaded bytes by the
            // same canonical path so the parser reuses them.
            let preloaded_path = trajectory_path
                .canonicalize()
                .unwrap_or_else(|_| trajectory_path.clone());
            let preloaded = BTreeMap::from([(preloaded_path, trajectory_wire)]);
            let parsed = parse_imported_agent_sessions_with_preloaded(
                &read_set,
                AtifAggregatedStepPolicy::Refuse,
                &preloaded,
            )
            .map_err(anyhow::Error::from)
            .with_context(|| format!("importing trial {}", trial.trial))?;
            ensure!(
                parsed.len() == 1,
                "trial {} imports {} sessions; v1 replays root-only trajectories",
                trial.trial,
                parsed.len()
            );
            let session = parsed
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("trial {} imports no session", trial.trial))?;
            let bundle = lower_imported_agent_sessions(
                std::slice::from_ref(&session),
                &resolver,
                tokenizer,
                &mut store,
            )
            .map_err(anyhow::Error::from)
            .with_context(|| format!("lowering trial {}", trial.trial))?;
            warning_facts.extend(bundle.metadata.warning_facts.iter().cloned());
            ensure!(
                bundle.programs.len() == 1,
                "trial {} lowers to {} programs",
                trial.trial,
                bundle.programs.len()
            );
            // Keep the published cumulative arena pinned while workspace and
            // warmup content append in a fresh layer.
            store = LayeredSegmentBuilder::over(bundle.segments.clone())?;
            let mut program = bundle
                .programs
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("trial {} lowers to no program", trial.trial))?;
            program.environment = Some(
                eval_run_environment_spec(trial, lifecycle, command_timeout, &mut store)
                    .with_context(|| format!("restoring trial {}", trial.trial))?,
            );
            let warmup_handle = warmup_prompt.intern(&mut store)?;
            program.warmup = Some(
                eval_replay_warmup_plan(
                    &program.profiling.trace.id,
                    warmup_passes,
                    self.streaming,
                    &warmup_prompt,
                    warmup_handle,
                    &mut store,
                )
                .with_context(|| format!("warming trial {}", trial.trial))?,
            );
            if trial.verify_incomplete
                && let Some(replay) = program.replay.as_mut()
            {
                replay
                    .comparability_annotations
                    .insert("verify_incomplete".into(), serde_json::Value::Bool(true));
            }
            // The declared topology facts travel into the checkpoint's resume
            // identity: a resumed run with different topology never joins
            // silently (the whole-system replay record's resume contract).
            if let Some(replay) = program.replay.as_mut() {
                replay.comparability_annotations.insert(
                    "topology_hardware".into(),
                    serde_json::Value::String(binding.hardware.clone()),
                );
                if let Some(topology) = binding.topology.as_ref() {
                    let mut stamp = |key: &str, value: serde_json::Value| {
                        replay.comparability_annotations.insert(key.into(), value);
                    };
                    if let Some(authority) = topology.endpoint_authority.as_ref() {
                        stamp("topology_endpoint_authority", authority.clone().into());
                    }
                    if let Some(daemon) = topology.docker_daemon.as_ref() {
                        stamp("topology_docker_daemon", daemon.clone().into());
                    }
                    if let Some(platform) = topology.docker_platform.as_ref() {
                        stamp("topology_docker_platform", platform.clone().into());
                    }
                    if let Some(cpus) = topology.host_cpus {
                        stamp("topology_host_cpus", cpus.into());
                    }
                    if let Some(memory) = topology.host_memory_bytes {
                        stamp("topology_host_memory_bytes", memory.into());
                    }
                    if let Some(concurrency) = topology.concurrency {
                        stamp("topology_concurrency", concurrency.into());
                    }
                }
            }
            programs.push(program);
            node_count += session.calls.len();
        }
        let frozen = store.freeze()?;
        let bundle = GraphInputBundle {
            programs,
            segments: Arc::new(frozen),
            metadata: GraphInputMetadata {
                format: expected_format.into(),
                root_count: binding.trials.len(),
                node_count,
                warning_facts: warning_facts.into_iter().collect(),
            },
            concurrent_windows: None,
        };
        // The declared cache-isolation policy maps through the same helper
        // as every other recorded-agent source: `warm` reuses a recorded
        // namespace and an eval run records none, so it is refused rather
        // than silently degrading to `fresh`.
        let cache_bust_target = recorded_agent_cache_bust_target(Some(binding.cache_isolation))?;
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: fallback_max_tokens,
            allow_dataset_wrap: false,
            t_star_window: TStarWindow::default(),
            cache_bust_target,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: Some(format!("sha256:{}", binding.plan_digest)),
            catalog: None,
            lazy_recipe: None,
            // `agent_recording` never runs a refusal-set pass over its lowered
            // graphs, and it is the only adapter that synthesizes warmup plans.
            refusal_set: GraphRefusalSet::Unchecked,
        })
    }

    fn prepare(
        self,
        expected_format: &str,
        endpoint_id: &str,
        tokenizer: &dyn TextTokenizer,
        imported_read_set: Option<&ImportedAgentReadSet>,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        ensure!(
            self.input_type == "file",
            "agent_recording graph input requires type=file"
        );
        ensure!(
            self.format == expected_format,
            "recorded-agent adapter {expected_format:?} received dataset.format={:?}",
            self.format
        );
        ensure!(
            self.sampling == "sequential",
            "agent_recording requires dataset.sampling=sequential"
        );
        ensure!(
            self.options.is_empty(),
            "agent_recording rejects unsupported dataset.options keys"
        );
        let source_format = self
            .graph
            .as_ref()
            .map_or(RecordedAgentSourceFormat::Auto, |graph| graph.source_format);
        ensure!(
            policy.expected_recorded_corpus_digest.is_none()
                || is_request_replay_source(source_format),
            "the controller planned a recorded corpus digest but this worker's source_format={source_format} is not a request-only recorded corpus"
        );
        if source_format == RecordedAgentSourceFormat::EvalRun {
            return self.prepare_eval_run_replay(expected_format, endpoint_id, tokenizer);
        }
        if is_request_replay_source(source_format) {
            return self.prepare_request_only_replay(
                source_format,
                policy.expected_recorded_corpus_digest,
            );
        }
        let fallback_max_tokens = self.fallback_max_tokens.unwrap_or(32_768);
        ensure!(
            fallback_max_tokens > 0,
            "agent_recording fallback_max_tokens must be positive"
        );
        let replay_root = self
            .graph
            .as_ref()
            .and_then(|graph| graph.replay_root.as_deref())
            .or(self.replay_root.as_deref());
        let execute_tools = self
            .graph
            .as_ref()
            .map_or(self.execute_tools, |graph| graph.execute_tools);
        // Auto directories remain strict recording corpora. Codex and Claude
        // directory discovery requires an explicit imported source format.
        let acquired = match (imported_read_set, self.imported_selection_request()?) {
            (None, Some(request)) => Some(request.acquire().map_err(|error| {
                let is_record_level = error.is_record_level();
                let error = anyhow::Error::from(error);
                if is_record_level {
                    error.context("parsing imported recorded-agent session input")
                } else {
                    error
                }
            })?),
            _ => None,
        };
        let resolved = if let Some(read_set) =
            imported_read_set.or_else(|| acquired.as_ref().map(|selection| selection.read_set()))
        {
            let atif_aggregated_steps = self
                .graph
                .as_ref()
                .map_or(AtifAggregatedStepPolicy::default(), |graph| {
                    graph.atif_aggregated_steps
                });
            let sessions = parse_imported_agent_sessions(read_set, atif_aggregated_steps)
                .map_err(anyhow::Error::from)
                .context("parsing controller-snapshotted imported-agent session input")?;
            ResolvedRecordedAgentGraphSource::Imported {
                source: read_set.source,
                sessions,
            }
        } else if self.graph.is_none() && self.replay_root.is_none() && self.path.is_dir() {
            strict_recorded_agent_graph_source(&self.path, None)?
        } else {
            resolve_recorded_agent_graph_source(&self.path, replay_root, source_format)?
        };
        if let ResolvedRecordedAgentGraphSource::Imported { source, .. } = &resolved {
            let graph = self.graph.as_ref();
            // Imported shell sessions record no task environment of their own;
            // an operator-supplied image is the only Docker environment they
            // can have, and its executed identity is reported honestly. The
            // request-only families keep the blanket rejection: their
            // environments belong to the recording, not the operator.
            let executes_tools = matches!(
                source,
                crate::graph::recorded_agent::ImportedAgentSource::AiperfTrajectory
                    | crate::graph::recorded_agent::ImportedAgentSource::HarborAtif
            );
            ensure!(
                executes_tools
                    || graph
                        .and_then(|graph| graph.tool_image.as_deref())
                        .is_none(),
                "imported recorded-agent sessions reject tool_image"
            );
            ensure!(
                graph
                    .and_then(|graph| graph.pinch_image.as_deref())
                    .is_none(),
                "imported recorded-agent sessions reject pinch_image"
            );
        }
        if matches!(
            &resolved,
            ResolvedRecordedAgentGraphSource::Imported {
                source: crate::graph::recorded_agent::ImportedAgentSource::HarborAtif,
                ..
            }
        ) {
            ensure!(
                endpoint_id == "chat",
                "Harbor ATIF imported replay requires endpoint type chat"
            );
        }
        if matches!(
            &resolved,
            ResolvedRecordedAgentGraphSource::Imported {
                source: crate::graph::recorded_agent::ImportedAgentSource::ClaudeCode,
                ..
            }
        ) {
            ensure!(
                endpoint_id == "messages",
                "Claude Code imported session replay requires endpoint type messages"
            );
        }
        if matches!(
            &resolved,
            ResolvedRecordedAgentGraphSource::Imported {
                source: crate::graph::recorded_agent::ImportedAgentSource::AiperfTrajectory,
                ..
            }
        ) {
            ensure!(
                endpoint_id == "chat",
                "aiperf_trajectory replay requires endpoint type chat"
            );
        }
        let standard_scenario = self.standard_scenario || policy.recorded_agent_default;
        let resolver = BuiltinReplayRequestProfileResolver::new(
            self.streaming,
            fallback_max_tokens,
            execute_tools,
            self.use_recorded_model,
            self.use_recorded_sampling,
            standard_scenario,
        )?;
        let mut store = LayeredSegmentBuilder::new();
        let (mut bundle, strict_corpus) = match resolved {
            ResolvedRecordedAgentGraphSource::Strict(corpus) => {
                let bundle = lower_recorded_agent_corpus(&corpus, &resolver, &mut store)
                    .map_err(anyhow::Error::from)
                    .context("lowering recorded-agent graph input")?;
                (bundle, Some(corpus))
            }
            ResolvedRecordedAgentGraphSource::Imported { sessions, .. } => {
                let bundle =
                    lower_imported_agent_sessions(&sessions, &resolver, tokenizer, &mut store)
                        .map_err(anyhow::Error::from)
                        .context("lowering imported recorded-agent session input")?;
                (bundle, None)
            }
        };
        // Stage workspace and warmup bytes in one overlay while preserving
        // published prompt views and their original chunk ordinals.
        let mut store = LayeredSegmentBuilder::over(bundle.segments.clone())?;
        let warmup_passes = recorded_agent_warmup_passes(self.graph.as_ref())?;
        if execute_tools {
            let pinch_image = self
                .graph
                .as_ref()
                .and_then(|graph| graph.pinch_image.as_deref())
                .unwrap_or_default();
            let tool_image = self
                .graph
                .as_ref()
                .and_then(|graph| graph.tool_image.as_deref());
            let lifecycle = match self.graph.as_ref() {
                Some(graph) => ContainerLifecycleBounds::from_seconds(
                    graph.container_stop_timeout_seconds,
                    graph.session_close_grace_seconds,
                )
                .map_err(anyhow::Error::from)
                .context("resolving recorded-agent container lifecycle deadlines")?,
                None => ContainerLifecycleBounds::default(),
            };
            let command_timeout = CommandTimeoutOverride::from_seconds(
                self.graph
                    .as_ref()
                    .and_then(|graph| graph.command_timeout_seconds),
            )
            .map_err(anyhow::Error::from)
            .context("resolving the recorded-agent per-command deadline")?;
            let allow_host_tools = self
                .graph
                .as_ref()
                .and_then(|graph| graph.allow_host_tools)
                .unwrap_or(false);
            if strict_corpus.is_none() {
                // Imported shell sessions record no task environment of their
                // own: the recipe reads the operator-supplied image, else the
                // local backend, and the executed identity is reported
                // honestly either way (the whole-system replay record).
                for program in bundle.programs.iter_mut() {
                    let identity = program
                        .replay
                        .as_ref()
                        .map(|replay| &replay.identity)
                        .ok_or_else(|| anyhow!("recorded replay program has no task identity"))?;
                    let environment = resolve_recorded_environment(
                        identity,
                        &crate::graph::recorded_agent::RecordedAgentMetadata::default(),
                        RecordedEnvironmentRequest {
                            pinch_image,
                            tool_image,
                            is_scenario: standard_scenario,
                            lifecycle,
                            command_timeout,
                            allow_host_tools,
                        },
                    )
                    .map_err(anyhow::Error::from)
                    .with_context(|| {
                        format!(
                            "resolving recorded-agent environment for {:?}",
                            identity.task_id
                        )
                    })?;
                    program.environment = Some(environment.to_spec().map_err(anyhow::Error::from)?);
                }
            }
            if let Some(corpus) = strict_corpus.as_ref() {
                // The staged local SWE-Bench tree is one dataset-level directory
                // (`replay_root/testbed`), not a per-task one: the recording
                // schema carries no per-task workspace, and the fixture layout is
                // a single `testbed`. Stage it on the first local SWE-Bench task
                // and reuse the content-addressed spec for the rest instead of
                // walking and reading the same tree once per program.
                let mut staged_swe_testbed: Option<crate::graph::tools::WorkspaceSpec> = None;
                // PinchBench task packs are per-task, but every task in one pack
                // shares its manifest: memoize the decoded manifest by canonical
                // path so a pack-wide file is read and YAML-parsed once.
                let mut pinch_manifests: BTreeMap<PathBuf, Arc<PinchTaskPackManifest>> =
                    BTreeMap::new();
                for (program, trace) in bundle.programs.iter_mut().zip(&corpus.traces) {
                    let identity = program
                        .replay
                        .as_ref()
                        .map(|replay| &replay.identity)
                        .ok_or_else(|| anyhow!("recorded replay program has no task identity"))?;
                    let mut environment = resolve_recorded_environment(
                        identity,
                        &trace.recording.metadata,
                        RecordedEnvironmentRequest {
                            pinch_image,
                            tool_image,
                            is_scenario: standard_scenario,
                            lifecycle,
                            command_timeout,
                            allow_host_tools,
                        },
                    )
                    .map_err(anyhow::Error::from)
                    .with_context(|| {
                        format!(
                            "resolving recorded-agent environment for {:?}",
                            identity.task_id
                        )
                    })?;
                    if identity.adapter == "pinchbench" {
                        let replay_root = replay_root.ok_or_else(|| {
                            anyhow!(
                                "PinchBench task {:?} requires dataset.graph.replay_root",
                                identity.task_id
                            )
                        })?;
                        environment.workspace = stage_pinch_task_workspace(
                            replay_root,
                            &trace.recording.metadata,
                            &identity.task_id,
                            &mut store,
                            &mut pinch_manifests,
                            environment.workspace.interpreter.clone(),
                            environment.workspace.command_timeout_ns,
                        )?;
                    } else if identity.adapter == "swebench"
                        && environment.backend == ToolExecutionBackend::Local
                    {
                        let replay_root = replay_root.ok_or_else(|| {
                            anyhow!(
                                "local SWE-Bench task {:?} requires dataset.graph.replay_root",
                                identity.task_id
                            )
                        })?;
                        let mut workspace = stage_local_swe_testbed(
                            replay_root,
                            &identity.task_id,
                            environment.workspace.command_timeout_ns,
                            &mut staged_swe_testbed,
                            &mut store,
                        )?;
                        // Carry this program's resolved deadline even though the
                        // staged tree is shared, so a per-task deadline change
                        // stays per task.
                        workspace.command_timeout_ns = environment.workspace.command_timeout_ns;
                        environment.workspace = workspace;
                    }
                    program.environment = Some(environment.to_spec().map_err(anyhow::Error::from)?);
                }
            }
        }
        // Every replay trace runs its fail-fast timing-only warmup plan
        // before the agent-run clock starts (the whole-system replay
        // record's measurement boundary) — but only where that boundary
        // applies: a tools-on replay, or a run that set
        // `dataset.graph.warmup_passes` explicitly (`aiperf eval replay`
        // always sets it). Request-only profile replays keep their exact
        // recorded wire counts and never run a warmup they did not ask for.
        // The eval_run arm attaches its own per-trial plan at binding time.
        let wants_warmup = execute_tools
            || self
                .graph
                .as_ref()
                .and_then(|graph| graph.warmup_passes)
                .is_some();
        if wants_warmup {
            attach_replay_timing_warmups(
                &mut bundle.programs,
                warmup_passes,
                self.streaming,
                tokenizer,
                &mut store,
            )?;
        }
        bundle.segments = Arc::new(store.freeze()?);
        ensure!(
            !bundle.programs.is_empty(),
            "recorded-agent graph input contains no root traces"
        );
        ensure!(
            bundle.metadata.format == expected_format,
            "recorded-agent adapter {expected_format:?} returned bundle format {:?}",
            bundle.metadata.format
        );
        for warning in &bundle.metadata.warning_facts {
            tracing::warn!(
                warning_code = %warning.code,
                warning_context = ?warning.context,
                "recorded-agent graph input warning"
            );
        }
        let recorded_agent_manifest_digest = strict_corpus
            .as_ref()
            .and_then(|corpus| corpus.manifest_digest.clone());
        // The declared hardware description joins the checkpoint's resume
        // identity for pass-through sources (an eval-run binding carries its
        // own topology facts).
        if let Some(hardware) = self
            .graph
            .as_ref()
            .and_then(|graph| graph.hardware.as_ref())
        {
            for program in bundle.programs.iter_mut() {
                if let Some(replay) = program.replay.as_mut() {
                    replay.comparability_annotations.insert(
                        "topology_hardware".into(),
                        serde_json::Value::String(hardware.clone()),
                    );
                }
            }
        }
        let cache_bust_target = recorded_agent_cache_bust_target(
            self.graph.as_ref().and_then(|graph| graph.cache_isolation),
        )?;
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: fallback_max_tokens,
            allow_dataset_wrap: false,
            t_star_window: TStarWindow::default(),
            cache_bust_target,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest,
            catalog: None,
            lazy_recipe: None,
            refusal_set: GraphRefusalSet::Unchecked,
        })
    }

    /// Lower a Hermès/EXO request-only recording into one graph trace per call.
    ///
    /// Option validation runs before source acquisition, so tool or
    /// environment configuration the request-only route cannot honor never
    /// reaches the source or endpoint. With a controller-planned digest the
    /// corpus is verified from the same acquisition that is lowered, so no
    /// later re-read can substitute different bytes.
    fn prepare_request_only_replay(
        &self,
        source_format: RecordedAgentSourceFormat,
        expected_corpus_digest: Option<RecordedCorpusDigest>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.validate_request_only_options()?;
        let fallback_max_tokens = self.fallback_max_tokens.unwrap_or(32_768);
        ensure!(
            fallback_max_tokens > 0,
            "agent_recording fallback_max_tokens must be positive"
        );
        let corpus = self.discover_request_only_corpus(source_format)?;
        if let Some(expected) = expected_corpus_digest {
            expected
                .verify(
                    RecordedCorpusDigest::of_hermes_corpus(&corpus),
                    &self.request_only_corpus_identity(source_format),
                )
                .map_err(|error| anyhow!(error))?;
        }
        let mut store = LayeredSegmentBuilder::new();
        let bundle = lower_hermes_request_replay_corpus(&corpus, self.streaming, &mut store)
            .map_err(anyhow::Error::from)
            .context("lowering Hermès/EXO request replay input")?;
        let cache_bust_target = recorded_agent_cache_bust_target(
            self.graph.as_ref().and_then(|graph| graph.cache_isolation),
        )?;
        Ok(PreparedRunnerGraphInput {
            bundle,
            remote_provenance: None,
            random_seed: None,
            default_output_tokens: fallback_max_tokens,
            allow_dataset_wrap: false,
            t_star_window: TStarWindow::default(),
            cache_bust_target,
            cache_bust_media_uuids: false,
            recorded_agent_manifest_digest: None,
            catalog: None,
            lazy_recipe: None,
            refusal_set: GraphRefusalSet::Unchecked,
        })
    }

    /// Acquire and validate a Hermès/EXO request-only corpus through the bounded
    /// no-follow acquisition boundary.
    fn discover_request_only_corpus(
        &self,
        source_format: RecordedAgentSourceFormat,
    ) -> Result<ValidatedHermesReplayCorpus> {
        let replay_root = self
            .graph
            .as_ref()
            .and_then(|graph| graph.replay_root.as_deref())
            .or(self.replay_root.as_deref());
        let corpus = discover_hermes_request_replay_input(replay_root, &self.path)
            .map_err(anyhow::Error::from)
            .context("discovering Hermès/EXO request replay input")?;
        match source_format {
            RecordedAgentSourceFormat::Hermes => ensure!(
                corpus.exo_manifest_digest.is_none(),
                "source_format=hermes rejects EXO conversion manifests"
            ),
            RecordedAgentSourceFormat::ExoHermesSanityChecks => ensure!(
                corpus.exo_manifest_digest.is_some(),
                "source_format=exo_hermes_sanity_checks requires an EXO conversion manifest"
            ),
            _ => bail!("source_format={source_format} is not a request-only source"),
        }
        Ok(corpus)
    }

    /// Stable, content-free identity naming a request-only corpus in errors.
    fn request_only_corpus_identity(&self, source_format: RecordedAgentSourceFormat) -> String {
        format!(
            "source_format={source_format} path={:?}",
            self.path.display().to_string()
        )
    }

    fn validate_request_only_options(&self) -> Result<()> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| anyhow!("request-only replay requires dataset.graph"))?;
        ensure!(
            !self.execute_tools && !graph.execute_tools,
            "request-only source_format={} rejects execute_tools",
            graph.source_format
        );
        ensure!(
            !self.standard_scenario,
            "request-only source_format={} rejects standard_scenario",
            graph.source_format
        );
        for (field, is_present) in [
            ("tool_image", graph.tool_image.is_some()),
            ("pinch_image", graph.pinch_image.is_some()),
            (
                "command_timeout_seconds",
                graph.command_timeout_seconds.is_some(),
            ),
            ("include_subagents", graph.include_subagents.is_some()),
            // The per-trace timing warmup is a graph-replay construct; the
            // direct request-replay route never lowers one, so an authored
            // count must refuse rather than silently no-op.
            ("warmup_passes", graph.warmup_passes.is_some()),
            // The direct route sends each recorded call body verbatim and has
            // no conversation-level system carrier; an authored prompt must
            // refuse rather than silently no-op.
            ("system_prompt", self.system_prompt.is_some()),
        ] {
            ensure!(
                !is_present,
                "request-only source_format={} rejects {field}",
                graph.source_format
            );
        }
        ensure!(
            graph.container_stop_timeout_seconds == 5.0,
            "request-only source_format={} rejects container_stop_timeout_seconds",
            graph.source_format
        );
        ensure!(
            graph.session_close_grace_seconds == 1.0,
            "request-only source_format={} rejects session_close_grace_seconds",
            graph.source_format
        );
        Ok(())
    }
}

fn is_request_replay_source(source_format: RecordedAgentSourceFormat) -> bool {
    matches!(
        source_format,
        RecordedAgentSourceFormat::Hermes | RecordedAgentSourceFormat::ExoHermesSanityChecks
    )
}

/// Select the configuration-only imported-session acquisition request for one graph dataset.
pub fn selected_imported_agent_request(
    dataset: &Value,
) -> Result<Option<ImportedAgentSelectionRequest>> {
    let input: RecordedAgentDatasetInput = serde_json::from_value(dataset.clone())
        .context("decoding recorded-agent input for imported-session selection")?;
    input.imported_selection_request()
}

/// Select the imported-session acquisition request for one typed config
/// dataset, or `None` when the dataset is not an `agent_recording` selection.
///
/// The single owner of the imported-session custody predicate. The controller
/// plans authenticated delivery from this answer and pins Auto ATIF in the
/// typed distributed run before the worker evaluates the same predicate, so
/// worker-local source contents cannot change the custody decision.
pub fn selected_dataset_imported_agent_request(
    dataset: &aiperf_core::config::model::dataset::Dataset,
) -> Result<Option<ImportedAgentSelectionRequest>> {
    use aiperf_core::config::model::dataset::Dataset;
    let format = match dataset {
        Dataset::Synthetic(_) | Dataset::AgentTasks(_) => return Ok(None),
        Dataset::File(dataset) => dataset.format.as_deref(),
        Dataset::Public(dataset) => Some(dataset.format.as_str()),
    };
    if format != Some("agent_recording") {
        return Ok(None);
    }
    let value = serde_json::to_value(dataset)
        .context("serializing typed graph dataset for the graph-input adapter")?;
    selected_imported_agent_request(&value)
}

/// Pin a content-detected Auto ATIF selection in the typed distributed run.
///
/// The controller has already proved the authored JSON is ATIF when this
/// returns `true`. Carrying that resolution to the worker prevents its custody
/// decision from depending on a second read of an authored path that may be
/// replaced or absent after controller acquisition. Auto JSONL needs no pin:
/// its extension selects import without inspecting the worker-local contents.
pub fn pin_dataset_auto_atif_source_format(
    dataset: &mut aiperf_core::config::model::dataset::Dataset,
) -> Result<bool> {
    use aiperf_core::config::model::dataset::{Dataset, RecordedAgentSourceFormat};
    if selected_dataset_imported_agent_request(dataset)?.is_none() {
        return Ok(false);
    }
    let Dataset::File(file) = dataset else {
        return Ok(false);
    };
    let is_auto = file
        .graph
        .as_ref()
        .is_none_or(|graph| graph.source_format == RecordedAgentSourceFormat::Auto);
    let is_json = file.path.as_deref().is_some_and(|path| {
        std::path::Path::new(path)
            .extension()
            .is_some_and(|extension| extension == "json")
    });
    if !is_auto || !is_json {
        return Ok(false);
    }
    file.graph
        .get_or_insert_with(Default::default)
        .source_format = RecordedAgentSourceFormat::HarborAtif;
    Ok(true)
}

/// Stage the one dataset-level local SWE-Bench testbed tree.
///
/// `replay_root/testbed` is a single shared tree, not a per-task one: the
/// recording schema carries no per-task workspace and the fixture layout is one
/// `testbed`. Stage it on the first local SWE-Bench task and hand the same
/// content-addressed spec to every later one, instead of walking and reading the
/// identical directory once per program.
fn stage_local_swe_testbed(
    replay_root: &Path,
    task_id: &str,
    command_timeout_ns: u64,
    staged: &mut Option<crate::graph::tools::WorkspaceSpec>,
    store: &mut LayeredSegmentBuilder,
) -> Result<crate::graph::tools::WorkspaceSpec> {
    if let Some(staged) = staged.as_ref() {
        return Ok(staged.clone());
    }
    let workspace = WorkspaceTreeStager::new(&replay_root.join("testbed"), store)
        .stage(
            "/testbed",
            vec!["bash".into(), "-c".into()],
            command_timeout_ns,
        )
        .map_err(anyhow::Error::from)
        .with_context(|| format!("staging local SWE-Bench workspace for {task_id:?}"))?;
    *staged = Some(workspace.clone());
    Ok(workspace)
}

fn stage_pinch_task_workspace(
    replay_root: &std::path::Path,
    metadata: &crate::graph::recorded_agent::RecordedAgentMetadata,
    task_id: &str,
    store: &mut LayeredSegmentBuilder,
    manifests: &mut BTreeMap<PathBuf, Arc<PinchTaskPackManifest>>,
    interpreter: Vec<String>,
    command_timeout_ns: u64,
) -> Result<crate::graph::tools::WorkspaceSpec> {
    let replay_root = replay_root
        .canonicalize()
        .context("canonicalizing recorded-agent replay root for Pinch task pack")?;
    let manifest = metadata.manifest.as_deref().ok_or_else(|| {
        anyhow!("PinchBench task {task_id:?} recording metadata has no task-pack manifest")
    })?;
    let manifest = manifest
        .strip_prefix("<open-lab-root>/")
        .unwrap_or(manifest);
    let manifest_path =
        rooted_existing_path(&replay_root, std::path::Path::new(manifest), "manifest")?;
    // One pack-wide manifest serves every task in the pack; decode it once and
    // filter per task instead of re-reading and re-parsing it per program.
    let manifest = match manifests.get(&manifest_path) {
        Some(manifest) => Arc::clone(manifest),
        None => {
            let manifest_wire = fs::read(&manifest_path)
                .with_context(|| format!("reading Pinch task-pack manifest {manifest_path:?}"))?;
            let manifest: PinchTaskPackManifest = serde_yaml::from_slice(&manifest_wire)
                .with_context(|| format!("decoding Pinch task-pack manifest {manifest_path:?}"))?;
            let manifest = Arc::new(manifest);
            manifests.insert(manifest_path.clone(), Arc::clone(&manifest));
            manifest
        }
    };
    let mut matches = manifest.tasks.iter().filter(|task| task.task_id == task_id);
    let task = matches
        .next()
        .ok_or_else(|| anyhow!("Pinch task-pack manifest has no task {task_id:?}"))?;
    ensure!(
        matches.next().is_none(),
        "Pinch task-pack manifest contains duplicate task {task_id:?}"
    );
    let task_pack_root = manifest_path
        .parent()
        .ok_or_else(|| anyhow!("Pinch task-pack manifest has no parent directory"))?;
    let task_path = rooted_existing_path(task_pack_root, &task.path, "task file")?;
    let task_wire =
        fs::read(&task_path).with_context(|| format!("reading Pinch task file {task_path:?}"))?;
    let task = decode_pinch_task_file(&task_wire)
        .with_context(|| format!("decoding Pinch task file {task_path:?}"))?;
    let entries = task.workspace_files.into_iter().map(|entry| match entry {
        PinchWorkspaceFile::Literal(entry) => {
            WorkspaceEntrySource::literal(entry.path, entry.content)
        }
        PinchWorkspaceFile::Asset(entry) => {
            let source = if entry.source == "assets" || entry.source.starts_with("assets/") {
                entry.source
            } else {
                format!("assets/{}", entry.source)
            };
            WorkspaceEntrySource::asset(source, entry.dest)
        }
    });
    PinchWorkspaceStager::new(task_pack_root, store)
        .stage(entries, interpreter, command_timeout_ns)
        .map_err(anyhow::Error::from)
}

fn decode_pinch_task_file(wire: &[u8]) -> Result<PinchTaskFile> {
    let text = std::str::from_utf8(wire).context("Pinch task file is not UTF-8")?;
    let yaml = if let Some(frontmatter) = text.strip_prefix("---\n") {
        frontmatter
            .split_once("\n---")
            .map(|(yaml, _)| yaml)
            .ok_or_else(|| anyhow!("Pinch task Markdown has no closing YAML frontmatter fence"))?
    } else {
        text
    };
    serde_yaml::from_str(yaml).context("decoding Pinch task workspace frontmatter")
}

fn rooted_existing_path(
    root: &std::path::Path,
    relative: &std::path::Path,
    label: &str,
) -> Result<PathBuf> {
    ensure!(
        !relative.is_absolute()
            && relative.components().all(|component| matches!(
                component,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )),
        "Pinch task-pack {label} path {relative:?} is not root-contained"
    );
    let resolved = root
        .join(relative)
        .canonicalize()
        .with_context(|| format!("canonicalizing Pinch task-pack {label} {relative:?}"))?;
    ensure!(
        resolved.starts_with(root),
        "Pinch task-pack {label} path {relative:?} escapes its root"
    );
    Ok(resolved)
}

/// Digest of the request-only recorded corpus one dataset selects, as a
/// distributed controller plans against it.
///
/// `Ok(None)` for every dataset that is not an `agent_recording` request-only
/// (Hermès/EXO) source, so unrelated workloads carry nothing. The corpus is
/// acquired through the same bounded no-follow boundary a worker uses, so a
/// worker recomputing it over unchanged bytes agrees exactly.
pub fn recorded_corpus_digest(dataset: &Value) -> Result<Option<RecordedCorpusDigest>> {
    if dataset.get("format").and_then(Value::as_str) != Some("agent_recording") {
        return Ok(None);
    }
    let input: RecordedAgentDatasetInput = serde_json::from_value(dataset.clone())
        .context("decoding recorded-agent input for recorded corpus digest")?;
    let source_format = input
        .graph
        .as_ref()
        .map_or(RecordedAgentSourceFormat::Auto, |graph| graph.source_format);
    if !is_request_replay_source(source_format) {
        return Ok(None);
    }
    let corpus = input.discover_request_only_corpus(source_format)?;
    Ok(Some(RecordedCorpusDigest::of_hermes_corpus(&corpus)))
}

/// Finite recorded-agent replay templates prepared once by the controller.
pub struct RecordedAgentWorkerGroupAssignmentPlan {
    template_trace_ids: Vec<String>,
    task_templates: BTreeMap<String, crate::graph::replay::ReplayTaskFacts>,
    phase_index: usize,
    session_limit: u64,
}

impl RecordedAgentWorkerGroupAssignmentPlan {
    /// Enumerate the finite recorded-agent profiling assignments for one worker group.
    pub fn assignments(
        &self,
        worker_group_id: u32,
        worker_group_count: u32,
    ) -> Result<BTreeSet<PlannedReplayTraceInstance>> {
        ensure!(
            worker_group_count > 0 && worker_group_id < worker_group_count,
            "invalid distributed graph assignment"
        );
        let mut planned = BTreeSet::new();
        let mut ordinal = u64::from(worker_group_id);
        while ordinal < self.session_limit {
            debug_assert_eq!(
                self.worker_group_for_ordinal(ordinal, worker_group_count),
                Some(worker_group_id)
            );
            let template =
                &self.template_trace_ids[ordinal as usize % self.template_trace_ids.len()];
            let trace_id = aiperf_core::model::graph::model::graph_trace_instance_id(
                template,
                Some(self.phase_index),
                ordinal,
            );
            planned.insert(
                PlannedReplayTraceInstance::new(
                    worker_group_id,
                    format!("{trace_id}::trajectory"),
                    trace_id,
                )
                .with_template_trace_id(template),
            );
            ordinal = ordinal
                .checked_add(u64::from(worker_group_count))
                .ok_or_else(|| anyhow!("distributed recorded-agent assignment ordinal overflow"))?;
        }
        Ok(planned)
    }

    /// The worker group that owns the trace instance with phase-local session
    /// `ordinal`, or `None` when this plan authors no such instance (an
    /// ordinal past the session budget).
    ///
    /// This is the one ownership rule [`Self::assignments`] enumerates, so a
    /// controller-owned issuer that pins each graph credit's
    /// `phase_credit_index` here executes exactly the per-group assignment the
    /// worker groups were told to expect.
    #[must_use]
    pub fn worker_group_for_ordinal(&self, ordinal: u64, worker_group_count: u32) -> Option<u32> {
        if worker_group_count == 0 || ordinal >= self.session_limit {
            return None;
        }
        u32::try_from(ordinal % u64::from(worker_group_count)).ok()
    }

    /// Return the authored LLM call count for one controller-authored assignment.
    pub fn expected_call_count(&self, assignment: &PlannedReplayTraceInstance) -> Result<u64> {
        self.task_facts(assignment)
            .map(|task| task.expected_call_count)
    }

    /// All admitted task templates, including tasks outside the selected session budget.
    pub fn task_templates(&self) -> &BTreeMap<String, crate::graph::replay::ReplayTaskFacts> {
        &self.task_templates
    }

    /// Resolve task identity only through the controller-authored template assignment.
    pub fn task_facts(
        &self,
        assignment: &PlannedReplayTraceInstance,
    ) -> Result<&crate::graph::replay::ReplayTaskFacts> {
        let template_trace_id = assignment.template_trace_id.as_deref().ok_or_else(|| {
            anyhow!(
                "distributed recorded-agent assignment {:?} has no template trace identity",
                assignment.trace_id
            )
        })?;
        self.task_templates.get(template_trace_id).ok_or_else(|| {
            anyhow!(
                "distributed recorded-agent assignment {:?} refers to unknown template {:?}",
                assignment.trace_id,
                template_trace_id
            )
        })
    }
}

/// Compile recorded-agent replay templates once for a distributed controller run.
///
/// The plan is built before worker groups receive START. Runtime `run_id` values are intentionally
/// unavailable here; the resulting identity is instead the resolved trace instance plus its
/// controller-selected worker group. Duration-bounded replay is refused because its terminal set is
/// not knowable before execution.
pub fn prepare_recorded_agent_worker_group_assignment_plan(
    dataset: &Value,
    phases: &[PhaseSpec],
    endpoint_id: &str,
    imported_read_set: Option<&ImportedAgentReadSet>,
    policy: GraphInputExecutionPolicy,
) -> Result<Option<RecordedAgentWorkerGroupAssignmentPlan>> {
    if dataset.get("format").and_then(Value::as_str) != Some("agent_recording") {
        return Ok(None);
    }
    let input: RecordedAgentDatasetInput = serde_json::from_value(dataset.clone())
        .context("decoding recorded-agent input for distributed assignment planning")?;
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let prepared = input.prepare(
        "agent_recording",
        endpoint_id,
        &tokenizer,
        imported_read_set,
        policy,
    )?;
    let profiling = phases
        .iter()
        .enumerate()
        .filter(|(_, phase)| !phase.common().exclude_from_results)
        .collect::<Vec<_>>();
    ensure!(
        profiling.len() <= 1,
        "distributed recorded-agent replay requires exactly one profiling phase"
    );
    let Some(&(phase_index, phase)) = profiling.first() else {
        return Ok(None);
    };
    // A request-only replay lowers to ordinary static single-call traces with
    // no recorded-agent replay tasks; it distributes as an ordinary graph.
    if prepared.bundle.is_request_replay() {
        return Ok(None);
    }
    let common = phase.common();
    ensure!(
        common.requests.is_none(),
        "distributed recorded-agent replay cannot plan a static-node requests budget"
    );
    ensure!(
        common.duration.is_none(),
        "distributed recorded-agent replay requires a finite sessions budget so the controller can author expected trace identities"
    );
    let program_count = prepared.bundle.programs.len() as u64;
    let session_limit = common
        .sessions
        .and_then(|sessions| sessions.resolve(Some(program_count)))
        .unwrap_or(program_count);
    let mut template_trace_ids = Vec::with_capacity(prepared.bundle.programs.len());
    let mut task_templates = BTreeMap::new();
    for program in &prepared.bundle.programs {
        let template_trace_id = program.profiling.trace.id.clone();
        let task = program
            .replay
            .as_ref()
            .map(crate::graph::replay::ReplayTaskFacts::from_metadata)
            .ok_or_else(|| {
                anyhow!(
                    "recorded-agent template {template_trace_id:?} has no replay call-count metadata"
                )
            })?;
        ensure!(
            task_templates
                .insert(template_trace_id.clone(), task)
                .is_none(),
            "recorded-agent graph input repeats template trace id {template_trace_id:?}"
        );
        template_trace_ids.push(template_trace_id);
    }
    ensure!(
        !template_trace_ids.is_empty(),
        "recorded-agent graph input contains no root traces"
    );
    Ok(Some(RecordedAgentWorkerGroupAssignmentPlan {
        template_trace_ids,
        task_templates,
        phase_index,
        session_limit,
    }))
}

/// Count distinct recorded conversations in a request-only replay. Per-call
/// graph programs are intentionally not session identities: multiple calls in
/// one recorded conversation share `artifact_conversation_id`, with trace ID as
/// the same fallback used by [`limit_request_replay_sessions`].
pub fn request_replay_session_count(bundle: &GraphInputBundle) -> usize {
    bundle
        .programs
        .iter()
        .map(|program| {
            program
                .profiling
                .graph
                .nodes
                .values()
                .find_map(|node| match node {
                    aiperf_core::model::graph::model::ExecutableGraphNode::Llm(llm) => llm
                        .metadata
                        .get("artifact_conversation_id")
                        .and_then(Value::as_str),
                    _ => None,
                })
                .unwrap_or(program.profiling.trace.id.as_str())
        })
        .collect::<BTreeSet<_>>()
        .len()
}

/// Keep only the per-call traces of a request-only replay's first `sessions`
/// recorded traces, in canonical order.
///
/// A request-only replay lowers every recorded call to its own graph trace,
/// so the graph runtime would otherwise count `sessions` in calls. Recorded
/// traces are identified by the record conversation each call reports.
pub fn limit_request_replay_sessions(bundle: &mut GraphInputBundle, sessions: u64) {
    let mut admitted = Vec::<String>::new();
    bundle.programs.retain(|program| {
        let conversation = program
            .profiling
            .graph
            .nodes
            .values()
            .find_map(|node| match node {
                aiperf_core::model::graph::model::ExecutableGraphNode::Llm(llm) => llm
                    .metadata
                    .get("artifact_conversation_id")
                    .and_then(Value::as_str),
                _ => None,
            })
            .unwrap_or(program.profiling.trace.id.as_str());
        if admitted.iter().any(|seen| seen == conversation) {
            return true;
        }
        if (admitted.len() as u64) < sessions {
            admitted.push(conversation.to_owned());
            return true;
        }
        false
    });
    bundle.metadata.root_count = bundle.programs.len();
    bundle.metadata.node_count = bundle.programs.len();
}

#[allow(clippy::large_enum_variant)]
enum ResolvedRecordedAgentGraphSource {
    Strict(crate::graph::recorded_agent::ValidatedRecordedAgentCorpus),
    Imported {
        source: crate::graph::recorded_agent::ImportedAgentSource,
        sessions: Vec<crate::graph::recorded_agent::ImportedAgentSession>,
    },
}

fn resolve_recorded_agent_graph_source(
    path: &Path,
    replay_root: Option<&std::path::Path>,
    source_format: RecordedAgentSourceFormat,
) -> Result<ResolvedRecordedAgentGraphSource> {
    ensure!(
        !is_request_replay_source(source_format),
        "request-only source_format={source_format} cannot be lowered to graph"
    );
    if source_format == RecordedAgentSourceFormat::MiniSweAgent {
        ensure!(
            path.extension()
                .is_none_or(|extension| extension != "jsonl"),
            "strict Mini-SWE-Agent replay rejects JSONL session sources"
        );
        return strict_recorded_agent_graph_source(path, replay_root);
    }
    strict_recorded_agent_graph_source(path, replay_root)
}

fn strict_recorded_agent_graph_source(
    path: &Path,
    replay_root: Option<&std::path::Path>,
) -> Result<ResolvedRecordedAgentGraphSource> {
    let corpus = discover_recorded_agent_input_auto(replay_root, path)
        .map_err(anyhow::Error::from)
        .context("discovering strict recorded-agent graph input")?;
    Ok(ResolvedRecordedAgentGraphSource::Strict(corpus))
}

#[async_trait(?Send)]
impl GraphInputAdapter for AIPerfTraceRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "aiperf_trace"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        let input =
            decode_recorded_graph_input(raw).context("decoding direct aiperf_trace graph input")?;
        self.load_decoded(input, context, false).await
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        _endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        let input =
            decode_recorded_graph_input(raw).context("decoding direct aiperf_trace graph input")?;
        self.load_decoded(input, context, policy.suppress_preparation_timing)
            .await
    }
}

impl AIPerfTraceRunnerGraphInputAdapter {
    async fn load_decoded(
        &self,
        input: RecordedDatasetInput,
        context: &GraphInputContext<'_>,
        suppress_preparation_timing: bool,
    ) -> Result<PreparedRunnerGraphInput> {
        let mut prepared = match input {
            RecordedDatasetInput::File(input) => {
                prepare_recorded_file(input, self.format(), context)?
            }
            RecordedDatasetInput::Public(input) => {
                prepare_recorded_public(input, self.format(), context, &self.acquisition)?
            }
        };
        prepared.input.suppress_preparation_timing = suppress_preparation_timing;
        let random_seed = prepared.random_seed;
        let default_output_tokens = prepared.default_output_tokens;
        let allow_dataset_wrap = prepared.allow_dataset_wrap;
        let t_star_window = prepared.t_star_window;
        let cache_bust_target = prepared.cache_bust_target;
        let cache_bust_media_uuids = prepared.cache_bust_media_uuids;
        let bundle = compile_aiperf_trace_input(prepared.input, context.tokenizer)
            .await
            .map_err(anyhow::Error::from)
            .context("loading and lowering native aiperf_trace graph input")?;
        finish_recorded_input(
            bundle,
            None,
            random_seed,
            default_output_tokens,
            allow_dataset_wrap,
            t_star_window,
            cache_bust_target,
            cache_bust_media_uuids,
            prepared.ignored_replay_controls,
            self.format(),
        )
    }
}

#[async_trait(?Send)]
impl GraphInputAdapter for WekaTraceRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "weka_trace"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint_with_policy(raw, context, "", GraphInputExecutionPolicy::default())
            .await
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        let mut input =
            decode_recorded_graph_input(raw).context("decoding direct WEKA graph input")?;
        let remote_provenance = materialize_recorded_remote_input(
            &mut input,
            endpoint_id,
            self.format(),
            &self.acquisition,
        )
        .await?;
        self.load_decoded_with_timing(
            input,
            context,
            None,
            policy.suppress_preparation_timing,
            remote_provenance,
        )
        .await
    }

    async fn load_for_endpoint_with_policy_timed(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    ) -> Result<PreparedRunnerGraphInput> {
        // Overriding the timed method replaces the trait default, so this
        // adapter records the shared envelope itself and nests its own
        // recorded-trace sub-phases inside it.
        let timing = timing.filter(|_| !policy.suppress_preparation_timing);
        let _load = timing.map(|recorder| recorder.span(GRAPH_INPUT_LOAD_PHASE));
        let mut input =
            decode_recorded_graph_input(raw).context("decoding direct WEKA graph input")?;
        let remote_provenance = materialize_recorded_remote_input(
            &mut input,
            endpoint_id,
            self.format(),
            &self.acquisition,
        )
        .await?;
        self.load_decoded_with_timing(
            input,
            context,
            timing,
            policy.suppress_preparation_timing,
            remote_provenance,
        )
        .await
    }
}

#[async_trait(?Send)]
impl GraphInputAdapter for DynamoTraceRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "dynamo_trace"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        let input =
            decode_recorded_graph_input(raw).context("decoding direct Dynamo graph input")?;
        self.load_decoded(input, context, false).await
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        _endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        let input =
            decode_recorded_graph_input(raw).context("decoding direct Dynamo graph input")?;
        self.load_decoded(input, context, policy.suppress_preparation_timing)
            .await
    }
}

impl WekaTraceRunnerGraphInputAdapter {
    async fn load_decoded_with_timing(
        &self,
        input: RecordedDatasetInput,
        context: &GraphInputContext<'_>,
        timing: Option<&crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
        suppress_preparation_timing: bool,
        remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    ) -> Result<PreparedRunnerGraphInput> {
        let mut prepared = match input {
            RecordedDatasetInput::File(input) => {
                prepare_recorded_file(input, self.format(), context)?
            }
            RecordedDatasetInput::Public(input) => {
                prepare_recorded_public(input, self.format(), context, &self.acquisition)?
            }
        };
        prepared.input.suppress_preparation_timing = suppress_preparation_timing;
        let random_seed = prepared.random_seed;
        let default_output_tokens = prepared.default_output_tokens;
        let allow_dataset_wrap = prepared.allow_dataset_wrap;
        let t_star_window = prepared.t_star_window;
        let cache_bust_target = prepared.cache_bust_target;
        let cache_bust_media_uuids = prepared.cache_bust_media_uuids;
        let bundle = compile_weka_trace_input_timed(prepared.input, context.tokenizer, timing)
            .await
            .map_err(anyhow::Error::from)
            .context("loading and lowering native WEKA graph input")?;
        finish_recorded_input(
            bundle,
            remote_provenance,
            random_seed,
            default_output_tokens,
            allow_dataset_wrap,
            t_star_window,
            cache_bust_target,
            cache_bust_media_uuids,
            prepared.ignored_replay_controls,
            self.format(),
        )
    }
}

#[async_trait(?Send)]
impl GraphInputAdapter for TraceLabRunnerGraphInputAdapter {
    fn format(&self) -> &'static str {
        "tracelab"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
    ) -> Result<PreparedRunnerGraphInput> {
        self.load_for_endpoint_with_policy(raw, context, "", GraphInputExecutionPolicy::default())
            .await
    }

    async fn load_for_endpoint_with_policy(
        &self,
        raw: &RawValue,
        context: &GraphInputContext<'_>,
        endpoint_id: &str,
        policy: GraphInputExecutionPolicy,
    ) -> Result<PreparedRunnerGraphInput> {
        let mut input =
            decode_recorded_graph_input(raw).context("decoding direct TraceLab graph input")?;
        let remote_provenance = materialize_recorded_remote_input(
            &mut input,
            endpoint_id,
            self.format(),
            &self.acquisition,
        )
        .await?;
        let mut prepared = match input {
            RecordedDatasetInput::File(input) => {
                prepare_recorded_file(input, self.format(), context)?
            }
            RecordedDatasetInput::Public(input) => {
                prepare_recorded_public(input, self.format(), context, &self.acquisition)?
            }
        };
        prepared.input.suppress_preparation_timing = policy.suppress_preparation_timing;
        let random_seed = prepared.random_seed;
        let default_output_tokens = prepared.default_output_tokens;
        let allow_dataset_wrap = prepared.allow_dataset_wrap;
        let t_star_window = prepared.t_star_window;
        let cache_bust_target = prepared.cache_bust_target;
        let cache_bust_media_uuids = prepared.cache_bust_media_uuids;
        let bundle = compile_tracelab_trace_input(prepared.input, context.tokenizer)
            .await
            .map_err(anyhow::Error::from)
            .context("loading and lowering native TraceLab graph input")?;
        finish_recorded_input(
            bundle,
            remote_provenance,
            random_seed,
            default_output_tokens,
            allow_dataset_wrap,
            t_star_window,
            cache_bust_target,
            cache_bust_media_uuids,
            prepared.ignored_replay_controls,
            self.format(),
        )
    }
}

impl DynamoTraceRunnerGraphInputAdapter {
    async fn load_decoded(
        &self,
        input: RecordedDatasetInput,
        context: &GraphInputContext<'_>,
        suppress_preparation_timing: bool,
    ) -> Result<PreparedRunnerGraphInput> {
        let RecordedDatasetInput::File(input) = input else {
            return Err(anyhow!(
                "dynamo_trace does not support public dataset sources"
            ));
        };
        ensure!(
            input.path.is_some(),
            "dynamo_trace product input requires a file, directory, or segmented-prefix path"
        );
        let mut prepared = prepare_recorded_file(input, self.format(), context)?;
        prepared.input.suppress_preparation_timing = suppress_preparation_timing;
        let random_seed = prepared.random_seed;
        let default_output_tokens = prepared.default_output_tokens;
        let allow_dataset_wrap = prepared.allow_dataset_wrap;
        let t_star_window = prepared.t_star_window;
        let cache_bust_target = prepared.cache_bust_target;
        let cache_bust_media_uuids = prepared.cache_bust_media_uuids;
        let bundle = compile_dynamo_trace_input(prepared.input, context.tokenizer)
            .await
            .map_err(anyhow::Error::from)
            .context("loading and lowering native Dynamo graph input")?;
        finish_recorded_input(
            bundle,
            None,
            random_seed,
            default_output_tokens,
            allow_dataset_wrap,
            t_star_window,
            cache_bust_target,
            cache_bust_media_uuids,
            prepared.ignored_replay_controls,
            self.format(),
        )
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum RecordedDatasetInput {
    File(RecordedFileInput),
    Public(PublicDatasetSpec),
}

#[derive(Deserialize)]
struct RecordedDatasetInputIdentity {
    #[serde(rename = "type")]
    input_type: String,
}

fn decode_recorded_graph_input(raw: &RawValue) -> serde_json::Result<RecordedDatasetInput> {
    let identity: RecordedDatasetInputIdentity = decode_graph_input(raw)?;
    if identity.input_type == "file" {
        return decode_graph_input(raw).map(RecordedDatasetInput::File);
    }
    decode_graph_input(raw)
}

#[cfg(not(feature = "remote-datasets"))]
fn require_graph_remote_feature(path: Option<&Path>, format: &str) -> Result<()> {
    if path.is_some_and(crate::dataset::remote_ref::is_remote_ref_path) {
        bail!(
            "remote {format} datasets require the `remote-datasets` feature; enable it or provide a local file"
        );
    }
    Ok(())
}

#[cfg(all(test, not(feature = "remote-datasets")))]
mod remote_feature_tests {
    use super::*;

    #[test]
    fn remote_graph_refusals_name_the_format_without_leaking_credentials() {
        for format in ["dag_jsonl", "weka_trace", "tracelab"] {
            let error = require_graph_remote_feature(
                Some(Path::new(
                    "https://user:secret-canary@example.invalid/data?signature=private",
                )),
                format,
            )
            .unwrap_err();
            let message = format!("{error:#}");
            assert!(message.contains("remote-datasets"), "{message}");
            assert!(message.contains(format), "{message}");
            assert!(message.contains("local file"), "{message}");
            assert!(!message.contains("secret-canary"), "{message}");
            assert!(!message.contains("signature=private"), "{message}");
            assert!(!message.contains("example.invalid"), "{message}");
        }
    }
}

async fn materialize_recorded_remote_input(
    input: &mut RecordedDatasetInput,
    endpoint_id: &str,
    format: &str,
    acquisition: &AcquisitionPolicy,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>> {
    #[cfg(feature = "remote-datasets")]
    {
        let _ = format;
        match input {
            RecordedDatasetInput::File(input) => {
                crate::input::dataset_input::materialize_remote_path(
                    &mut input.path,
                    &mut input.format,
                    &mut input.options,
                    crate::input::dataset_input::RemotePathContext {
                        // Recorded graph sources carry their own finite plan;
                        // outer admission owns any profiling-stop requirement.
                        authored_profiling_stop: true,
                        ..crate::input::dataset_input::RemotePathContext::new(
                            (!endpoint_id.is_empty()).then_some(endpoint_id),
                            input.resolved_version.as_deref(),
                            input.resolved_sha256.as_deref(),
                            acquisition,
                        )
                    },
                )
                .await
            }
            RecordedDatasetInput::Public(_) => Ok(None),
        }
    }
    #[cfg(not(feature = "remote-datasets"))]
    {
        let _ = (endpoint_id, acquisition);
        if let RecordedDatasetInput::File(input) = input {
            let _ = (&input.resolved_version, &input.resolved_sha256);
            require_graph_remote_feature(input.path.as_deref(), format)?;
        }
        Ok(None)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordedFileInput {
    #[serde(rename = "type")]
    input_type: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    path: Option<PathBuf>,
    /// Exact remote source version pinned during the parent's access stage.
    #[serde(default)]
    resolved_version: Option<String>,
    /// Content digest selected during the parent's access stage.
    #[serde(default)]
    resolved_sha256: Option<String>,
    #[serde(default)]
    records: Option<Box<RawValue>>,
    format: String,
    /// Verbatim conversation system prompt. Accepted here so a graph dataset
    /// carrying it decodes; the graph executor reads the prompt from the
    /// resolved plan, not from this source DTO.
    #[serde(default, rename = "system_prompt")]
    _system_prompt: Option<String>,
    #[serde(default)]
    weka_nested_timestamp_basis: Option<String>,
    #[serde(default = "default_sequential")]
    sampling: String,
    #[serde(default)]
    synthesis: Option<TraceSynthesisSpec>,
    #[serde(default)]
    cache_bust: Option<DatasetCacheBustSpec>,
    #[serde(default)]
    entries: Option<usize>,
    #[serde(default)]
    random_seed: Option<u64>,
    #[serde(default)]
    osl: Option<DistributionSpec>,
    #[serde(default)]
    prompts: Option<PromptSelectionSpec>,
    #[serde(default)]
    options: Map<String, Value>,
}

#[allow(clippy::too_many_arguments)]
fn finish_recorded_input(
    mut bundle: GraphInputBundle,
    remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
    random_seed: Option<u64>,
    default_output_tokens: usize,
    allow_dataset_wrap: bool,
    t_star_window: TStarWindow,
    cache_bust_target: CacheBustTarget,
    cache_bust_media_uuids: bool,
    ignored_replay_controls: Vec<IgnoredRecordedReplayControl>,
    expected_format: &str,
) -> Result<PreparedRunnerGraphInput> {
    ensure!(
        !bundle.programs.is_empty(),
        "recorded graph input contains no roots after selection"
    );
    ensure!(
        bundle.metadata.format == expected_format,
        "recorded adapter {expected_format:?} returned bundle format {:?}",
        bundle.metadata.format
    );
    for disclosure in ignored_replay_controls {
        tracing::warn!(
            code = "recorded_replay_control_ignored",
            format = expected_format,
            control = disclosure.control,
            "recorded replay control has no effect: {}",
            disclosure.message
        );
        bundle.metadata.warning_facts.push(GraphInputWarning::new(
            "recorded_replay_control_ignored",
            BTreeMap::from([
                ("format".into(), expected_format.to_owned()),
                ("control".into(), disclosure.control.to_owned()),
                ("message".into(), disclosure.message.to_owned()),
            ]),
        ));
    }
    Ok(PreparedRunnerGraphInput {
        bundle,
        remote_provenance,
        random_seed,
        default_output_tokens,
        allow_dataset_wrap,
        t_star_window,
        cache_bust_target,
        cache_bust_media_uuids,
        recorded_agent_manifest_digest: None,
        catalog: None,
        lazy_recipe: None,
        // Every recorded-trace format lowers through `validate_recorded_graph`,
        // which runs the full `validate` superset and refuses on any finding, so
        // no refused code can survive to this bundle.
        refusal_set: GraphRefusalSet::Empty,
    })
}

struct IgnoredRecordedReplayControl {
    control: &'static str,
    message: &'static str,
}

fn ignored_recorded_replay_controls(
    format: &str,
    synthesis: Option<&TraceSynthesisSpec>,
) -> Vec<IgnoredRecordedReplayControl> {
    if !matches!(format, "dynamo_trace" | "aiperf_trace") {
        return Vec::new();
    }
    let Some(synthesis) = synthesis else {
        return Vec::new();
    };
    let mut disclosures = Vec::new();
    if synthesis.use_think_time_only {
        disclosures.push(IgnoredRecordedReplayControl {
            control: "synthesis.use_think_time_only",
            message: "recorded replay timing is preserved; think-time-only scheduling is not applied",
        });
    }
    if synthesis.max_osl.is_some_and(|cap| cap > 0) {
        disclosures.push(IgnoredRecordedReplayControl {
            control: "synthesis.max_osl",
            message: "recorded output budgets and minimum-one-token normalization are preserved; the output cap is not applied",
        });
    }
    disclosures
}

struct PreparedRecordedInput {
    input: RecordedTraceInputConfig,
    ignored_replay_controls: Vec<IgnoredRecordedReplayControl>,
    random_seed: Option<u64>,
    default_output_tokens: usize,
    allow_dataset_wrap: bool,
    t_star_window: TStarWindow,
    cache_bust_target: CacheBustTarget,
    cache_bust_media_uuids: bool,
}

/// Compact insignificant JSON whitespace lexically: string contents and
/// escapes are copied verbatim and number tokens are never re-tokenized, so
/// the compaction cannot round a numeric lexeme. The byte carriers split
/// records on physical newlines, so an authored multi-line (pretty-printed)
/// row must reach them on one line.
fn compact_json_text(text: &str) -> String {
    let mut compacted = String::with_capacity(text.len());
    let mut in_string = false;
    let mut escaped = false;
    for character in text.chars() {
        if in_string {
            compacted.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
        } else if character == '"' {
            in_string = true;
            compacted.push(character);
        } else if !matches!(character, ' ' | '\t' | '\n' | '\r') {
            compacted.push(character);
        }
    }
    compacted
}

/// Preserve raw inline trace literals so recorded hash ids never pass through `Value`.
/// Exact-row byte carriage shared by every adapter with inline `records`:
/// an array of rows becomes newline-joined raw text (each row compacted to a
/// single line, authored lexemes preserved); an empty array stays an empty
/// inline source; an object keeps its whole authored text, compacted onto one
/// line, with explicit object topology. The owning random-pool loader must not
/// mistake a singleton array-derived row for an authored named-pool map.
pub fn recorded_inline_source(records: &RawValue) -> DatasetSource {
    match serde_json::from_str::<Vec<Box<RawValue>>>(records.get()) {
        Ok(rows) if rows.is_empty() => DatasetSource::Inline(Value::Array(Vec::new())),
        Ok(rows) => DatasetSource::Bytes(Bytes::from(
            rows.iter()
                .map(|row| compact_json_text(row.get()))
                .collect::<Vec<_>>()
                .join("\n"),
        )),
        Err(_) => DatasetSource::InlineObject(Bytes::from(compact_json_text(records.get()))),
    }
}

fn prepare_recorded_file(
    input: RecordedFileInput,
    expected_format: &str,
    context: &GraphInputContext<'_>,
) -> Result<PreparedRecordedInput> {
    // Direct wire validation refuses an authored trajectory window on any format
    // outside this list; the two would drift apart silently the moment a new
    // adapter routed through here, and the refusal would name a format that
    // does consume the value. Same guard style as the built-in adapter
    // inventory above.
    debug_assert!(
        TRAJECTORY_WINDOW_FORMATS.contains(&expected_format),
        "recorded graph adapter {expected_format:?} reads the t* window but is not in \
         TRAJECTORY_WINDOW_FORMATS"
    );
    ensure!(
        input.input_type == "file",
        "recorded graph input requires type=file"
    );
    ensure!(
        input
            .name
            .as_ref()
            .is_none_or(|name| !name.trim().is_empty()),
        "recorded graph dataset name must be non-empty when present"
    );
    ensure!(
        input.format == expected_format,
        "recorded graph adapter {expected_format:?} received dataset.format={:?}",
        input.format
    );
    let weka_nested_timestamp_basis = input
        .weka_nested_timestamp_basis
        .as_deref()
        .map(WekaNestedTimestampBasis::parse)
        .transpose()
        .map_err(anyhow::Error::from)?;
    ensure!(
        weka_nested_timestamp_basis.is_none() || expected_format == "weka_trace",
        "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies \
         to Weka traces; got format {expected_format}."
    );
    ensure!(
        input.path.is_some() ^ input.records.is_some(),
        "recorded graph input requires exactly one of path or records"
    );
    ensure!(
        input.sampling.eq_ignore_ascii_case("sequential"),
        "recorded graph input requires sequential root selection"
    );
    ensure!(
        input.entries != Some(0),
        "recorded graph root limit must be positive when configured"
    );
    let default_output_tokens = recorded_default_output_tokens(input.osl.as_ref())?;
    let random_seed = input.random_seed;
    note_authored_source(
        context,
        input.path.as_deref(),
        input.records.as_deref(),
        random_seed.or(context.run_random_seed),
    );
    let source = match (input.path, input.records) {
        (Some(path), None) => DatasetSource::Path(path),
        (None, Some(records)) => recorded_inline_source(&records),
        _ => bail!("a recorded graph input requires exactly one of path or records"),
    };
    let mut load = LoadConfig::new(source);
    load.options = input.options;
    let synthesis = input.synthesis;
    let ignored_replay_controls =
        ignored_recorded_replay_controls(expected_format, synthesis.as_ref());
    // TraceLab compiles through the shared WEKA compiler, which honors the
    // option; the other recorded formats have no think-time consumer.
    if matches!(expected_format, "weka_trace" | "tracelab")
        && synthesis
            .as_ref()
            .is_some_and(|value| value.use_think_time_only)
    {
        load.options
            .insert("use_think_time_only".into(), Value::Bool(true));
    }
    let cache_bust = input.cache_bust;
    let prompts = input.prompts;
    let allow_dataset_wrap = synthesis
        .as_ref()
        .and_then(|value| value.allow_dataset_wrap)
        .unwrap_or(false);
    let max_context_length = synthesis
        .as_ref()
        .and_then(|value| value.max_context_length)
        .map(usize::try_from)
        .transpose()
        .context("recorded max_context_length exceeds usize")?;
    let max_osl = synthesis
        .as_ref()
        .and_then(|value| value.max_osl)
        .map(|value| value as usize);
    // Absent synthesis → no idle-gap warp (raw recorded gaps). A present
    // TraceSynthesisSpec still defaults its field to 60s when the key is omitted.
    let idle_gap_cap_seconds = synthesis
        .as_ref()
        .and_then(|value| value.idle_gap_cap_seconds);
    // Refuse an unknown recycle strategy before the window closure runs: the
    // closure returns the window, not a `Result`, so the parse is hoisted.
    let sampling_strategy = GraphSamplingStrategy::parse(
        synthesis
            .as_ref()
            .and_then(|value| value.dataset_sampling_strategy.as_deref()),
    )?;
    // The default window collapses to `t* = 0` and full replay.
    let t_star_window = synthesis
        .as_ref()
        .map_or_else(TStarWindow::default, |value| TStarWindow {
            // Absent bounds are the `[0.0, 0.0]` sentinel: no `t*` windowing.
            start_min_ratio: value.trajectory_start_min_ratio.unwrap_or(0.0),
            start_max_ratio: value.trajectory_start_max_ratio.unwrap_or(0.0),
            random_seed: value.t_star_random_seed,
            // Resolve absent run seeds once so every recycle site shares one order.
            run_random_seed: context
                .run_random_seed
                .unwrap_or_else(|| RngRoot::new(None).derive_seed_or_entropy("dataset.sampler")),
            sampling_strategy,
        });
    let corpus = PromptCorpus::parse(
        prompts
            .as_ref()
            .and_then(|value| value.corpus.as_deref())
            .unwrap_or("coding"),
    )
    .map_err(anyhow::Error::from)?;
    let content_root_seed = context.run_random_seed.unwrap_or_else(|| {
        RngRoot::new(None).derive_seed_or_entropy("dataset.recorded_graph.content")
    });
    // `synthesis.cache_bust_target` is the recorded-graph spelling; the
    // dataset-level `cache_bust` block is the equivalent authored form.
    let cache_bust_target = CacheBustTarget::parse(
        synthesis
            .as_ref()
            .and_then(|value| value.cache_bust_target.as_deref())
            .or_else(|| {
                cache_bust
                    .as_ref()
                    .and_then(|value| value.target.as_deref())
            }),
    );
    let cache_bust_media_uuids = cache_bust.as_ref().is_some_and(|value| value.media_uuids);
    Ok(PreparedRecordedInput {
        ignored_replay_controls,
        input: RecordedTraceInputConfig {
            load,
            root_limit: input.entries,
            max_context_length,
            max_osl,
            idle_gap_cap_seconds,
            prompt_corpus: corpus,
            content_root_seed,
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis,
        },
        random_seed,
        default_output_tokens,
        allow_dataset_wrap,
        t_star_window,
        cache_bust_target,
        cache_bust_media_uuids,
    })
}

fn prepare_recorded_public(
    input: PublicDatasetSpec,
    expected_format: &str,
    context: &GraphInputContext<'_>,
    acquisition: &AcquisitionPolicy,
) -> Result<PreparedRecordedInput> {
    // Direct wire validation refuses an authored trajectory window on any format
    // outside this list; the two would drift apart silently the moment a new
    // adapter routed through here, and the refusal would name a format that
    // does consume the value. Same guard style as the built-in adapter
    // inventory above.
    debug_assert!(
        TRAJECTORY_WINDOW_FORMATS.contains(&expected_format),
        "recorded graph adapter {expected_format:?} reads the t* window but is not in \
         TRAJECTORY_WINDOW_FORMATS"
    );
    ensure!(
        !input.name.trim().is_empty(),
        "public WEKA dataset name cannot be empty"
    );
    ensure!(
        input.format == expected_format,
        "recorded graph adapter {expected_format:?} received dataset.format={:?}",
        input.format
    );
    let weka_nested_timestamp_basis = input
        .weka_nested_timestamp_basis
        .as_deref()
        .map(WekaNestedTimestampBasis::parse)
        .transpose()
        .map_err(anyhow::Error::from)?;
    ensure!(
        weka_nested_timestamp_basis.is_none() || expected_format == "weka_trace",
        "weka_nested_timestamp_basis (--weka-nested-timestamp-basis) only applies \
         to Weka traces; got format {expected_format}."
    );
    ensure!(
        input.sampling.eq_ignore_ascii_case("sequential"),
        "public WEKA graph input requires sequential root selection"
    );
    ensure!(
        input.entries != Some(0),
        "public WEKA root limit must be positive"
    );
    // Note the source before resolving the fallback so a refused `dataset.osl`
    // still leaves the failed load's timing record naming what it read, the
    // same ordering the direct public adapters apply before `prepare_public`.
    note_public_source(
        context,
        &input.name,
        input.random_seed.or(context.run_random_seed),
    );
    let default_output_tokens = recorded_default_output_tokens(input.osl.as_ref())?;
    let source = match input.source {
        PublicDatasetSourceSpec::Url { url } => DatasetSource::Url(url),
        PublicDatasetSourceSpec::HuggingFace {
            dataset,
            subset,
            split,
            revision,
        } => DatasetSource::HuggingFace {
            dataset,
            config: subset,
            split,
            max_rows: None,
            revision,
        },
        PublicDatasetSourceSpec::HuggingFaceFile { .. } => bail!(
            "public WEKA graph input {:?} cannot read a single-file Hugging Face source; \
             only the authored graph formats (dag_jsonl, conditional_graph) can",
            input.name
        ),
    };
    let mut load = LoadConfig::new(source);
    load.options = input.options;
    load.hf_route = aiperf_core::config::model::dataset::hf_route_from_env()
        .map_err(|error| anyhow!(error.to_string()))?;
    load.apply_acquisition(acquisition);
    let option_limit = load
        .options
        .remove("max_conversations")
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| anyhow!("public WEKA max_conversations must be positive"))
        })
        .transpose()?;
    let root_limit = input.entries.or(option_limit);
    if let DatasetSource::HuggingFace { max_rows, .. } = &mut load.source {
        *max_rows = root_limit;
    }
    // A synthesis block (authored via `--synthesis-*` or materialized by an
    // agentic scenario lock) carries the trajectory-start (`t*`) window, idle-gap
    // cap, and cache-bust target. Thread it here so `--public-dataset` applies the
    // same snapshot the file path does (else the scenario's t* warmup/profiling
    // clip and cache-bust silently vanish for the live HF corpora).
    let synthesis = input.synthesis;
    let ignored_replay_controls =
        ignored_recorded_replay_controls(expected_format, synthesis.as_ref());
    // TraceLab compiles through the shared WEKA compiler, which honors the
    // option; the other recorded formats have no think-time consumer.
    if matches!(expected_format, "weka_trace" | "tracelab")
        && synthesis
            .as_ref()
            .is_some_and(|value| value.use_think_time_only)
    {
        load.options
            .insert("use_think_time_only".into(), Value::Bool(true));
    }
    let cache_bust = input.cache_bust;
    let allow_dataset_wrap = synthesis
        .as_ref()
        .and_then(|value| value.allow_dataset_wrap)
        .unwrap_or(false);
    let max_context_length = synthesis
        .as_ref()
        .and_then(|value| value.max_context_length)
        .map(usize::try_from)
        .transpose()
        .context("recorded max_context_length exceeds usize")?;
    let max_osl = synthesis
        .as_ref()
        .and_then(|value| value.max_osl)
        .map(|value| value as usize);
    // Absent synthesis → no idle-gap warp (raw recorded gaps). A present
    // TraceSynthesisSpec still defaults its field to 60s when the key is omitted.
    let idle_gap_cap_seconds = synthesis
        .as_ref()
        .and_then(|value| value.idle_gap_cap_seconds);
    // Refuse an unknown recycle strategy before the window closure runs: the
    // closure returns the window, not a `Result`, so the parse is hoisted.
    let sampling_strategy = GraphSamplingStrategy::parse(
        synthesis
            .as_ref()
            .and_then(|value| value.dataset_sampling_strategy.as_deref()),
    )?;
    let t_star_window = synthesis
        .as_ref()
        .map_or_else(TStarWindow::default, |value| TStarWindow {
            // Absent bounds are the `[0.0, 0.0]` sentinel: no `t*` windowing.
            start_min_ratio: value.trajectory_start_min_ratio.unwrap_or(0.0),
            start_max_ratio: value.trajectory_start_max_ratio.unwrap_or(0.0),
            random_seed: value.t_star_random_seed,
            run_random_seed: context
                .run_random_seed
                .unwrap_or_else(|| RngRoot::new(None).derive_seed_or_entropy("dataset.sampler")),
            sampling_strategy,
        });
    // `synthesis.cache_bust_target` is the recorded-graph spelling; the
    // dataset-level `cache_bust` block is the equivalent authored form.
    let cache_bust_target = CacheBustTarget::parse(
        synthesis
            .as_ref()
            .and_then(|value| value.cache_bust_target.as_deref())
            .or_else(|| {
                cache_bust
                    .as_ref()
                    .and_then(|value| value.target.as_deref())
            }),
    );
    let cache_bust_media_uuids = cache_bust.as_ref().is_some_and(|value| value.media_uuids);
    Ok(PreparedRecordedInput {
        ignored_replay_controls,
        input: RecordedTraceInputConfig {
            load,
            root_limit,
            max_context_length,
            max_osl,
            idle_gap_cap_seconds,
            prompt_corpus: PromptCorpus::parse(
                input
                    .prompts
                    .as_ref()
                    .and_then(|value| value.corpus.as_deref())
                    .unwrap_or("coding"),
            )
            .map_err(anyhow::Error::from)?,
            content_root_seed: context.run_random_seed.unwrap_or_else(|| {
                RngRoot::new(None).derive_seed_or_entropy("dataset.recorded_graph.content")
            }),
            window_size: None,
            suppress_preparation_timing: false,
            weka_nested_timestamp_basis,
        },
        random_seed: input.random_seed,
        default_output_tokens,
        allow_dataset_wrap,
        t_star_window,
        cache_bust_target,
        cache_bust_media_uuids,
    })
}

fn recorded_default_output_tokens(osl: Option<&DistributionSpec>) -> Result<usize> {
    graph_default_output_tokens(osl, "recorded graph dataset.osl")
}

fn graph_default_output_tokens(osl: Option<&DistributionSpec>, label: &str) -> Result<usize> {
    let expected = osl
        .map(distribution)
        .transpose()?
        .map(|value| value.expected_value().ceil())
        .unwrap_or(1.0);
    checked_default_output_tokens(expected, label)
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum DagJsonlDatasetInput {
    File(DagJsonlFileInput),
    Public(PublicDatasetSpec),
}

impl DagJsonlDatasetInput {
    /// The marker the graph route places for this source
    /// ([`authored_graph_cache_bust`]). Graph-target policy only: agentic
    /// replay acquisition does not apply it.
    fn graph_cache_bust_target(&self, expected_format: &str) -> Result<CacheBustTarget> {
        let cache_bust = match self {
            Self::File(spec) => spec.cache_bust.as_ref(),
            Self::Public(spec) => spec.cache_bust.as_ref(),
        };
        authored_graph_cache_bust(expected_format, cache_bust)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DagJsonlFileInput {
    /// Source discriminator, validated against the identity dispatch.
    #[serde(rename = "type")]
    input_type: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    path: Option<PathBuf>,
    /// Exact remote source version pinned during the parent's access stage.
    #[serde(default)]
    resolved_version: Option<String>,
    /// Content digest selected during the parent's access stage.
    #[serde(default)]
    resolved_sha256: Option<String>,
    /// Inline rows retained as exact authored JSON text; the DAG compiler
    /// decodes each row from its retained wire bytes, so identifiers beyond
    /// the 64-bit JSON number domain fail closed there instead of rounding
    /// through `f64` in a `Value`.
    #[serde(default)]
    records: Option<Box<RawValue>>,
    format: String,
    /// Verbatim conversation system prompt. The graph executor reads it from
    /// the resolved plan, not from this source DTO; agentic replay takes it
    /// from here ([`DagJsonlReplayInput::system_prompt`]).
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default = "default_sequential")]
    sampling: String,
    #[serde(default)]
    synthesis: Option<TraceSynthesisSpec>,
    #[serde(default)]
    entries: Option<usize>,
    #[serde(default)]
    random_seed: Option<u64>,
    #[serde(default)]
    osl: Option<DistributionSpec>,
    #[serde(default)]
    options: Map<String, Value>,
    /// Dataset-level cache-bust policy. `dag_jsonl` agentic replay places any
    /// target; the graph routes apply [`authored_graph_cache_bust`] (only
    /// `dag_jsonl` `first_turn_prefix`) before acquisition.
    #[serde(default)]
    cache_bust: Option<DatasetCacheBustSpec>,
}

impl From<FileDatasetSpec> for DagJsonlFileInput {
    fn from(spec: FileDatasetSpec) -> Self {
        Self {
            input_type: "file".to_owned(),
            name: None,
            path: spec.path,
            resolved_version: spec.resolved_version,
            resolved_sha256: spec.resolved_sha256,
            records: spec.records,
            format: spec.format,
            system_prompt: spec.system_prompt,
            sampling: spec.sampling,
            synthesis: spec.synthesis,
            entries: spec.entries,
            random_seed: spec.random_seed,
            osl: spec.osl,
            options: spec.options,
            cache_bust: spec.cache_bust,
        }
    }
}

/// The cache-bust target an authored graph source declares.
///
/// Authored programs replay their own content, so only `dag_jsonl` accepts a
/// marker, and only the per-conversation first-turn prefix (the loop
/// scenario's lock); a warmup-isolation target or any marker on
/// `conditional_graph` fails closed rather than being dropped.
fn authored_graph_cache_bust(
    expected_format: &str,
    cache_bust: Option<&DatasetCacheBustSpec>,
) -> Result<CacheBustTarget> {
    let target = cache_bust.and_then(|spec| spec.target.as_deref());
    match target {
        None | Some("none") => Ok(CacheBustTarget::None),
        Some("first_turn_prefix") if expected_format == "dag_jsonl" => {
            Ok(CacheBustTarget::FirstTurnPrefix)
        }
        Some(other) => bail!(
            "{expected_format} graph input does not support cache_bust target {other:?}; \
             only dag_jsonl accepts first_turn_prefix"
        ),
    }
}

struct PreparedDagJsonlInput {
    input: GraphInputConfig,
    random_seed: Option<u64>,
    default_output_tokens: usize,
    sampling_strategy: GraphSamplingStrategy,
    /// Authored `dataset.synthesis.allow_dataset_wrap`, threaded to the phase
    /// admission wrap gate. Absent keeps the authored-graph default of
    /// permitting wrap; an explicit `false` must reach the gate instead of
    /// being replaced by the default.
    allow_dataset_wrap: bool,
}

impl PreparedDagJsonlInput {
    fn t_star_window(&self, run_random_seed: Option<u64>) -> TStarWindow {
        TStarWindow {
            run_random_seed: self
                .random_seed
                .or(run_random_seed)
                .unwrap_or_else(|| RngRoot::new(None).derive_seed_or_entropy("dataset.sampler")),
            sampling_strategy: self.sampling_strategy,
            ..TStarWindow::default()
        }
    }
}

/// The authored-graph loader-option allowlist: exactly the options each
/// authored compiler reads, no more and no less.
///
/// `dag_jsonl` is the only authored graph format whose compiler reads a loader
/// option: `inter_turn_delay_cap_seconds` clamps each turn's authored delay.
/// `conditional_graph` shares this DTO but its compiler
/// (`compile_conditional_graph_input_classified`) reads only `root_limit` and
/// `load.source`, so admitting the cap here would accept a flag its compiler
/// silently drops. Both authored routes — file and public — must apply this,
/// or the refusal is unreachable on the other one.
fn validate_authored_graph_options(
    expected_format: &str,
    options: &Map<String, Value>,
) -> Result<()> {
    for name in options.keys() {
        if expected_format == "conditional_graph" && name == "inter_turn_delay_cap_seconds" {
            bail!(
                "conditional_graph graph input does not support option \
                 \"inter_turn_delay_cap_seconds\" (--inter-turn-delay-cap-seconds); \
                 among authored graph formats the cap is dag_jsonl-only. \
                 Remove the cap and use conditional_graph edge anchors to author timing"
            );
        }
        ensure!(
            expected_format == "dag_jsonl" && name == "inter_turn_delay_cap_seconds",
            "{expected_format} graph input does not support option {name:?}"
        );
    }
    if let Some(delay) = options.get("inter_turn_delay_cap_seconds") {
        ensure!(
            delay
                .as_f64()
                .is_some_and(|value| value.is_finite() && value >= 0.0),
            "inter_turn_delay_cap_seconds must be finite and non-negative"
        );
    }
    Ok(())
}

/// Refuse linear trace synthesis on an authored graph source. Only
/// `allow_dataset_wrap` and the defaults the plan materializes pass; agentic
/// replay takes its mirrored trajectory window off first.
fn ensure_no_trace_synthesis(synthesis: Option<&TraceSynthesisSpec>) -> Result<()> {
    ensure!(
        synthesis.is_none_or(|spec| {
            spec.corpus.is_none()
                && spec.speedup_ratio == 1.0
                && spec.prefix_len_multiplier == 1.0
                && spec.prefix_root_multiplier == 1
                && spec.prompt_len_multiplier == 1.0
                && spec.output_len_multiplier == 1.0
                && spec.max_isl.is_none()
                && spec.max_osl.is_none()
                && !spec.use_think_time_only
                && spec.max_context_length.is_none()
                && spec.idle_gap_cap_seconds.is_none()
                && spec
                    .trajectory_start_min_ratio
                    .is_none_or(|ratio| ratio == 0.0)
                && spec
                    .trajectory_start_max_ratio
                    .is_none_or(|ratio| ratio == 0.0)
                && spec.t_star_random_seed == 0
                && spec.dataset_sampling_strategy.is_none()
                && spec.cache_bust_target.is_none()
        }),
        "direct graph input does not accept linear trace synthesis"
    );
    Ok(())
}

impl DagJsonlFileInput {
    fn validate(&self, expected_format: &str) -> Result<GraphSamplingStrategy> {
        ensure!(
            self.input_type == "file",
            "direct graph input requires type=file"
        );
        ensure!(
            self.name
                .as_ref()
                .is_none_or(|name| !name.trim().is_empty()),
            "graph dataset name must be non-empty when present"
        );
        ensure!(
            self.format == expected_format,
            "direct graph adapter {expected_format:?} received dataset.format={:?}",
            self.format
        );
        ensure!(
            self.path.is_some() ^ self.records.is_some(),
            "direct graph input requires exactly one of path or records"
        );
        let sampling_strategy = GraphSamplingStrategy::parse(Some(&self.sampling))?;
        ensure!(
            sampling_strategy != GraphSamplingStrategy::Random,
            "direct graph input requires sequential or shuffle root selection"
        );
        ensure_no_trace_synthesis(self.synthesis.as_ref())?;
        ensure!(
            self.entries != Some(0),
            "direct graph root limit must be positive when configured"
        );
        validate_authored_graph_options(expected_format, &self.options)?;
        // `dag_jsonl` checks its cache-bust policy per route: only its agentic
        // replay places a marker.
        ensure!(
            expected_format == "dag_jsonl"
                || self
                    .cache_bust
                    .as_ref()
                    .and_then(|cache_bust| cache_bust.target.as_deref())
                    .is_none_or(|target| target == "none"),
            "{expected_format} graph input places no cache-bust marker; remove cache_bust"
        );
        Ok(sampling_strategy)
    }

    fn default_output_tokens(&self) -> Result<usize> {
        graph_default_output_tokens(self.osl.as_ref(), "graph dataset.osl")
    }

    fn prepare(self, expected_format: &str) -> Result<PreparedDagJsonlInput> {
        let sampling_strategy = self.validate(expected_format)?;
        let default_output_tokens = self.default_output_tokens()?;
        let random_seed = self.random_seed;
        // Authored graphs have no recorded corpus to protect, so an absent
        // setting permits wrap by default; an explicit
        // `false` is the authored `dataset.synthesis.allow_dataset_wrap`
        // authority and must reach the phase-admission gate.
        let allow_dataset_wrap = self
            .synthesis
            .as_ref()
            .and_then(|spec| spec.allow_dataset_wrap)
            .unwrap_or(true);
        let source = match (self.path, self.records) {
            (Some(path), None) => DatasetSource::Path(path),
            // Same exact-row byte carriage as the recorded adapters: each
            // row's authored text reaches the compiler unmodified.
            (None, Some(records)) => recorded_inline_source(&records),
            _ => bail!("a DAG JSONL graph input requires exactly one of path or records"),
        };
        let mut load = LoadConfig::new(source);
        load.options = self.options;
        Ok(PreparedDagJsonlInput {
            input: GraphInputConfig {
                load,
                root_limit: self.entries,
            },
            random_seed,
            default_output_tokens,
            sampling_strategy,
            allow_dataset_wrap,
        })
    }
}

/// The acquisition-free checks of an authored public graph source, returning
/// its root limit, resolved dataset output fallback and parsed sampling strategy.
/// Shared by preparation and by static validation, which must not fetch the source.
fn validate_public(
    spec: &PublicDatasetSpec,
    expected_format: &str,
) -> Result<(Option<usize>, usize, GraphSamplingStrategy)> {
    ensure!(
        !spec.name.trim().is_empty(),
        "public graph dataset name cannot be empty"
    );
    ensure!(
        spec.format == expected_format,
        "direct graph adapter {expected_format:?} received dataset.format={:?}",
        spec.format
    );
    let sampling_strategy = GraphSamplingStrategy::parse(Some(&spec.sampling))?;
    ensure!(
        sampling_strategy != GraphSamplingStrategy::Random,
        "direct graph input requires sequential or shuffle root selection"
    );
    ensure!(
        spec.entries != Some(0),
        "direct graph root limit must be positive when configured"
    );
    let default_output_tokens =
        graph_default_output_tokens(spec.osl.as_ref(), "graph dataset.osl")?;
    let option_limit = match spec.options.get("max_conversations") {
        None => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
                .ok_or_else(|| {
                    anyhow!("public graph option max_conversations must be a positive usize")
                })?,
        ),
    };
    // `max_conversations` is a public-source bound consumed into the root
    // limit, not a loader option; every other key must clear the same
    // authored-graph allowlist the file route applies.
    let mut options = spec.options.clone();
    options.remove("max_conversations");
    validate_authored_graph_options(expected_format, &options)?;
    // Same synthesis envelope as the file route, so a public source's
    // authored window or transform is refused rather than ignored.
    ensure_no_trace_synthesis(spec.synthesis.as_ref())?;
    Ok((
        spec.entries.or(option_limit),
        default_output_tokens,
        sampling_strategy,
    ))
}

async fn prepare_public(
    spec: PublicDatasetSpec,
    expected_format: &str,
    acquisition: &AcquisitionPolicy,
) -> Result<PreparedDagJsonlInput> {
    let (root_limit, default_output_tokens, sampling_strategy) =
        validate_public(&spec, expected_format)?;
    let source = match spec.source {
        PublicDatasetSourceSpec::Url { url } => {
            ensure!(!url.trim().is_empty(), "public dataset URL cannot be empty");
            DatasetSource::Url(url)
        }
        PublicDatasetSourceSpec::HuggingFace {
            dataset,
            subset,
            split,
            revision,
        } => DatasetSource::HuggingFace {
            dataset,
            config: subset,
            split,
            // DAG vertices must be acquired as one complete program.
            max_rows: None,
            revision,
        },
        // One repository file, fetched into the shared hub cache and then read
        // exactly as the same file passed with `--input-file` would be. The
        // acquisition runs under the caller's policy: a cache-only run must not
        // reach the Hub just because this route acquires before the load itself
        // is built.
        PublicDatasetSourceSpec::HuggingFaceFile {
            dataset,
            path,
            revision,
        } => {
            ensure!(
                !dataset.trim().is_empty(),
                "public dataset Hugging Face repository cannot be empty"
            );
            let file = crate::dataset::huggingface::fetch_dataset_file_with_acquisition(
                &dataset,
                revision.as_deref(),
                &path,
                acquisition,
            )
            .await
            .with_context(|| format!("acquiring public dataset {:?}", spec.name))?;
            DatasetSource::Path(file.local_path)
        }
    };
    // Public authored graphs use the same default as file-authored graphs:
    // absence permits wrapping, while an explicit false reaches the phase gate.
    // Recorded public replay has a separate, wrap-disabled default.
    let allow_dataset_wrap = spec
        .synthesis
        .as_ref()
        .and_then(|synthesis| synthesis.allow_dataset_wrap)
        .unwrap_or(true);
    let mut load = LoadConfig::new(source);
    load.options = spec.options;
    load.options.remove("max_conversations");
    load.hf_route = aiperf_core::config::model::dataset::hf_route_from_env()
        .map_err(|error| anyhow!(error.to_string()))?;
    load.apply_acquisition(acquisition);
    Ok(PreparedDagJsonlInput {
        input: GraphInputConfig { load, root_limit },
        random_seed: spec.random_seed,
        default_output_tokens,
        sampling_strategy,
        allow_dataset_wrap,
    })
}

fn default_sequential() -> String {
    "sequential".into()
}

fn default_true() -> bool {
    true
}

/// The bound on one trajectory log read at integrity re-verification (the
/// binder's own admission bound).
const MAX_EVAL_TRAJECTORY_LOG_BYTES: u64 = 1 << 30;

/// Read one file's exact bytes through a single bounded handle (never a
/// metadata-then-read race, never an unbounded fill).
fn read_bounded_file(path: &Path, cap: u64) -> Result<Vec<u8>> {
    use std::io::Read as _;
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening {} for integrity verification", path.display()))?;
    let mut limited = file.take(cap + 1);
    let mut bytes = Vec::new();
    limited
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading {} for integrity verification", path.display()))?;
    ensure!(
        bytes.len() as u64 <= cap,
        "{} exceeds the {}-byte integrity read bound",
        path.display(),
        cap
    );
    Ok(bytes)
}

/// SHA-256 hex of one file's exact bytes, read through a single bounded
/// handle (never a metadata-then-read race, never an unbounded fill).
fn hash_bounded_file(path: &Path, cap: u64) -> Result<String> {
    Ok(sha256_hex(&read_bounded_file(path, cap)?))
}

/// SHA-256 hex of an already-read byte buffer.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest as _, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// Resolve one descriptor-declared run-relative trial directory beneath the
/// canonical run directory, refusing any escape.
fn safe_run_relative_trial_dir(run_dir: &Path, trial_dir: &str) -> Result<PathBuf> {
    let mut resolved = run_dir.to_path_buf();
    for segment in trial_dir.split('/') {
        ensure!(
            !segment.is_empty()
                && segment != "."
                && segment != ".."
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')),
            "eval_run trial directory {trial_dir:?} has an unsafe segment"
        );
        resolved.push(segment);
    }
    ensure!(
        resolved.starts_with(run_dir),
        "eval_run trial directory {trial_dir:?} escapes the run directory"
    );
    Ok(resolved)
}

/// The constant timing-warmup prompt, serialized and tokenized once per run.
///
/// Every replay trace sends the same `{"role":"user","content":"ping"}` warmup,
/// so its exact wire bytes and authoritative token ids are built once and
/// reused. Only the content-addressed interning is per store: the eval-run arm
/// opens a fresh arena per trial, so it interns the same prompt bytes there.
struct WarmupPrompt {
    wire: Bytes,
    tokens: Vec<u32>,
    token_count: u64,
}

impl WarmupPrompt {
    fn build(tokenizer: &dyn TextTokenizer) -> Result<Self> {
        let wire = Bytes::from(serde_json::to_vec(&serde_json::json!({
            "role": "user",
            "content": "ping",
        }))?);
        let text = std::str::from_utf8(&wire).context("warmup prompt wire is UTF-8")?;
        let tokens = tokenizer.encode(text).map_err(|error| {
            anyhow!("could not tokenize the eval replay warmup prompt: {error}")
        })?;
        let token_count = u64::try_from(tokens.len())?;
        Ok(Self {
            wire,
            tokens,
            token_count,
        })
    }

    /// Intern this prompt's exact bytes into `store`, returning its handle.
    fn intern(
        &self,
        store: &mut LayeredSegmentBuilder,
    ) -> Result<aiperf_core::model::exchange::endpoint::Handle> {
        store
            .intern_message("user", &self.wire, &self.tokens)
            .map_err(|error| anyhow!("could not intern the eval replay warmup prompt: {error}"))
    }
}

/// Build the per-task warmup plan for eval run replay: `passes` fail-fast,
/// timing-only requests with a synthetic prompt, chained so each pass warms
/// the endpoint the next measured call relies on. The warmup consumes no
/// recorded assistant response, runs before the agent-run clock starts, and
/// its records stay out of the profiling partition. A failure fails the
/// trial before any measured work (single trial, no retries).
fn eval_replay_warmup_plan(
    trace_id: &str,
    passes: u32,
    streaming: bool,
    prompt: &WarmupPrompt,
    handle: aiperf_core::model::exchange::endpoint::Handle,
    store: &mut LayeredSegmentBuilder,
) -> Result<aiperf_core::model::graph::model::GraphTracePlan> {
    use aiperf_core::segment_store::SegmentStore;
    use {
        aiperf_core::model::graph::model::ChannelSpec,
        aiperf_core::model::graph::model::ChannelType,
        aiperf_core::model::graph::model::END_NODE_ID,
        aiperf_core::model::graph::model::ExecutableGraphNode,
        aiperf_core::model::graph::model::GraphRecord, aiperf_core::model::graph::model::LlmNode,
        aiperf_core::model::graph::model::ReducerName,
        aiperf_core::model::graph::model::START_NODE_ID,
        aiperf_core::model::graph::model::StaticEdge,
        aiperf_core::model::graph::model::TraceRecord,
    };
    use {
        aiperf_core::segment_store::program::ProgramBuilder,
        aiperf_core::segment_store::program::PromptItem,
    };

    const WARMUP_NODE_ID: &str = "warmup_llm";
    let token_count = prompt.token_count;
    let mut programs = ProgramBuilder::new();
    let program = programs.node(
        None,
        &[PromptItem::Seg(store.view(handle)?)],
        token_count,
        0,
        store,
    )?;
    let mut graph = GraphRecord {
        programs: programs.finish(),
        ..GraphRecord::default()
    };
    let edge = |source: &str, target: &str| StaticEdge {
        source: source.into(),
        target: target.into(),
        delay_after_predecessor_us: None,
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    };
    // One node per pass, chained START -> warmup -> ... -> END so the passes
    // run in order before the measured trace. The first pass keeps the bare
    // `warmup_llm` id; later passes suffix the pass number.
    let mut predecessor = START_NODE_ID.to_owned();
    for pass in 0..passes.max(1) {
        let node_id = if pass == 0 {
            WARMUP_NODE_ID.to_owned()
        } else {
            format!("{WARMUP_NODE_ID}_{pass}")
        };
        Arc::make_mut(&mut graph.state).insert(
            format!("{node_id}_output"),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(
            node_id.clone(),
            ExecutableGraphNode::Llm(LlmNode {
                output: format!("{node_id}_output"),
                streaming,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens: Some(1),
                program,
                request: None,
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: BTreeMap::from([(
                    "purpose".into(),
                    Value::String("timing_only_warmup".into()),
                )]),
            }),
        );
        graph.edges.push(edge(&predecessor, &node_id));
        predecessor = node_id;
    }
    graph.edges.push(edge(&predecessor, END_NODE_ID));
    Ok(aiperf_core::model::graph::model::GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: format!("{trace_id}::warmup"),
            graph_ref: None,
            initial_state: BTreeMap::new(),
        },
        arrival_offset_ns: None,
    })
}

/// The configured per-trace timing-warmup pass count: absent means the
/// single measurement-boundary pass. An authored zero is refused — the
/// boundary warmup cannot be disabled, it can only be lengthened.
fn recorded_agent_warmup_passes(graph: Option<&RecordedAgentGraphConfig>) -> Result<u32> {
    let passes = graph.and_then(|graph| graph.warmup_passes).unwrap_or(1);
    ensure!(
        passes > 0,
        "dataset.graph.warmup_passes must be at least 1: every replay trace runs the \
         measurement-boundary timing warmup (omit the field for the single default pass)"
    );
    Ok(passes)
}

/// Attach the per-trace warmup plan every replay trace runs before its
/// agent-run clock starts (the whole-system replay record's measurement
/// boundary): the passes consume no recorded response and stay out of the
/// measured wall, for strict corpora and imported sessions alike, with or
/// without tool execution. `passes` is `dataset.graph.warmup_passes`
/// (`aiperf eval replay --warmup-passes`), validated nonzero by
/// [`recorded_agent_warmup_passes`].
fn attach_replay_timing_warmups(
    programs: &mut [aiperf_core::model::graph::model::GraphTraceProgram],
    passes: u32,
    streaming: bool,
    tokenizer: &dyn TextTokenizer,
    store: &mut LayeredSegmentBuilder,
) -> Result<()> {
    // The prompt is identical for every trace: serialize and tokenize it once,
    // and intern it on the first replay trace instead of once per program.
    let prompt = WarmupPrompt::build(tokenizer)?;
    let mut handle = None;
    for program in programs.iter_mut() {
        if program.replay.is_some() {
            let handle = match handle {
                Some(handle) => handle,
                None => {
                    let interned = prompt.intern(store)?;
                    handle = Some(interned);
                    interned
                }
            };
            program.warmup = Some(
                eval_replay_warmup_plan(
                    &program.profiling.trace.id,
                    passes,
                    streaming,
                    &prompt,
                    handle,
                    store,
                )
                .with_context(|| format!("warming trace {}", program.profiling.trace.id))?,
            );
        }
    }
    Ok(())
}

/// Build one trial's restored environment spec: the descriptor's resolved
/// recipe with this run's lifecycle deadlines, staging the workspace tree
/// when the trial carries one.
fn eval_run_environment_spec(
    trial: &aiperf_core::config::model::dataset::EvalRunReplayTrial,
    lifecycle: ContainerLifecycleBounds,
    command_timeout: CommandTimeoutOverride,
    store: &mut LayeredSegmentBuilder,
) -> Result<aiperf_core::model::graph::driver::TraceEnvironmentSpec> {
    let mut environment: crate::graph::tools::ResolvedTraceEnvironment =
        crate::graph::tools::ResolvedTraceEnvironment::deserialize(&trial.environment)
            .context("eval_run trial environment is not a resolved recipe")?;
    environment.lifecycle = lifecycle;
    if let Some(timeout_ns) = trial
        .environment
        .get("workspace")
        .and_then(|workspace| workspace.get("command_timeout_ns"))
        .and_then(Value::as_u64)
    {
        environment.workspace.command_timeout_ns = command_timeout.resolve(timeout_ns);
    }
    if let Some(source) = &trial.workspace_source {
        let staged = WorkspaceTreeStager::new(Path::new(source), store)
            .stage(
                environment.workspace.workdir.clone(),
                environment.workspace.interpreter.clone(),
                environment.workspace.command_timeout_ns,
            )
            .context("eval_run trial workspace failed to stage")?;
        environment.workspace = staged;
    }
    environment.to_spec().map_err(anyhow::Error::from)
}

#[cfg(test)]
pub(crate) mod tests;
