// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed, source-neutral authoring plan for native profile runs.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use aiperf_core::config::authoring::source::{Layer, OpSource, Spelling};

// Re-exported so the generated logging section names its resolved wire type.
pub(crate) use aiperf_core::config::logging::Logging;
pub(crate) use aiperf_core::config::model::artifacts::Artifacts;
use aiperf_core::config::model::config::{
    BenchmarkConfig, DEFAULT_TRAJECTORY_START_MAX_RATIO, DEFAULT_TRAJECTORY_START_MIN_RATIO,
    Metadata,
};
// Re-exported so generated canonical option fragments can name the resolved
// owner type through `crate::canonical_plan::Accuracy`.
pub(crate) use aiperf_core::config::model::config::Accuracy;
use aiperf_core::config::model::content_server::ContentServerConfig;
use aiperf_core::config::model::dataset::{
    AudioSpec, CacheBust, CacheBustTarget, ContextMode, Dataset, Distribution, ImageSpec,
    PrefixPrompts, Prompts, Rankings, Sampling, Synthetic, VideoSpec,
};
use aiperf_core::config::model::dataset_stream::{DatasetStreams, ShadowReplay};
use aiperf_core::config::model::endpoint::EndpointType;
// Re-exported so generated canonical option fragments can name the resolved
// owner types through `crate::canonical_plan::{ResetKvCacheConfig,
// ServerProfilerConfig}`.
pub(crate) use aiperf_core::config::model::endpoint::{ResetKvCacheConfig, ServerProfilerConfig};
// Re-exported so generated canonical option fragments can name the resolved
// owner type through `crate::canonical_plan::Endpoint`.
pub(crate) use aiperf_core::config::model::endpoint::Endpoint;
use aiperf_core::config::model::export::{
    ConsoleMetricMeta, ConsoleTxt, Export, GenaiPerf, ParquetExport, ServerMetricsExport,
    console_export_width,
};
// Re-exported so generated canonical option fragments can name the resolved
// owner types through `crate::canonical_plan::{MlflowExport, OtelExport,
// WandbExport}`.
pub(crate) use aiperf_core::config::model::export::{MlflowExport, OtelExport, WandbExport};
// Re-exported so generated canonical option fragments can name the resolved
// owner type through `crate::canonical_plan::Metrics`.
pub(crate) use aiperf_core::config::model::metrics::Metrics;
use aiperf_core::config::model::models::{ModelItem, ModelStrategy, Models};
use aiperf_core::config::model::phase::{
    Cancellation, Phase, PhaseCommon, PhaseKind, PhaseRole, PhaseSessions, Ramp, infer_phase_role,
};
use aiperf_core::config::model::rate_series::RateSeries;
use aiperf_core::config::model::run::{BenchmarkRun, PlannedReplayTrace, VariationSpec};
// Re-exported so generated canonical option fragments can name the resolved
// owner type through `crate::canonical_plan::Runtime`.
pub(crate) use aiperf_core::config::model::runtime::Runtime;
// Re-exported so the generated server_metrics canonical option fragment can
// name the resolved owner type through `crate::canonical_plan::ServerMetricsConfig`.
use crate::dataset::DatasetProbe;
use crate::dataset::loaders::LoaderRegistry;
use crate::dataset::loaders::format_resolution::{
    DatasetFormatResolution, resolve_graph_dataset_formats,
};
use crate::static_validation::RunRole;
pub(crate) use aiperf_core::config::model::telemetry::ServerMetricsConfig;
use aiperf_core::config::model::telemetry::{GpuTelemetryConfig, NetworkLatencyConfig};
use aiperf_core::config::model::tokenizer::Tokenizer;
use aiperf_core::config::model::transport::{DryRunConfig, Transport};
use aiperf_core::config::validate::{IMPLICIT_TIMING_FORMATS, validate};
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::{CATALOG, MetricFlags};
use aiperf_core::model::report::export_config::DEFAULT_CONSOLE_TITLE;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::protocol::runner_v2::{PROTOCOL_V2, RunRequestV2};
use aiperf_core::registry::descriptor::{PLUGIN_DESCRIPTORS, PluginDescriptor, PluginFamily};
use aiperf_core::registry::registry_option::RegistryOptionValidation;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

use crate::resolve::options::canonical_options::runtime::RuntimeOp;
use crate::resolve::options::config::values::read_first_trace_record;

// Re-exported so generated canonical option fragments can construct authored
// values through `crate::canonical_plan` sibling paths.
use aiperf_core::config::authoring::value::AuthoredValue;

/// A typed root-owned node. Config supplies a base node and an explicit CLI
/// replacement may replace that root; field-owned sections below do not use
/// root replacement for ordinary flags.
#[derive(Clone, Debug)]
pub struct RootNode<T> {
    pub(crate) config: Option<T>,
    pub cli: Option<T>,
}

impl<T> Default for RootNode<T> {
    fn default() -> Self {
        Self {
            config: None,
            cli: None,
        }
    }
}

impl<T> RootNode<T> {
    fn resolve(self, default: impl FnOnce() -> T) -> T {
        self.cli.or(self.config).unwrap_or_else(default)
    }

    fn resolve_optional(self) -> Option<T> {
        self.cli.or(self.config)
    }
}

/// Field-level model owner. Changing model items does not reset the YAML
/// selection strategy, and changing the strategy does not reset model items.
/// Both surfaces author per-field operations onto the two slots.
#[derive(Clone, Debug, Default)]
pub(crate) struct PartialModels {
    pub(crate) strategy: AuthoredValue<ModelStrategy>,
    pub(crate) items: AuthoredValue<Vec<ModelItem>>,
}

/// Field operations accepted by the endpoint owner.
#[derive(Clone, Debug)]
pub enum EndpointOverlay {
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::endpoint::EndpointOp),
    Urls(AuthoredValue<Vec<String>>),
    Type(AuthoredValue<EndpointType>),
    Headers(aiperf_core::model::exchange::headers::HeaderList),
    /// `--extra-inputs`: the parsed extras, whose `payload_template` lift
    /// materialization applies against the resolved endpoint type.
    CliExtra(serde_json::Map<String, Value>),
    /// An authored hook policy; `None` is an authored `false`.
    ResetKvCache(Option<ResetKvCacheConfig>),
    /// An authored hook policy; `None` is an authored `false`.
    ServerProfiler(Option<ServerProfilerConfig>),
    /// The SageMaker routing section, carrying exactly the fields the user
    /// authored (CLI `--sagemaker-*` flags via `sagemaker_cli_overlays`).
    /// The per-field merge in `materialize_endpoint` lets CLI-authored
    /// members override the YAML section member-by-member.
    SageMaker(aiperf_core::model::exchange::endpoint::SageMakerRouting),
    /// The Config v2 `template` section: the request body and the response
    /// field it reads (wire's separate top-level `template` and
    /// `response_field`).
    Template {
        body: String,
        response_field: String,
    },
    /// The Config v2 `extra` map, replacing the request-body extras; a later
    /// `--extra-inputs` deep-merges over it.
    Extra(serde_json::Map<String, Value>),
}

/// The oracle's CLI-over-YAML merge for free-form endpoint maps
/// (`deep_merge`): recurse when both sides
/// carry an object AND the override object is non-empty; otherwise the
/// override replaces — scalars, lists wholesale ("not concatenated"), and
/// an empty object (so `'{"k": {}}'` clears `k`). The oracle's snake→camel
/// key remap is deliberately NOT ported: every authored key reaches the server under its own spelling.
fn deep_merge_endpoint_maps(
    base: &mut serde_json::Map<String, serde_json::Value>,
    overlay: serde_json::Map<String, serde_json::Value>,
) {
    for (key, value) in overlay {
        match (base.get_mut(&key), value) {
            (Some(serde_json::Value::Object(existing)), serde_json::Value::Object(overlay))
                if !overlay.is_empty() =>
            {
                deep_merge_endpoint_maps(existing, overlay);
            }
            (_, value) => {
                base.insert(key, value);
            }
        }
    }
}

/// Endpoint base plus ordered, typed field operations.
#[derive(Clone, Debug, Default)]
pub(crate) struct PartialEndpoint {
    pub(crate) overlays: Vec<EndpointOverlay>,
}

/// Field-level tokenizer owner. `name` is the auto-capable acquisition field.
#[derive(Clone, Debug)]
pub(crate) struct PartialTokenizer {
    pub(crate) config: Option<Tokenizer>,
    pub(crate) name: AuthoredValue<Option<String>>,
    pub(crate) revision: AuthoredValue<String>,
    pub(crate) trust_remote_code: AuthoredValue<bool>,
    pub(crate) apply_chat_template: AuthoredValue<bool>,
    pub(crate) server_url: AuthoredValue<Option<String>>,
}

impl Default for PartialTokenizer {
    fn default() -> Self {
        Self {
            config: None,
            name: AuthoredValue::Absent,
            revision: AuthoredValue::Absent,
            trust_remote_code: AuthoredValue::Absent,
            apply_chat_template: AuthoredValue::Absent,
            server_url: AuthoredValue::Absent,
        }
    }
}

/// Field-level telemetry owner. Detection controls only `enabled`, preserving
/// every explicitly configured sibling in the telemetry node.
#[derive(Clone, Debug)]
pub(crate) struct PartialTelemetry<T> {
    pub(crate) config: Option<T>,
    pub(crate) enabled: AuthoredValue<bool>,
}

impl<T> Default for PartialTelemetry<T> {
    fn default() -> Self {
        Self {
            config: None,
            enabled: AuthoredValue::Absent,
        }
    }
}

/// A dataset target. `Only` is deliberately strict and becomes ambiguous as
/// soon as Config-v2 contains more than one dataset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DatasetSelector {
    Only,
    #[cfg(test)]
    Index(usize),
}

/// A field operation against one selected dataset node.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // Overlays are short-lived typed mutations, not retained queues.
pub enum DatasetOverlay {
    Replace(Dataset),
    /// Fill an omitted remote format only for the exact source whose manifest
    /// was resolved. Preserve every authored field, including an explicit format.
    ResolvedRemoteFormat {
        source: String,
        format: String,
    },
    /// Resolved entry count plus its author-intent sentinel (pinned only for
    /// public datasets; synthetic/file datasets carry entries alone).
    Entries(Option<u32>, Option<bool>),
    SyntheticInputLength(Distribution),
    PromptCorpus(Option<String>),
    SystemPrompt(String),
    CacheBust(Option<CacheBust>),
    /// Field-specific media UUID enablement that preserves an authored target.
    CacheBustMediaUuids(bool),
    /// `--seq-dist` over an authored synthetic dataset: the raw authored
    /// grammar, parsed at materialization with the same helper the CLI-only
    /// fill uses.
    SyntheticSequenceDistribution(String),
    SyntheticPromptBatchSize(u32),
    /// `--isl-block-size` over an authored dataset: the hash-block size a
    /// prompt's `hash_ids` are reconstructed at. Synthetic datasets carry it as
    /// `prompts.block_size`; file datasets carry it as the loader option
    /// `block_size` (the same place the document's `blockSize` lands), which is
    /// what a `random_pool` or hash-id trace loader reads to partition the
    /// recorded input length into cache blocks.
    PromptBlockSize(u32),
    SyntheticPrefixPrompts(PrefixPrompts),
    SyntheticRandomRangeRatio(aiperf_core::config::model::random_range::RandomRangeRatioInput),
    SyntheticRandomCorpusStyle(aiperf_core::config::model::random_range::RandomCorpusStyle),
    SyntheticPrefixReuseFraction(f64),
    SyntheticPrefixReuseRatio(f64),
    OutputLength(Option<Distribution>),
    Sampling(Sampling),
    ContextMode(Option<ContextMode>),
    SyntheticAudio(AudioOverlay),
    SyntheticVideo(VideoOverlay),
    SyntheticRankings(Rankings),
    SyntheticImage(ImageOverlay),
    SyntheticTurnDelay {
        mean: Option<f64>,
        stddev: Option<f64>,
    },
    SyntheticTurnDelayRatio(f64),
    SyntheticTurns {
        mean: Option<f64>,
        stddev: Option<f64>,
    },
    InterTurnDelayCapSeconds(f64),
    WekaNestedTimestampBasis(String),
    FileOptions(FileOptionsOverlay),
    PrefetchMediaUrls(bool),
    /// `--end-conversation-on-truncation` / its negation over an authored item.
    EndConversationOnTruncation(bool),
    TraceSynthesis(TraceSynthesisOverlay),
    RecordedAgentGraph(RecordedAgentGraphOverlay),
}

/// Typed mutations of the `agent_recording` dataset's graph policy.
#[derive(Clone, Debug)]
pub enum RecordedAgentGraphOverlay {
    SourceFormat(aiperf_core::config::model::dataset::RecordedAgentSourceFormat),
    IncludeSubagents(bool),
    ReplayRoot(std::path::PathBuf),
    ExecuteTools(bool),
    ToolImage(String),
    PinchImage(String),
    CommandTimeoutSeconds(f64),
    ContainerStopTimeoutSeconds(f64),
    SessionCloseGraceSeconds(f64),
    EmitWarmup(bool),
    Resume(bool),
    PlaybackOutput(std::path::PathBuf),
    AtifAggregatedSteps(aiperf_core::config::model::dataset::AtifAggregatedStepPolicy),
}

/// Closed file-loader option operations. The canonical boundary owns the
/// spelling conversion into `FileDataset.options`; callers cannot author an
/// arbitrary key or JSON value.
#[derive(Clone, Debug)]
pub enum FileOptionsOverlay {
    UuidAndStrip,
    TextBatchSize(u32),
    ImageBatchSize(u32),
    AudioBatchSize(u32),
    VideoBatchSize(u32),
    TraceSessionSampleRatio(f64),
    MaxIdleGapCapSeconds(f64),
    ReplaySpeedup(f64),
    OpenLoopReplay(bool),
    OpenLoopStrict(bool),
    OmitKvHints(bool),
    ForceMinTokens(bool),
    HarnessHeaders(String),
    DynamoSessionFinal(bool),
    ArrivalRateScale(f64),
    PlanFidelityGate(bool),
    Salt(String),
    ExecutionNonce(String),
}

impl FileOptionsOverlay {
    /// The CLI flag that authors this overlay when only the generated_agent
    /// adapter reads it, or `None` for an option other formats read too.
    ///
    /// Every other format would carry a generated_agent option silently and
    /// ignore it, and for `--plan-fidelity-gate` that would report a gate that
    /// judged no planned request as passed, so these are refused off
    /// generated_agent. The keys these flags write are exactly
    /// [`aiperf_core::config::validate::GENERATED_AGENT_OPTION_KEYS`], which config
    /// validation refuses on other formats for runs that bypass the flags; a
    /// test holds the two equal. This refusal stays so the error names the
    /// flag the operator typed.
    pub fn generated_agent_flag(&self) -> Option<&'static str> {
        match self {
            Self::HarnessHeaders(_) => Some("--agent-harness-headers"),
            Self::DynamoSessionFinal(_) => Some("--dynamo-session-final"),
            Self::ArrivalRateScale(_) => Some("--agent-arrival-rate-scale"),
            Self::PlanFidelityGate(_) => Some("--plan-fidelity-gate"),
            Self::Salt(_) => Some("--agent-salt"),
            Self::ExecutionNonce(_) => Some("--agent-execution-nonce"),
            Self::UuidAndStrip
            | Self::TextBatchSize(_)
            | Self::ImageBatchSize(_)
            | Self::AudioBatchSize(_)
            | Self::VideoBatchSize(_)
            | Self::TraceSessionSampleRatio(_)
            | Self::MaxIdleGapCapSeconds(_)
            | Self::ReplaySpeedup(_)
            | Self::OpenLoopReplay(_)
            | Self::OpenLoopStrict(_)
            | Self::OmitKvHints(_)
            | Self::ForceMinTokens(_) => None,
        }
    }
}

/// A typed field operation against `synthetic.images`.
#[derive(Clone, Debug)]
pub enum ImageOverlay {
    BatchSize(u32),
    Width {
        mean: Option<f64>,
        stddev: Option<f64>,
    },
    Height {
        mean: Option<f64>,
        stddev: Option<f64>,
    },
    Format(String),
    Source(String),
    SourceSampling(String),
}

#[derive(Clone, Debug)]
pub enum AudioOverlay {
    BatchSize(u32),
    Channels(u32),
    Depths(Vec<u32>),
    Format(String),
    Length {
        mean: Option<f64>,
        stddev: Option<f64>,
    },
    SampleRates(Vec<f64>),
}

#[derive(Clone, Debug)]
pub enum VideoOverlay {
    BatchSize(u32),
    Width(u32),
    Height(u32),
    Duration(f64),
    Fps(u32),
    Format(String),
    Codec(String),
    SynthType(String),
    AudioChannels(u32),
    AudioSampleRate(f64),
    AudioCodec(String),
    AudioDepth(u32),
}

/// A typed operation against the known `dataset.synthesis` contract owner.
///
/// The external wire keeps this owner as JSON, but CLI fields never perform an
/// arbitrary JSON merge: each operation owns one declared synthesis field.
#[derive(Clone, Debug)]
pub enum TraceSynthesisOverlay {
    SpeedupRatio(f64),
    PrefixLenMultiplier(f64),
    PrefixRootMultiplier(u64),
    PromptLenMultiplier(f64),
    OutputLenMultiplier(f64),
    MaxIsl(u64),
    MaxOsl(u32),
    MaxContextLength(u64),
    IdleGapCapSeconds(f64),
    AllowDatasetWrap(bool),
    UseThinkTimeOnly(bool),
    TStarRandomSeed(u64),
    DatasetSamplingStrategy(String),
    CacheBustTarget(CacheBustTarget),
}

#[derive(Clone, Debug)]
pub struct SelectedDatasetOverlay {
    pub selector: DatasetSelector,
    pub overlay: DatasetOverlay,
}

/// The wire paths a hand-authored compound overlay carries for run
/// provenance (the remaining hand overlays report their authored
/// paths beside their definitions; generated per-field operations and the
/// declarations' `wire`/`cli_implied` leaves cover the rest).
impl SelectedDatasetOverlay {
    pub(crate) fn authored_paths(&self, fields: &mut BTreeSet<String>) {
        let selector = match self.selector {
            DatasetSelector::Only => "0".to_owned(),
            #[cfg(test)]
            DatasetSelector::Index(index) => index.to_string(),
        };
        use DatasetOverlay::*;
        let prefix = format!("datasets.{selector}");
        match &self.overlay {
            Replace(dataset) => {
                fields.insert(format!("{prefix}.type"));
                match dataset {
                    Dataset::File(_) => {
                        fields.insert(format!("{prefix}.path"));
                    }
                    Dataset::Public(_) => {
                        fields.insert(format!("{prefix}.dataset"));
                    }
                    Dataset::Synthetic(_) => {
                        fields.insert(format!("{prefix}.prompts.isl.mean"));
                    }
                    Dataset::AgentTasks(_) => {}
                }
                return;
            }
            SyntheticInputLength(value) => {
                capture_distribution_authored(fields, &format!("{prefix}.prompts.isl"), value);
                return;
            }
            OutputLength(Some(value)) => {
                capture_distribution_authored(fields, &format!("{prefix}.prompts.osl"), value);
                capture_distribution_authored(fields, &format!("{prefix}.osl"), value);
                return;
            }
            OutputLength(None) => return,
            SyntheticRankings(value) => {
                capture_distribution_authored(
                    fields,
                    &format!("{prefix}.rankings.passages"),
                    &value.passages,
                );
                capture_distribution_authored(
                    fields,
                    &format!("{prefix}.rankings.passage_tokens"),
                    &value.passage_tokens,
                );
                capture_distribution_authored(
                    fields,
                    &format!("{prefix}.rankings.query_tokens"),
                    &value.query_tokens,
                );
                return;
            }
            SyntheticTurns { mean, stddev } => {
                capture_distribution_fields(
                    fields,
                    &format!("{prefix}.turns"),
                    mean.is_some(),
                    stddev.is_some(),
                );
                return;
            }
            SyntheticTurnDelay { mean, stddev } => {
                capture_distribution_fields(
                    fields,
                    &format!("{prefix}.turn_delay_ms"),
                    mean.is_some(),
                    stddev.is_some(),
                );
                return;
            }
            SyntheticImage(ImageOverlay::Width { mean, stddev }) => {
                capture_distribution_fields(
                    fields,
                    &format!("{prefix}.images.width"),
                    mean.is_some(),
                    stddev.is_some(),
                );
                return;
            }
            SyntheticImage(ImageOverlay::Height { mean, stddev }) => {
                capture_distribution_fields(
                    fields,
                    &format!("{prefix}.images.height"),
                    mean.is_some(),
                    stddev.is_some(),
                );
                return;
            }
            SyntheticAudio(AudioOverlay::Length { mean, stddev }) => {
                capture_distribution_fields(
                    fields,
                    &format!("{prefix}.audio.length"),
                    mean.is_some(),
                    stddev.is_some(),
                );
                return;
            }
            SystemPrompt(_) => {
                fields.insert(format!("{prefix}.system_prompt"));
                fields.insert(format!("{prefix}.system_prompt_file"));
                return;
            }
            CacheBust(_) | CacheBustMediaUuids(_) => {
                fields.insert(format!("{prefix}.prompts.cache_bust"));
                fields.insert(format!("{prefix}.cache_bust"));
                return;
            }
            // `--isl-block-size` writes `prompts.block_size` on a synthetic
            // dataset and the loader option `block_size` on a file dataset, so
            // record both spellings (the `SystemPrompt`/`CacheBust` precedent).
            PromptBlockSize(_) => {
                fields.insert(format!("{prefix}.prompts.block_size"));
                fields.insert(format!("{prefix}.options.block_size"));
                return;
            }
            SyntheticSequenceDistribution(_) => {
                fields.insert(format!("{prefix}.prompts.sequence_distribution"));
                return;
            }
            SyntheticAudio(value) => {
                fields.insert(format!("{prefix}.audio.{}", audio_field(value)));
                return;
            }
            SyntheticVideo(value) => {
                fields.insert(format!("{prefix}.video.{}", video_field(value)));
                return;
            }
            SyntheticImage(value) => {
                fields.insert(format!("{prefix}.images.{}", image_field(value)));
                return;
            }
            FileOptions(value) => {
                fields.insert(format!("{prefix}.options.{}", file_field(value)));
                return;
            }
            TraceSynthesis(value) => {
                fields.insert(format!("{prefix}.synthesis.{}", synthesis_field(value)));
                return;
            }
            RecordedAgentGraph(value) => {
                fields.insert(format!("{prefix}.graph.{}", graph_field(value)));
                return;
            }
            _ => {}
        }
        let path = match &self.overlay {
            Replace(_) => "",
            // Carry the resolved field through publication without inventing
            // a CLI spelling or replacing the source's provenance.
            ResolvedRemoteFormat { .. } => "format",
            Entries(..) => "entries",
            SyntheticInputLength(_) => "prompts.isl",
            PromptCorpus(_) => "prompts.corpus",
            SystemPrompt(_) => "system_prompt",
            CacheBust(_) => "prompts.cache_bust",
            CacheBustMediaUuids(_) => "prompts.cache_bust.media_uuids",
            SyntheticSequenceDistribution(_) => "prompts.sequence_distribution",
            SyntheticPromptBatchSize(_) => "prompts.batch_size",
            PromptBlockSize(_) => "prompts.block_size",
            SyntheticPrefixPrompts(_) => "prefix_prompts",
            SyntheticRandomRangeRatio(_) => "prompts.random_range_ratio",
            SyntheticRandomCorpusStyle(_) => "prompts.random_corpus_style",
            SyntheticPrefixReuseFraction(_) => "prompts.prefix_reuse_fraction",
            SyntheticPrefixReuseRatio(_) => "prompts.prefix_reuse_ratio",
            OutputLength(_) => "output_length",
            Sampling(_) => "sampling",
            ContextMode(_) => "context_mode",
            SyntheticAudio(_) => "audio",
            SyntheticVideo(_) => "video",
            SyntheticRankings(_) => "rankings",
            SyntheticImage(_) => "images",
            SyntheticTurnDelay { .. } => "turn_delay_ms",
            SyntheticTurnDelayRatio(_) => "turn_delay_ratio",
            SyntheticTurns { .. } => "turns",
            InterTurnDelayCapSeconds(_) => "options.inter_turn_delay_cap_seconds",
            WekaNestedTimestampBasis(_) => "weka_nested_timestamp_basis",
            FileOptions(_) => "options",
            PrefetchMediaUrls(_) => "prefetch_media_urls",
            EndConversationOnTruncation(_) => "end_conversation_on_truncation",
            TraceSynthesis(_) => "synthesis",
            RecordedAgentGraph(_) => "graph",
        };
        fields.insert(if path.is_empty() {
            format!("datasets.{selector}")
        } else {
            format!("datasets.{selector}.{path}")
        });
    }
}

fn capture_distribution_authored(
    fields: &mut BTreeSet<String>,
    prefix: &str,
    value: &aiperf_core::config::model::dataset::Distribution,
) {
    capture_distribution_fields(fields, prefix, value.mean.is_some(), value.stddev.is_some());
    if value.value.is_some() {
        fields.insert(format!("{prefix}.value"));
    }
}

fn capture_distribution_fields(
    fields: &mut BTreeSet<String>,
    prefix: &str,
    mean: bool,
    stddev: bool,
) {
    if mean {
        fields.insert(format!("{prefix}.mean"));
    }
    if stddev {
        fields.insert(format!("{prefix}.stddev"));
    }
}

fn audio_field(value: &AudioOverlay) -> &'static str {
    use AudioOverlay::*;
    match value {
        BatchSize(..) => "batch_size",
        Channels(..) => "channels",
        Depths(..) => "depths",
        Format(..) => "format",
        Length { .. } => "length",
        SampleRates(..) => "sample_rates",
    }
}

fn video_field(value: &VideoOverlay) -> &'static str {
    use VideoOverlay::*;
    match value {
        BatchSize(..) => "batch_size",
        Width(..) => "width",
        Height(..) => "height",
        Duration(..) => "duration",
        Fps(..) => "fps",
        Format(..) => "format",
        Codec(..) => "codec",
        SynthType(..) => "synth_type",
        AudioChannels(..) => "audio.channels",
        AudioSampleRate(..) => "audio.sample_rate",
        AudioCodec(..) => "audio.codec",
        AudioDepth(..) => "audio.depth",
    }
}

fn image_field(value: &ImageOverlay) -> &'static str {
    use ImageOverlay::*;
    match value {
        BatchSize(..) => "batch_size",
        Width { .. } => "width",
        Height { .. } => "height",
        Format(..) => "format",
        Source(..) => "source",
        SourceSampling(..) => "source_sampling",
    }
}

fn file_field(value: &FileOptionsOverlay) -> &'static str {
    use FileOptionsOverlay::*;
    match value {
        UuidAndStrip => "uuid_and_strip",
        TextBatchSize(..) => "text_batch_size",
        ImageBatchSize(..) => "image_batch_size",
        AudioBatchSize(..) => "audio_batch_size",
        VideoBatchSize(..) => "video_batch_size",
        TraceSessionSampleRatio(..) => "trace_session_sample_ratio",
        MaxIdleGapCapSeconds(..) => "max_idle_gap_cap_seconds",
        ReplaySpeedup(..) => "replay_speedup",
        OpenLoopReplay(..) => "open_loop_replay",
        OpenLoopStrict(..) => "open_loop_strict",
        OmitKvHints(..) => "omit_kv_hints",
        ForceMinTokens(..) => "force_min_tokens",
        HarnessHeaders(..) => "harness_headers",
        DynamoSessionFinal(..) => "dynamo_session_final",
        ArrivalRateScale(..) => "arrival_rate_scale",
        PlanFidelityGate(..) => "plan_fidelity_gate",
        Salt(..) => "salt",
        ExecutionNonce(..) => "execution_nonce",
    }
}

fn synthesis_field(value: &TraceSynthesisOverlay) -> &'static str {
    use TraceSynthesisOverlay::*;
    match value {
        SpeedupRatio(..) => "speedup_ratio",
        PrefixLenMultiplier(..) => "prefix_len_multiplier",
        PrefixRootMultiplier(..) => "prefix_root_multiplier",
        PromptLenMultiplier(..) => "prompt_len_multiplier",
        OutputLenMultiplier(..) => "output_len_multiplier",
        MaxIsl(..) => "max_isl",
        MaxOsl(..) => "max_osl",
        MaxContextLength(..) => "max_context_length",
        IdleGapCapSeconds(..) => "idle_gap_cap_seconds",
        AllowDatasetWrap(..) => "allow_dataset_wrap",
        UseThinkTimeOnly(..) => "use_think_time_only",
        TStarRandomSeed(..) => "t_star_random_seed",
        DatasetSamplingStrategy(..) => "dataset_sampling_strategy",
        CacheBustTarget(..) => "cache_bust_target",
    }
}

fn graph_field(value: &RecordedAgentGraphOverlay) -> &'static str {
    use RecordedAgentGraphOverlay::*;
    match value {
        SourceFormat(..) => "source_format",
        IncludeSubagents(..) => "include_subagents",
        ReplayRoot(..) => "replay_root",
        ExecuteTools(..) => "execute_tools",
        ToolImage(..) => "tool_image",
        PinchImage(..) => "pinch_image",
        CommandTimeoutSeconds(..) => "command_timeout_seconds",
        ContainerStopTimeoutSeconds(..) => "container_stop_timeout_seconds",
        SessionCloseGraceSeconds(..) => "session_close_grace_seconds",
        EmitWarmup(..) => "emit_warmup",
        Resume(..) => "resume",
        PlaybackOutput(..) => "playback_output",
        AtifAggregatedSteps(..) => "atif_aggregated_steps",
    }
}

/// Dataset list owner. The list is never replaced by a field flag.
#[derive(Clone, Debug, Default)]
pub(crate) struct PartialDatasets {
    pub(crate) config: Option<Vec<Dataset>>,
    /// Per-item authored media batch-size presence, parallel to `config`.
    ///
    /// The lowered [`Dataset`] cannot separate an omitted media `batchSize`
    /// from an explicit `batchSize: 0` (both resolve `batch_size` to `0`), but
    /// the oracle's implicit media batch fills `1` only when the authored
    /// sub-table names no batch size at all
    /// (`apply_implicit_media_batch_override`). The CLI layer reads this bit
    /// through `lower_cli_datasets`. Planner state only: never serialized.
    pub(crate) authored_media_batch:
        Vec<crate::resolve::options::canonical_options::dataset::AuthoredMediaBatch>,
    /// Authored file sources retained until higher-layer prompt replacement is known.
    pub(crate) prompt_files: BTreeMap<usize, PathBuf>,
    /// Compile-time snapshots keyed by source, including static coordinates.
    /// The text is shared (`Arc<str>`) because the map is cloned once per
    /// sweep coordinate by `reapply_cli_overlays_to` and
    /// `retain_dataset_prompt_snapshots_from`; the prompt text is immutable
    /// after the first read, so the clones are refcount bumps, not copies of
    /// the whole file.
    pub(crate) resolved_prompt_files: BTreeMap<PathBuf, Arc<str>>,
    /// The CLI dataset layer, lowered at materialization.
    pub(crate) cli: crate::resolve::options::canonical_options::dataset::DatasetCliLayer,
    pub(crate) overlays: Vec<SelectedDatasetOverlay>,
}

/// A phase target with explicit ambiguity behavior.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PhaseSelector {
    #[cfg(test)]
    Name(String),
    Role(PhaseRole),
}

/// A field operation against one selected phase node.
#[derive(Clone, Debug)]
pub enum PhaseOverlay {
    Kind(AuthoredValue<PhaseKind>),
    Concurrency(u32),
    Requests(Option<u64>),
    Sessions(Option<PhaseSessions>),
    /// Resolve one full pass over the loaded sampleable roots at phase start.
    FullPassSessions,
    Duration(Option<f64>),
    PrefillConcurrency(Option<u32>),
    GracePeriod(Option<f64>),
    Cancellation(Option<Cancellation>),
    ConcurrencyRamp(Option<Ramp>),
    PrefillRamp(Option<Ramp>),
    RateRamp(Option<Ramp>),
    RateSeries(Option<RateSeries>),
    Smoothness(f64),
    /// Explicit clustered-arrival shape edits after kind selection.
    ArrivalParameters(crate::resolve::options::canonical_options::phase::ArrivalParameters),
    Rate(f64),
    /// A planner-sampled scalar rate, which cannot inherit a fixed rate series.
    AdaptiveRate(f64),
    UserCount(u32),
    RateScheduling {
        rate: f64,
        pattern: Option<String>,
        concurrency: Option<u32>,
        parameters: crate::resolve::options::canonical_options::phase::ArrivalParameters,
    },
    ArrivalPattern {
        pattern: String,
        smoothness: Option<f64>,
        parameters: crate::resolve::options::canonical_options::phase::ArrivalParameters,
    },
    FailedRequestThreshold(Option<f64>),
    AgenticCacheWarmupDuration(Option<f64>),
    WarmupRequestsPerLane(Option<u32>),
    AgenticWarmupGracePeriod(Option<f64>),
}

#[derive(Clone, Debug)]
pub struct SelectedPhaseOverlay {
    pub selector: PhaseSelector,
    pub overlay: PhaseOverlay,
}

/// The wire paths a hand-authored compound overlay carries for run
/// provenance (the remaining hand overlays report their authored
/// paths beside their definitions; the CLI phase layer's folded items carry
/// theirs through the declarations' `wire`/`cli_implied` leaves).
impl SelectedPhaseOverlay {
    pub(crate) fn authored_paths(&self, fields: &mut BTreeSet<String>) {
        let selector = match &self.selector {
            PhaseSelector::Role(role) => match role {
                PhaseRole::Profiling => "@profiling",
                _ => "@warmup",
            },
            #[cfg(test)]
            PhaseSelector::Name(name) => name.as_str(),
        };
        use PhaseOverlay::*;
        if let Kind(AuthoredValue::Explicit(kind)) = &self.overlay {
            let paths: &[&str] = match kind {
                PhaseKind::Concurrency { .. } => &["type", "concurrency"],
                PhaseKind::Poisson { .. } | PhaseKind::Constant { .. } => {
                    &["type", "rate", "concurrency"]
                }
                PhaseKind::Gamma { .. } => &["type", "rate", "concurrency", "smoothness"],
                PhaseKind::NeymanScott { .. } | PhaseKind::BartlettLewis { .. } => &[
                    "type",
                    "rate",
                    "concurrency",
                    "cluster_size",
                    "cluster_span",
                ],
                PhaseKind::Cox { .. } => &[
                    "type",
                    "rate",
                    "concurrency",
                    "intensity_shape",
                    "intensity_interval",
                ],
                PhaseKind::UserCentric { .. } => &["type", "rate", "users", "concurrency"],
                PhaseKind::FixedSchedule { .. } => {
                    &["type", "auto_offset", "start_offset", "end_offset"]
                }
                // `source_paced` authors its type and an optional stream-count
                // override.
                PhaseKind::SourcePaced { .. } => &["type", "concurrency"],
            };
            for path in paths {
                fields.insert(format!("phases.{selector}.{path}"));
            }
            return;
        }
        let paths: &[&str] = match &self.overlay {
            Kind(_) => &["type"],
            Concurrency(_) => &["concurrency"],
            Requests(_) => &["requests"],
            Sessions(_) | FullPassSessions => &["sessions"],
            Duration(_) => &["duration"],
            PrefillConcurrency(_) => &["prefill_concurrency"],
            GracePeriod(_) => &["grace_period"],
            Cancellation(_) => &["cancellation"],
            ConcurrencyRamp(_) => &["concurrency_ramp"],
            PrefillRamp(_) => &["prefill_ramp"],
            RateRamp(_) => &["rate_ramp"],
            RateSeries(_) => &["rate_series"],
            Smoothness(_) => &["smoothness"],
            // The folded CLI partial records exact authored parameter paths.
            ArrivalParameters(_) => &[],
            Rate(_) | AdaptiveRate(_) => &["rate"],
            UserCount(_) => &["users"],
            RateScheduling { .. } => &["type", "rate", "smoothness", "concurrency"],
            ArrivalPattern { .. } => &["type", "smoothness"],
            FailedRequestThreshold(_) => &["failed_request_threshold"],
            AgenticCacheWarmupDuration(_) => &["agentic_cache_warmup_duration"],
            WarmupRequestsPerLane(_) => &["warmup_requests_per_lane"],
            AgenticWarmupGracePeriod(_) => &["agentic_warmup_grace_period"],
        };
        for path in paths {
            fields.insert(format!("phases.{selector}.{path}"));
        }
    }
}

/// One declared dataset field operation on the item its selector names.
#[derive(Clone, Debug)]
pub struct SelectedDatasetField {
    pub selector: DatasetSelector,
    pub field: crate::resolve::options::canonical_options::dataset::DatasetField,
    /// The authored spelling (`--isl`).
    pub spelling: &'static str,
}

/// One declared phase field operation on the item its selector names.
#[derive(Clone, Debug)]
pub struct SelectedPhaseField {
    pub selector: PhaseSelector,
    pub field: crate::resolve::options::canonical_options::phase::PhaseField,
    /// The authored spelling (`--request-count`).
    pub spelling: &'static str,
}

/// Phase list owner. Scheduling flags mutate a selected node, never the list.
#[derive(Clone, Debug, Default)]
pub(crate) struct PartialPhases {
    pub(crate) config: Option<Vec<Phase>>,
    /// The CLI phase layer, lowered at materialization.
    pub(crate) cli: crate::resolve::options::canonical_options::phase::PhaseCliLayer,
    /// Trial identity removes every warmup item, including a CLI-created one.
    pub(crate) remove_warmup: bool,
    pub(crate) overlays: Vec<SelectedPhaseOverlay>,
}

/// A typed partial canonical configuration tree.
#[derive(Clone, Debug)]
pub struct PartialConfig {
    pub input_config_fields: Option<BTreeSet<String>>,
    pub input_config_datasets:
        BTreeMap<usize, aiperf_core::config::model::config::InputConfigDataset>,
    pub(crate) models: PartialModels,
    pub(crate) endpoint: PartialEndpoint,
    pub(crate) tokenizer: PartialTokenizer,
    pub(crate) transport: AuthoredValue<Transport>,
    pub(crate) runtime: RootNode<Runtime>,
    pub(crate) runtime_overlays: Vec<RuntimeOverlay>,
    pub(crate) logging: RootNode<Logging>,
    pub(crate) metrics: RootNode<Metrics>,
    pub(crate) metrics_overlays: Vec<MetricsOverlay>,
    pub(crate) artifacts: RootNode<Artifacts>,
    pub(crate) artifacts_overlays: Vec<ArtifactsOverlay>,
    pub(crate) metadata: RootNode<Metadata>,
    pub(crate) datasets: PartialDatasets,
    pub(crate) dataset_streams: RootNode<DatasetStreams>,
    pub(crate) shadow_replay: RootNode<ShadowReplay>,
    pub(crate) phases: PartialPhases,
    pub(crate) export: RootNode<Export>,
    pub(crate) metric_visibility_overlays: Vec<MetricVisibilityOverlay>,
    pub(crate) export_overlays: Vec<ExportOverlay>,
    pub(crate) otel_overlays: Vec<OtelOverlay>,
    pub(crate) mlflow_overlays: Vec<MlflowOverlay>,
    pub(crate) wandb_overlays: Vec<WandbOverlay>,
    pub(crate) gpu_telemetry: PartialTelemetry<GpuTelemetryConfig>,
    pub(crate) server_metrics: PartialTelemetry<ServerMetricsConfig>,
    pub(crate) network_latency: RootNode<NetworkLatencyConfig>,
    pub(crate) network_latency_overlays: Vec<NetworkLatencyOverlay>,
    pub(crate) content_server: RootNode<ContentServerConfig>,
    pub(crate) content_server_overlays: Vec<ContentServerOverlay>,
    pub accuracy: RootNode<Accuracy>,
    /// The live-agent workload selector (`benchmark.agent`).
    pub(crate) agent: RootNode<aiperf_core::config::model::agent::Agent>,
    pub(crate) endpoint_profiles: RootNode<serde_json::Map<String, serde_json::Value>>,
    pub scenario: RootNode<String>,
    pub(crate) replay_engine: RootNode<String>,
    pub(crate) system_idle_gap_cap_seconds: RootNode<f64>,
    pub(crate) burst_phase_starts: RootNode<bool>,
    pub(crate) finite_replay: RootNode<bool>,
    pub(crate) ignore_trace_delays: RootNode<bool>,
    pub(crate) trajectory_start_max_ratio: RootNode<f64>,
    pub(crate) trajectory_start_min_ratio: RootNode<f64>,
    pub(crate) unsafe_override: RootNode<bool>,
    pub(crate) agentx_fast: RootNode<bool>,
}

impl Default for PartialConfig {
    fn default() -> Self {
        Self {
            input_config_fields: None,
            input_config_datasets: BTreeMap::new(),
            models: PartialModels::default(),
            endpoint: PartialEndpoint::default(),
            tokenizer: PartialTokenizer::default(),
            transport: AuthoredValue::Absent,
            runtime: RootNode::default(),
            runtime_overlays: Vec::new(),
            logging: RootNode::default(),
            metrics: RootNode::default(),
            metrics_overlays: Vec::new(),
            artifacts: RootNode::default(),
            artifacts_overlays: Vec::new(),
            metadata: RootNode::default(),
            datasets: PartialDatasets::default(),
            dataset_streams: RootNode::default(),
            shadow_replay: RootNode::default(),
            phases: PartialPhases::default(),
            export: RootNode::default(),
            metric_visibility_overlays: Vec::new(),
            export_overlays: Vec::new(),
            otel_overlays: Vec::new(),
            mlflow_overlays: Vec::new(),
            wandb_overlays: Vec::new(),
            gpu_telemetry: PartialTelemetry::default(),
            server_metrics: PartialTelemetry::default(),
            network_latency: RootNode::default(),
            network_latency_overlays: Vec::new(),
            content_server: RootNode::default(),
            content_server_overlays: Vec::new(),
            accuracy: RootNode::default(),
            agent: RootNode::default(),
            endpoint_profiles: RootNode::default(),
            scenario: RootNode::default(),
            replay_engine: RootNode::default(),
            system_idle_gap_cap_seconds: RootNode::default(),
            burst_phase_starts: RootNode::default(),
            finite_replay: RootNode::default(),
            ignore_trace_delays: RootNode::default(),
            trajectory_start_max_ratio: RootNode::default(),
            trajectory_start_min_ratio: RootNode::default(),
            unsafe_override: RootNode::default(),
            agentx_fast: RootNode::default(),
        }
    }
}

/// A typed partial mirror of the serializable `BenchmarkRun` tree.
#[derive(Clone, Debug)]
pub struct PartialCanonicalRun {
    pub(crate) benchmark_id: AuthoredValue<String>,
    pub(crate) artifact_dir: AuthoredValue<PathBuf>,
    pub config: PartialConfig,
    pub cli_command: AuthoredValue<Option<String>>,
    pub(crate) label: AuthoredValue<String>,
    pub(crate) random_seed: AuthoredValue<Option<u64>>,
    pub(crate) planned_replay_traces: AuthoredValue<BTreeSet<PlannedReplayTrace>>,
    pub(crate) sweep_id: AuthoredValue<Option<String>>,
    pub(crate) trial: AuthoredValue<u32>,
    pub(crate) variation: AuthoredValue<Option<VariationSpec>>,
    pub(crate) variables: RootNode<serde_json::Map<String, serde_json::Value>>,
    /// Authored `artifacts.user_files`, rendered only at materialization when
    /// the final per-trial artifact directory is known.
    pub(crate) user_files_templates:
        RootNode<Vec<crate::resolve::options::user_files::UserFileTemplate>>,
    /// The Config v2 document's typed operations, each with its authored
    /// key, moved into the plan's YAML layer when the plan is built.
    pub yaml_operations: Vec<(&'static str, CanonicalOverlay)>,
    /// Config-v2 authoring shape retained only for located diagnostics, never
    /// serialized into the run or used as execution policy.
    pub yaml_phases_is_list: Option<bool>,
    /// Grouped-run context captured from the Config-v2 envelope (`sweep`,
    /// `multiRun`) at document decode, or supplied by a caller that expands a
    /// sweep into coordinate documents (scenario expansion removes the sweep
    /// envelope, so the coordinate cannot re-derive it). `None` for CLI-only
    /// authoring, which has no envelope and applies the policy itself.
    pub grouped_seed_context:
        Option<crate::resolve::options::canonical_options::root::GroupedSeedContext>,
    /// Adaptive-search suggestions that name no declared sweep axis, as
    /// `(dotted path, sampled value)` in application order. The oracle's
    /// `SearchSpaceDimension.path` accepts any dotted `BenchmarkConfig`
    /// path and lowers it with `_set_nested_value` on the dumped config, so the
    /// typed axis overlays cannot express them. They are applied to the
    /// materialized typed config before validation, which is where the
    /// oracle's `BenchmarkConfig.model_validate` re-checks the patched tree (pinned ai-dynamo/aiperf @ 62510dc2b).
    pub(crate) dynamic_paths: Vec<(String, serde_json::Value)>,
}

impl PartialCanonicalRun {
    /// The document's phase list (its YAML-layer replace-list operation),
    /// lowered.
    pub fn yaml_phases(&self) -> Result<Option<Vec<Phase>>> {
        self.yaml_operations
            .iter()
            .rev()
            .find_map(|(_, overlay)| match overlay {
                CanonicalOverlay::PhaseItems { items, scenario } => Some(
                    crate::resolve::options::canonical_options::phase::lower_phase_items(
                        items,
                        scenario.as_deref(),
                    ),
                ),
                _ => None,
            })
            .transpose()
    }

    /// The document's dataset list (its YAML-layer replace-list operation),
    /// lowered.
    pub fn yaml_datasets(&self) -> Result<Option<Vec<Dataset>>> {
        self.yaml_operations
            .iter()
            .rev()
            .find_map(|(_, overlay)| match overlay {
                CanonicalOverlay::DatasetItems {
                    items,
                    has_trajectory_window,
                    uuid_and_strip,
                } => Some(
                    crate::resolve::options::canonical_options::dataset::lower_dataset_items(
                        items,
                        *has_trajectory_window,
                        *uuid_and_strip,
                    ),
                ),
                _ => None,
            })
            .transpose()
    }

    /// The document's value of one whole-section YAML operation.
    #[cfg(any(test, feature = "test-util"))]
    pub fn yaml_section<'a, T>(
        &'a self,
        pick: impl Fn(&'a DocumentSection) -> Option<T>,
    ) -> Option<T> {
        self.yaml_authored(|overlay| match overlay {
            CanonicalOverlay::Document(section) => pick(section),
            _ => None,
        })
    }

    /// The document's models section, replayed from its per-field
    /// operations: the last items operation carries the list, the last
    /// strategy operation the selection policy (absent strategy resolves to
    /// the wire default).
    pub fn yaml_models(&self) -> Option<Models> {
        let mut strategy = None;
        let mut items = None;
        for (_, overlay) in &self.yaml_operations {
            match overlay {
                CanonicalOverlay::ModelStrategy(value) => strategy = Some(*value),
                CanonicalOverlay::ModelItems(value) => items = Some(value.clone()),
                _ => {}
            }
        }
        items.map(|items| Models {
            strategy: strategy.unwrap_or_default(),
            items,
        })
    }

    /// The last YAML-layer operation `pick` recognizes: the document's
    /// authored value, for checks that read the Config v2 side before the
    /// plan replays its layers.
    pub fn yaml_authored<'a, T>(
        &'a self,
        pick: impl Fn(&'a CanonicalOverlay) -> Option<T>,
    ) -> Option<T> {
        self.yaml_operations
            .iter()
            .rev()
            .find_map(|(_, overlay)| pick(overlay))
    }
}

impl Default for PartialCanonicalRun {
    fn default() -> Self {
        Self {
            benchmark_id: AuthoredValue::Absent,
            artifact_dir: AuthoredValue::Absent,
            config: PartialConfig::default(),
            cli_command: AuthoredValue::Absent,
            label: AuthoredValue::Absent,
            random_seed: AuthoredValue::Absent,
            planned_replay_traces: AuthoredValue::Absent,
            sweep_id: AuthoredValue::Absent,
            trial: AuthoredValue::Absent,
            variation: AuthoredValue::Absent,
            variables: RootNode::default(),
            user_files_templates: RootNode::default(),
            yaml_operations: Vec::new(),
            yaml_phases_is_list: None,
            grouped_seed_context: None,
            dynamic_paths: Vec::new(),
        }
    }
}

/// Typed CLI operation. Every operation names its owner and list operations
/// carry a selector rather than guessing or broadcasting.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // Boxing would spread allocation through every CLI overlay.
pub enum CanonicalOverlay {
    ArtifactDir(PathBuf),
    Trial(u32),
    RandomSeed(AuthoredValue<Option<u64>>),
    /// Frontend-owned finite-sweep identity. It is applied after the static
    /// coordinate so every emitted request carries the coordinate that
    /// produced it without making presentation state part of the benchmark.
    Variation(Option<VariationSpec>),
    SweepId(Option<String>),
    /// Frontend-owned run identity for one trial of a sweep or multi-run. The
    /// oracle mints a fresh full-length `uuid4().hex` per such run
    /// (`LocalSubprocessExecutor.derive_id`); the value is applied before
    /// preparation so every identity derived from the run id agrees with it.
    BenchmarkId(String),
    ModelItems(Vec<ModelItem>),
    ModelStrategy(ModelStrategy),
    Endpoint(EndpointOverlay),
    TokenizerName(AuthoredValue<Option<String>>),
    TokenizerRevision(String),
    TokenizerTrustRemoteCode(bool),
    TokenizerApplyChatTemplate(bool),
    /// The tokenizer section's `serverUrl` leaf (`None` clears the field; the
    /// payload is `Explicit` either way, so an authored section's absent leaf
    /// cannot fall through to another layer's value).
    TokenizerServerUrl(AuthoredValue<Option<String>>),
    Transport(AuthoredValue<Transport>),
    RuntimeField(RuntimeOverlay),
    /// Resolved native logging configuration from the CLI verbosity layer.
    Logging(Logging),
    MetricsField(MetricsOverlay),
    MetricVisibility(MetricVisibilityOverlay),
    /// The export-sink owners' overlay sum variants, constructed by the
    /// generated canonical fragments' CLI `overlays()` and by the YAML decoder,
    /// applied in layer order onto the sink.
    OtelField(OtelOverlay),
    MlflowField(MlflowOverlay),
    WandbField(WandbOverlay),
    ArtifactsField(ArtifactsOverlay),
    Dataset(SelectedDatasetOverlay),
    /// One declared dataset CLI surface's field operation on the dataset item.
    DatasetField(SelectedDatasetField),
    /// The compile-time evidence of the CLI dataset layer; marks its position
    /// among the dataset owner's operations.
    DatasetCliContext(crate::resolve::options::canonical_options::dataset::DatasetCliContext),
    Phase(SelectedPhaseOverlay),
    /// One declared phase CLI surface's field operation on its selected item.
    PhaseField(SelectedPhaseField),
    /// The compile-time evidence of the CLI phase layer.
    PhaseCliContext(crate::resolve::options::canonical_options::phase::PhaseCliContext),
    RemoveWarmupPhases,
    /// The Config v2 phase list: the phase owner's declared replace-list
    /// operation over per-field items (each with the role its placement
    /// implies), lowered when replayed; `scenario` is the document's, whose
    /// timing defaults the lowering applies. The CLI layer and selected
    /// operations apply over it.
    PhaseItems {
        items: Vec<(
            crate::resolve::options::canonical_options::phase::PartialPhase,
            Option<PhaseRole>,
        )>,
        scenario: Option<String>,
    },
    /// The Config v2 dataset list: the dataset owner's replace-list
    /// operation over per-field items, lowered when replayed (with whether a
    /// trajectory window was authored and the endpoint's `uuid_and_strip`).
    DatasetItems {
        items: Vec<crate::resolve::options::canonical_options::dataset::PartialDataset>,
        has_trajectory_window: bool,
        uuid_and_strip: bool,
    },
    /// A Config v2 section the decoder still resolves as a whole.
    Document(DocumentSection),
    Accuracy(AccuracyOverlay),
    GpuTelemetry(GpuTelemetryConfig),
    GpuTelemetryEnabled(AuthoredValue<bool>),
    ServerMetricsUrls(Vec<String>),
    ServerMetricsFormats(Vec<String>),
    ServerMetricsEnabled(AuthoredValue<bool>),
    /// An authored `benchmark.server_metrics.discovery` section, resolved
    /// against the oracle's mode enum and disabled-member rejection.
    ServerMetricsDiscovery(aiperf_core::config::model::telemetry::ServerMetricsDiscovery),
    NetworkLatency(NetworkLatencyOverlay),
    ContentServer(ContentServerOverlay),
    /// A plain benchmark declaration's generated operation on its
    /// `PartialConfig` CLI slot.
    Benchmark(crate::resolve::options::canonical_options::benchmark::BenchmarkOp),
    IgnoreTraceDelays(bool),
    /// One adaptive-search suggestion on a dotted `BenchmarkConfig` path
    /// that names no declared sweep axis. The planner proposal is untyped
    /// (a JSON map), so this is the one overlay whose value is not a typed
    /// field operation: it is applied to the resolved typed config and
    /// re-decoded there, mirroring the oracle's `_set_nested_value` +
    /// `BenchmarkConfig.model_validate`. Refusal modes match exactly; the
    /// oracle's authoring-side defaults and shorthand are carried by the
    /// runner model where they apply (see the optimizer-shim record).
    DynamicPath {
        path: String,
        value: serde_json::Value,
    },
}

/// CLI-authored accuracy operations.
/// A Config v2 section the decoder still resolves as a whole: one typed
/// YAML-layer operation per section, until the section's leaves are declared
/// field operations. Replaying it installs the document value in the
/// section's document slot, below the CLI layer.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // One per document section; boxing buys nothing on the decode path.
pub enum DocumentSection {
    Variables(serde_json::Map<String, Value>),
    UserFileTemplates(Vec<crate::resolve::options::user_files::UserFileTemplate>),
    Artifacts(Artifacts),
    Metadata(Metadata),
    Logging(Logging),
    GpuTelemetry(GpuTelemetryConfig),
    DatasetStreams(DatasetStreams),
    ShadowReplay(ShadowReplay),
    Agent(aiperf_core::config::model::agent::Agent),
    IgnoreTraceDelays(bool),
    /// The `artifacts.summary` gate onto the export root.
    GenaiPerfJson(bool),
}

#[derive(Clone, Debug)]
pub enum AccuracyOverlay {
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::accuracy::AccuracyOp),
}

/// The typed partial mirror of the profile-compilation `MultiRunConfig` that
/// the canonical multi-run YAML fragment applies into. This is the generated
/// `CanonicalMultiRunYaml::apply` target (`resolved_ty`); it is
/// profile-compilation policy, not wire surface, so it lives
/// outside the serializable `BenchmarkRun` tree. Field names match the
/// declared option fields exactly; `convergence` holds the nested-section
/// leaves.
#[derive(Clone, Debug, Default)]
pub struct PartialMultiRun {
    pub num_runs: Option<u32>,
    pub cooldown_seconds: Option<f64>,
    pub confidence_level: Option<f64>,
    pub disable_warmup_after_first: Option<bool>,
    pub set_consistent_seed: Option<bool>,
    pub vary_seed_per_trial: Option<bool>,
    pub convergence: Option<PartialConvergence>,
}

/// The nested `convergence` section of [`PartialMultiRun`]: every
/// convergence leaf is a declared canonical option.
#[derive(Clone, Debug, Default)]
pub struct PartialConvergence {
    pub metric: Option<String>,
    pub min_runs: Option<u32>,
    pub threshold: Option<f64>,
    pub stat: Option<String>,
    pub mode: Option<String>,
}

/// CLI- and env-authored runtime operations.
#[derive(Clone, Debug)]
pub enum RuntimeOverlay {
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::runtime::RuntimeOp),
    /// A present `benchmark.runtime` section (presence only; no value). The
    /// generated leaf operations key off the envelope prefix (`runtime.*`),
    /// so this marker carries the benchmark placement's authored fragment
    /// for provenance.
    Section,
    /// The hand-owned `workersMax` YAML remainder (accept-only, no canonical
    /// option): an exact store onto the wire field.
    WorkersMax(u32),
}

#[derive(Clone, Debug)]
pub enum MetricsOverlay {
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::metrics::MetricsOp),
    /// A present `steadyState` section, including an empty mapping: the
    /// section materializes its declared default before any authored leaf
    /// (the grouped absence policy).
    SteadyStateSection,
    SteadyStateEnabled(bool),
    SteadyStateFraction(Option<f64>),
    SteadyStateHybridLatency(bool),
    SliceDurationSeconds(f64),
    Slos(serde_json::Map<String, serde_json::Value>),
    /// Validated t-digest compression for sketch retention.
    TdigestCompression(u32),
}

#[derive(Clone, Debug)]
pub enum MetricVisibilityOverlay {
    DevMode(bool),
    ShowInternal(bool),
    ShowExperimental(bool),
}

/// Field-level operations for the root-owned export policy.
///
/// Config-v2 sections author these so an explicit authored value survives a
/// later CLI export-root replacement (`--otel-url` and friends rebuild the
/// root from defaults).
#[derive(Clone, Debug)]
pub(crate) enum ExportOverlay {
    GenaiPerfJson(bool),
}

/// Field-level operations for the OTLP export sink (`Export.otel`).
///
/// The macro derives overlay variant names from the declaration field
/// idents, and the generated YAML apply requires those idents to equal the
/// resolved wire struct's field names, so each export sink owns its overlay
/// enum (wandb and mlflow both declare `run_name`; a shared enum would
/// silently cross-wire the two sinks).
///
/// Declared contract surface for the otel canonical owner:
/// the YAML decoder and the migrated CLI flags construct these variants
/// (the generated canonical fragments), applied in layer order.
/// The `--stream` fold constructor projects the resolved domain pair as the
/// two `Stream*Enabled` variants; only the hand-owned
/// `--otel-resource-attributes` bag stays on the export builder's shrunk
/// hand block.
#[derive(Clone, Debug)]
pub enum OtelOverlay {
    /// An authored `benchmark.otel` section: the sink exists even when no
    /// field operation follows.
    Section,
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::otel::OtelOp),
    /// `--otel-resource-attributes`, parsed by its declaration's constructor.
    ResourceAttributes(BTreeMap<String, String>),
    StreamMetricsEnabled(bool),
    StreamTimingEnabled(bool),
}

/// Field-level operations for the MLflow export sink (`Export.mlflow`).
///
/// Declared contract surface for the mlflow canonical owner:
/// the YAML decoder and every `--mlflow-*` value flag construct these
/// variants, applied in layer order so CLI values override config-authored
/// ones field by field. The group
/// presence policy is declared on the block and enforced by the generated
/// `enforce_group_policies` early in argument validation and again at the
/// export builder's validation point; the two hand members
/// (`--mlflow-tag`, `--mlflow-artifact-glob`) keep a hand-written gate with
/// the identical message.
#[derive(Clone, Debug)]
pub enum MlflowOverlay {
    /// An authored `benchmark.mlflow` section: the sink exists even when no
    /// field operation follows.
    Section,
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::mlflow::MlflowOp),
    /// `--mlflow-tag`, parsed by its declaration's constructor.
    Tags(BTreeMap<String, String>),
    /// `--mlflow-artifact-glob`, trimmed by its declaration's constructor.
    ArtifactGlobs(Vec<String>),
}

/// Field-level operations for the W&B export sink (`Export.wandb`).
///
/// Declared contract surface for the wandb canonical owner:
/// the YAML decoder and every `--wandb-*` flag construct these variants,
/// applied in layer order so CLI values override config-authored ones field
/// by field. The grouped
/// presence/conditional/mutex policy is declared on the block and enforced
/// by the generated `enforce_group_policies` at the export builder's
/// validation point.
#[derive(Clone, Debug)]
pub enum WandbOverlay {
    /// An authored `benchmark.wandb` section: the sink exists even when no
    /// field operation follows.
    Section,
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::wandb::WandbOp),
}

/// Field-level CLI operations for the root-owned network-latency policy.
///
/// Each operation preserves unrelated YAML-authored policy fields. In
/// particular, automatic mode explicitly clears a configured fixed mean so a
/// requested probe cannot silently turn into fixed-mean adjustment. Explicitly
/// false automatic mode only disables calibration; it does not erase a stored
/// fixed mean or ping interval.
#[derive(Clone, Debug)]
pub enum NetworkLatencyOverlay {
    Automatic(bool),
    MeanMs(f64),
    PingInterval(f64),
    /// YAML-authored exact `enabled` store (no mean/ping side effect; the
    /// CLI's knobs imply enablement, the section's own value does not).
    Enabled(bool),
    /// YAML-authored exact `mean_ms` store (`None` clears the fixed mean).
    MeanMsExact(Option<f64>),
}

/// Field-level CLI operations for the root-owned content-server policy.
///
/// Each operation preserves unrelated YAML-authored policy fields. Any
/// content-server knob implies enablement, matching the `--server-metrics
/// <urls>` convention; `Enabled(false)` removes the section from the wire.
#[derive(Clone, Debug)]
pub enum ContentServerOverlay {
    /// A present YAML section, including an empty mapping.
    Section,
    /// One generated YAML field operation.
    Field(crate::resolve::options::canonical_options::benchmark::content_server::ContentServerOp),
    Enabled(bool),
    Dir(PathBuf),
    Host(String),
    Port(u16),
    MaxTrackedRecords(usize),
}

#[derive(Clone, Debug)]
pub enum ArtifactsOverlay {
    /// A plain declared option's generated field operation.
    Field(crate::resolve::options::canonical_options::artifacts::ArtifactsOp),
    OutputsJson(bool),
    /// The hand-owned `artifacts.raw` toggle: authors the raw export path
    /// and, while no `exportOutputsJson` bool has spoken, the outputs JSON
    /// (the hand fold's `unwrap_or(raw)` derivation, as an operation).
    Raw(bool),
    ExportLevel(String),
    /// Normalized export stem source: the prefix plus its authoring field
    /// label (`--profile-export-prefix`) so validation errors name the knob
    /// the user actually set.
    ///
    /// This is the CLI authoring surface, where the oracle reduces an
    /// absolute prefix to its final path component
    /// (`_converter_runtime.py`: `p.name if p.is_absolute() else str(p)`).
    ProfileExportPrefix(String, &'static str),
    /// Config-v2 `artifacts.prefix` plus its authoring label
    /// (`artifacts.prefix`). The oracle's absolute-prefix reduction is
    /// CLI-only, so this variant runs the shared stem rules without reducing
    /// and an absolute prefix is rejected. That rejection is a deliberate
    /// fail-closed divergence: the oracle has no `prefix` validator and joins
    /// a configured absolute prefix as `self.dir / f"{base}.json"`, which
    /// escapes the run's artifact directory.
    ConfigProfileExportPrefix(String, &'static str),
    /// Explicitly selected profile artifact contract plus its authoring label
    /// (`--profile-artifact-contract` or `artifacts.profile_contract`), so the
    /// closed-set rejection names the knob the user set — the
    /// `ProfileExportPrefix` carriage.
    ProfileContract(String, &'static str),
}

/// Detection target whose serializable value is unresolved at authoring time.
///
/// Endpoint type is deliberately absent: it is not auto-detectable (the
/// endpoint URL names the API server, not the API surface), so no authoring
/// surface can author `auto` for it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DetectionTarget {
    EndpointUrls,
    TokenizerName,
    /// Select the transport from the first endpoint URL's scheme.
    ///
    /// The URL travels with the target because selection is a property of the
    /// resolved endpoint, not of the authoring surface: the detector resolves
    /// the scheme against the registered transports' declared `url_schemes`
    /// metadata.
    Transport {
        url: String,
    },
    GpuTelemetryEnabled,
    ServerMetricsEnabled,
    PhaseKind {
        index: usize,
    },
}

/// Typed value returned by native detection.
#[derive(Clone, Debug)]
pub enum DetectedValue {
    EndpointUrls(Vec<String>),
    TokenizerName(Option<String>),
    Transport(Transport),
    Enabled(bool),
    PhaseKind(PhaseKind),
}

/// Runtime-only evidence retained beside the materialized run. This type does
/// not implement `Serialize` and therefore cannot enter `BenchmarkRun`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DetectionEvidence {
    pub(crate) target: DetectionTarget,
    pub(crate) detail: String,
}

pub struct DetectionResult {
    pub value: DetectedValue,
    pub detail: String,
}

pub trait CanonicalDetector {
    fn detect(&mut self, target: &DetectionTarget) -> Result<DetectionResult>;

    /// The redacted launching command recorded as `run.cli_command` when no
    /// source authored one, like the reference `BenchmarkRun.cli_command`
    /// default factory. The command host captures it from its process argv.
    fn launching_command(&mut self) -> String;
}

/// The registries canonical planning reads, handed in by each composition
/// root (the binary and the hosted embed from their composed registry).
///
/// Planning reads a family's typed registry when its owner sits at or below
/// planning: endpoints for the console title, dataset formats for format
/// resolution and the Parquet and fixed-schedule gates. Families owned above
/// planning are read from linked [`PLUGIN_DESCRIPTORS`], and registry-option
/// validation is the composed registry's own.
#[derive(Clone, Copy)]
pub struct PlanningCatalog<'a> {
    /// The composed endpoint registry.
    pub endpoints: &'a EndpointRegistry,
    /// The composed dataset-format registry.
    pub dataset_formats: &'a LoaderRegistry,
    /// The composed registry's option validation.
    pub registry_options: &'a dyn RegistryOptionValidation,
}

/// Refuse a run selecting `name` from a `live_only` plugin `family` when this
/// build links no descriptor of that family: the plugin needs the live engine,
/// which this build does not carry. A linked family leaves an unknown name to
/// that family's own diagnostic.
fn refuse_unlinked_live_only(
    descriptors: &[PluginDescriptor],
    family: PluginFamily,
    label: &str,
    name: &str,
) -> Result<()> {
    if descriptors
        .iter()
        .any(|descriptor| descriptor.family == family)
    {
        return Ok(());
    }
    bail!("{label} '{name}' is not available in this build")
}

/// The catalog the plan's own tests prepare against: the built-in endpoints,
/// every dataset format the stock registry links, and no registry-option
/// validation (that is the composed registry's, pinned by the runtime and by
/// the binary's planning goldens).
#[cfg(test)]
pub(crate) fn testing_catalog() -> PlanningCatalog<'static> {
    use std::sync::OnceLock;

    struct NoRegistryOptions;

    impl RegistryOptionValidation for NoRegistryOptions {
        fn validate_registry_options(
            &self,
            _run: &BenchmarkRun,
        ) -> std::result::Result<(), aiperf_core::registry::registry_option::RegistryDiagnostic>
        {
            Ok(())
        }
    }

    static ENDPOINTS: OnceLock<EndpointRegistry> = OnceLock::new();
    static DATASET_FORMATS: OnceLock<LoaderRegistry> = OnceLock::new();
    let endpoints = ENDPOINTS.get_or_init(|| {
        let mut builder = aiperf_core::endpoints::EndpointRegistryBuilder::new();
        builder
            .register_builtins()
            .expect("register the built-in endpoints");
        builder.freeze()
    });
    let dataset_formats = DATASET_FORMATS.get_or_init(|| {
        // The crate's one catalog declares and anchors every stock
        // dataset-format bundle; the runtime composition root calls the same
        // link point. Linkage retains declarations; only the selected built-in
        // bundles activate, and this is the stock selection.
        crate::dataset::link();
        LoaderRegistry::with_builtin_formats().expect("register the stock dataset formats")
    });
    PlanningCatalog {
        endpoints,
        dataset_formats,
        registry_options: &NoRegistryOptions,
    }
}

#[cfg(test)]
struct RejectAutomaticDetection;

#[cfg(test)]
impl CanonicalDetector for RejectAutomaticDetection {
    fn detect(&mut self, target: &DetectionTarget) -> Result<DetectionResult> {
        bail!("automatic {target:?} requires a native detector")
    }

    fn launching_command(&mut self) -> String {
        String::new()
    }
}

/// Test-only detector for [`PartialCanonicalPlan::into_request`].
///
/// An omitted transport is *always* resolved (from the endpoint URL's scheme
/// in production), so it is not an "automatic" field a test host can reject.
/// This answers it the way the native detector does for the default test
/// endpoint (`http://127.0.0.1:8000`) and keeps rejecting every genuinely
/// auto-authored field.
#[cfg(test)]
pub(crate) struct TestTransportDetector;

#[cfg(test)]
impl CanonicalDetector for TestTransportDetector {
    fn detect(&mut self, target: &DetectionTarget) -> Result<DetectionResult> {
        match target {
            DetectionTarget::Transport { .. } => Ok(DetectionResult {
                value: DetectedValue::Transport(Transport::Http),
                detail: "test transport default".to_owned(),
            }),
            other => bail!("automatic {other:?} requires a native detector"),
        }
    }

    fn launching_command(&mut self) -> String {
        String::new()
    }
}

/// A credential-admission view, not prepared execution state. It deliberately
/// has no serialization, cloning or owned executable conversion. Remote format
/// resolution and ordinary preparation remain required before publication.
pub struct CredentialAdmissionView {
    run: BenchmarkRun,
}

impl CredentialAdmissionView {
    /// Inspect resolved credential and deployment inputs without executing them.
    pub fn run(&self) -> &BenchmarkRun {
        &self.run
    }
}

/// The prepared native state. Only `request` is serializable; detection
/// evidence stays process-local through execution preparation.
#[derive(Debug)]
pub struct PreparedCanonicalRun {
    request: RunRequestV2,
    detection_evidence: Vec<DetectionEvidence>,
}

impl PreparedCanonicalRun {
    pub fn request(&self) -> &RunRequestV2 {
        &self.request
    }

    pub fn request_mut(&mut self) -> &mut RunRequestV2 {
        &mut self.request
    }

    pub fn into_request(self) -> RunRequestV2 {
        self.request
    }

    pub fn detection_evidence(&self) -> &[DetectionEvidence] {
        &self.detection_evidence
    }
}

/// Every authoring operation of a plan with its source. The stack replays
/// layer by layer, low to high precedence ([`Layer`] order), and in
/// insertion order within a layer.
#[derive(Clone, Debug, Default)]
struct CanonicalOperationBags {
    stack: Vec<(OpSource, CanonicalOverlay)>,
    input_config_fields: BTreeSet<String>,
    input_config_datasets: BTreeMap<usize, aiperf_core::config::model::config::InputConfigDataset>,
    expansion_environment: BTreeMap<String, String>,
}

/// The one source-neutral authoring plan consumed by native preparation. Its
/// base remains stable while each concrete run adds operations to distinct
/// source bags before the deterministic preparation pass.
#[derive(Clone, Debug)]
pub struct PartialCanonicalPlan {
    run: PartialCanonicalRun,
    operations: CanonicalOperationBags,
    /// Whether `run.config.input_config_fields` was seeded from the CLI
    /// converter's declared `converter_authors` defaults rather than from an
    /// authored document ([`Self::from_cli_only`]).
    ///
    /// Those seeds materialize defaults; they are not user intent. A reader
    /// deciding whether the user *authored* a field must exclude them, or a
    /// bare CLI run looks like it authored every converter-default leaf.
    input_config_fields_are_converter_defaults: bool,
}

fn http_environment_defaults(
    operations: &CanonicalOperationBags,
) -> aiperf_core::model::exchange::endpoint::HttpEnvironmentDefaults {
    let mut defaults = aiperf_core::model::exchange::endpoint::HttpEnvironmentDefaults::all();
    for (source, overlay) in &operations.stack {
        if !source.spelling.is_authored() {
            continue;
        }
        let CanonicalOverlay::Endpoint(EndpointOverlay::Field(field)) = overlay else {
            continue;
        };
        use crate::resolve::options::canonical_options::endpoint::EndpointOp;
        match field {
            EndpointOp::ConnectionLimit(AuthoredValue::Explicit(_)) => {
                defaults.connection_limit = false;
            }
            EndpointOp::KeepaliveTimeout(AuthoredValue::Explicit(_)) => {
                defaults.keepalive_timeout = false;
            }
            EndpointOp::Http2(AuthoredValue::Explicit(_)) => {
                defaults.http2 = false;
            }
            _ => {}
        }
    }
    defaults
}

/// Explicit model and tokenizer settings for materialization tests.
///
/// A model is required. Selecting `builtin` explicitly keeps unrelated tests
/// independent of tokenizer discovery and their counting/rejecting detector
/// stubs. Dedicated `materialize_tokenizer_*` tests and CLI/e2e paths cover
/// tokenizer derivation.
#[cfg(any(test, feature = "test-util"))]
pub fn testing_config() -> PartialConfig {
    PartialConfig {
        models: PartialModels {
            items: AuthoredValue::Explicit(default_models().items),
            ..PartialModels::default()
        },
        tokenizer: PartialTokenizer {
            name: AuthoredValue::Explicit(Some("builtin".to_owned())),
            ..PartialTokenizer::default()
        },
        ..PartialConfig::default()
    }
}

/// A test run whose config authors the required model. Tests
/// overriding `config` must spread [`testing_config`] inside that literal
/// instead: struct-update syntax would otherwise drop the pinned model.
#[cfg(any(test, feature = "test-util"))]
pub fn testing_run() -> PartialCanonicalRun {
    PartialCanonicalRun {
        config: testing_config(),
        ..PartialCanonicalRun::default()
    }
}

/// Move a decoded document's typed operations into YAML-layer stack entries.
fn yaml_layer(run: &mut PartialCanonicalRun) -> Vec<(OpSource, CanonicalOverlay)> {
    std::mem::take(&mut run.yaml_operations)
        .into_iter()
        .map(|(key, overlay)| (OpSource::key(key), overlay))
        .collect()
}

/// One oracle-backed environment fallback: the variable only fills a runtime
/// field that the run's own YAML leaves unauthored.
struct EnvironmentFallback {
    env_var: &'static str,
    /// `None` for an unrelated overlay; `Some` with the field's authoredness
    /// for an operation on the field.
    yaml_authorship: fn(&CanonicalOverlay) -> Option<bool>,
}

/// The fallback variables. The host follows the oracle's string truthiness;
/// the port and the realtime interval are authored when non-null.
const ENVIRONMENT_FALLBACKS: [EnvironmentFallback; 3] = [
    EnvironmentFallback {
        env_var: crate::resolve::options::config::env::API_SERVER_HOST_ENV,
        yaml_authorship: api_host_authorship,
    },
    EnvironmentFallback {
        env_var: crate::resolve::options::config::env::API_SERVER_PORT_ENV,
        yaml_authorship: api_port_authorship,
    },
    EnvironmentFallback {
        env_var: crate::resolve::options::config::env::REALTIME_METRICS_INTERVAL_ENV,
        yaml_authorship: stats_interval_authorship,
    },
];

/// Whether `env_var` only fills a runtime field that the run's own YAML leaves
/// unauthored (`CLI > YAML > env > default`), rather than overriding YAML.
pub(crate) fn is_environment_fallback(env_var: &str) -> bool {
    ENVIRONMENT_FALLBACKS
        .iter()
        .any(|fallback| fallback.env_var == env_var)
}

fn api_host_authorship(overlay: &CanonicalOverlay) -> Option<bool> {
    match overlay {
        CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(host))) => Some(
            crate::resolve::options::config::env::api_host_is_authored(host.as_deref()),
        ),
        _ => None,
    }
}

fn api_port_authorship(overlay: &CanonicalOverlay) -> Option<bool> {
    match overlay {
        CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiPort(port))) => {
            Some(port.is_some())
        }
        _ => None,
    }
}

fn stats_interval_authorship(overlay: &CanonicalOverlay) -> Option<bool> {
    match overlay {
        CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::StatsInterval(
            interval,
        ))) => Some(interval.is_some()),
        _ => None,
    }
}

/// Whether this stack's last YAML operation on the fallback's field authors a
/// value.
fn stack_yaml_authors(
    stack: &[(OpSource, CanonicalOverlay)],
    fallback: &EnvironmentFallback,
) -> bool {
    stack
        .iter()
        .rev()
        .filter(|(source, _)| source.layer == Layer::Yaml)
        .find_map(|(_, overlay)| (fallback.yaml_authorship)(overlay))
        .unwrap_or(false)
}

/// Drop one recorded environment fallback when this stack's own YAML authors
/// its field. The operation was already parsed and validated when the
/// environment layer was recorded, so suppression never hides a malformed
/// value.
fn drop_shadowed_environment_fallback(
    stack: &mut Vec<(OpSource, CanonicalOverlay)>,
    fallback: &EnvironmentFallback,
) {
    if !stack_yaml_authors(stack, fallback) {
        return;
    }
    stack.retain(|(source, overlay)| {
        !(source.layer == Layer::Env
            && matches!(source.spelling, Spelling::Env(var) if var == fallback.env_var)
            && (fallback.yaml_authorship)(overlay).is_some())
    });
}

/// Whether the last CLI API-host operation is an explicitly empty string.
/// Nonempty CLI hosts retain their ordinary top-layer precedence.
fn stack_has_empty_cli_api_host(stack: &[(OpSource, CanonicalOverlay)]) -> bool {
    stack
        .iter()
        .rev()
        .filter(|(source, _)| source.layer == Layer::Cli)
        .find_map(|(_, overlay)| match overlay {
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(host))) => {
                Some(host.as_deref() == Some(""))
            }
            _ => None,
        })
        .unwrap_or(false)
}

/// The validated host recorded by the environment layer, used only after the
/// prepared run has passed authored-presence validation. Empty YAML/CLI hosts
/// must remain `Some("")` until that validation has required an effective port.
fn api_host_environment_fallback(stack: &[(OpSource, CanonicalOverlay)]) -> Option<String> {
    use crate::resolve::options::config::env::API_SERVER_HOST_ENV;

    stack.iter().rev().find_map(|(source, overlay)| {
        if source.layer != Layer::Env
            || !matches!(source.spelling, Spelling::Env(var) if var == API_SERVER_HOST_ENV)
        {
            return None;
        }
        match overlay {
            CanonicalOverlay::RuntimeField(RuntimeOverlay::Field(RuntimeOp::ApiHost(host))) => {
                host.clone()
            }
            _ => None,
        }
    })
}

/// Decide the oracle-backed API host/port and realtime-interval environment
/// fallbacks against each replayed stack's own YAML. A sweep coordinate can
/// therefore add, replace, null, or omit a value without inheriting the base
/// document's suppression decision. A later nonempty CLI value still replays
/// above the filtered environment layer.
fn drop_shadowed_environment_fallbacks(stack: &mut Vec<(OpSource, CanonicalOverlay)>) {
    // An empty CLI host masks the YAML host and keeps the env/default fallback.
    let empty_cli_api_host = stack_has_empty_cli_api_host(stack);
    for fallback in &ENVIRONMENT_FALLBACKS {
        if empty_cli_api_host
            && fallback.env_var == crate::resolve::options::config::env::API_SERVER_HOST_ENV
        {
            continue;
        }
        drop_shadowed_environment_fallback(stack, fallback);
    }
}

/// Which authoring bookkeeping an operation-stack replay performs alongside
/// the overlay application.
///
/// Both bookkeeping outputs are read only by materialization, never by an
/// overlay application, so a caller that reads one resolved section and
/// discards the rest of the run does not need them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReplayBookkeeping {
    /// Merge the authored input-config datasets and record every overlay's
    /// authoring provenance. Every materializing caller uses this.
    Full,
    /// Apply the overlays only. For a caller that reads one resolved section
    /// and discards the run.
    SectionRead,
}

/// The telemetry sources a resolved plan enables, as a `--dry-run`
/// suppression message needs them.
///
/// [`PartialCanonicalPlan::resolved_telemetry_sources`] produces this from the
/// replayed operation stack, so it reflects the same enablement and precedence
/// preparation applies rather than the raw authored records.
#[derive(Clone, Debug, Default)]
pub struct ResolvedTelemetrySources {
    /// Scrape targets the resolved server-metrics collector enables; empty
    /// when the collector is disabled.
    pub server_metrics_urls: Vec<String>,
    /// The resolved GPU-telemetry section when the collector is enabled, so
    /// the caller can decide whether it names a source to collect.
    pub gpu_telemetry: Option<GpuTelemetryConfig>,
    /// Whether the plan's authoring records name a GPU-telemetry *source*,
    /// read from authored-field presence rather than from value equality with
    /// the defaults. A user who writes `collector: dcgm` authored a collector
    /// even though `dcgm` is the default value; comparing the resolved value
    /// against the default made that explicit selection look unauthored and
    /// suppressed it in silence.
    pub gpu_telemetry_authors_a_source: bool,
}

/// The `gpu_telemetry` wire paths that name a collection source.
///
/// `enabled` is deliberately absent: it is a toggle, not a source, and it is
/// the only leaf a CLI-only converter authors (`converter_authors =
/// "gpu_telemetry.enabled"`), so treating membership here as authorship would
/// make every bare `--dry-run` warn. An authored `enabled` is still intent
/// through its own check in
/// [`PartialCanonicalPlan::authored_gpu_telemetry_source`]: `gpuTelemetry:
/// {enabled: true}` turns on the default DCGM collector and warns, while
/// `gpuTelemetry: {}` folds the same value without authoring the leaf and
/// stays silent. The two are distinguishable only by the provenance record,
/// not by the resolved value.
const GPU_TELEMETRY_SOURCE_FIELDS: [&str; 4] = [
    "gpu_telemetry.collector",
    "gpu_telemetry.mode",
    "gpu_telemetry.metrics_file",
    "gpu_telemetry.urls",
];

/// The effective enablement of a telemetry owner, without a detector.
///
/// `materialize_server_metrics` / `materialize_gpu_telemetry` resolve an
/// `Auto` toggle through detection; neither toggle has an authoring surface
/// that spells `auto` (`auto = forbidden` on both switches), so the resolved
/// value is the explicit overlay when one exists and the section's own
/// `enabled` member (default `true`) otherwise. `Auto` is treated as the
/// default rather than guessed.
fn resolved_telemetry_enabled(authored: AuthoredValue<bool>, section: Option<bool>) -> bool {
    match authored {
        AuthoredValue::Explicit(value) => value,
        AuthoredValue::Auto | AuthoredValue::Absent => section.unwrap_or(true),
    }
}

/// Whether a resolved `gpu_telemetry` section differs from the wire default.
///
/// Only a fallback for a plan that carries no authored-field provenance: it
/// cannot see an explicitly authored default (`collector: dcgm`), which is the
/// false negative [`PartialCanonicalPlan::authored_gpu_telemetry_source`]
/// exists to avoid. Production plans always carry provenance, so this branch
/// serves synthetic CLI-only test plans.
fn gpu_telemetry_differs_from_default(config: &GpuTelemetryConfig) -> bool {
    let default = GpuTelemetryConfig::default();
    config.collector != default.collector
        || config.mode != default.mode
        || config.metrics_file.is_some()
        || !config.urls.is_empty()
}

/// Whether an authored-field projection path names `field` or a leaf below it.
///
/// The document walk records a scalar leaf as its own path
/// (`gpu_telemetry.collector`) and a list leaf per element
/// (`gpu_telemetry.urls.0`), so a field is authored when a recorded path is
/// the field or sits below it.
fn path_is_field_or_below(path: &str, field: &str) -> bool {
    path == field
        || path
            .strip_prefix(field)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// The derivation label `profile` gives the overlays a `--dry-run` derives
/// (the `GpuTelemetryEnabled` / `ServerMetricsEnabled` force-offs).
///
/// A reader of the resolved plan must not treat them as authored intent: they
/// are the suppression itself, not the source it suppresses. Sharing the
/// constant keeps the label from drifting between the writer and the reader.
pub const DRY_RUN_DERIVED_LABEL: &str = "dry run";

/// Whether `source` is one of the `--dry-run` derivation's own overlays.
fn is_dry_run_derived(source: &OpSource) -> bool {
    source.layer == Layer::Cli
        && matches!(&source.spelling, Spelling::Derived(label) if *label == DRY_RUN_DERIVED_LABEL)
}

impl PartialCanonicalPlan {
    #[cfg(any(test, feature = "test-util"))]
    pub fn cli_only() -> Self {
        Self {
            run: testing_run(),
            operations: CanonicalOperationBags::default(),
            input_config_fields_are_converter_defaults: false,
        }
    }

    /// Start from typed CLI-only authoring. The input contains no Config-v2
    /// base nodes, so all defaults still resolve in `prepare`.
    /// Start from typed CLI-only authoring. The input contains no Config-v2
    /// base nodes, so all defaults still resolve in `prepare`. The converter
    /// authors its scalar-section defaults even on a minimal CLI (the
    /// declarations' `converter_authors` leaves); the CLI-built phase and
    /// dataset items' always-authored fields ride the lowerings' capture.
    pub fn from_cli_only(mut run: PartialCanonicalRun) -> Self {
        run.config.input_config_fields = Some(
            crate::resolve::options::canonical_options::cli_converter_authored_fields()
                .map(str::to_owned)
                .collect(),
        );
        Self {
            run,
            operations: CanonicalOperationBags::default(),
            input_config_fields_are_converter_defaults: true,
        }
    }

    pub fn from_config_v2(mut run: PartialCanonicalRun) -> Self {
        let operations = CanonicalOperationBags {
            stack: yaml_layer(&mut run),
            ..CanonicalOperationBags::default()
        };
        Self {
            run,
            operations,
            input_config_fields_are_converter_defaults: false,
        }
    }

    /// Reapply the already parsed environment and CLI operations to a
    /// distinct Config-v2 coordinate base. This intentionally retains the
    /// operations as their owning typed overlays; serializing a prepared run
    /// and applying a JSON patch would replace unrelated list members
    /// (notably `phases`).
    pub fn reapply_cli_overlays_to(&self, mut run: PartialCanonicalRun) -> Self {
        let mut stack = yaml_layer(&mut run);
        run.config.datasets.cli.resolved = self.run.config.datasets.cli.resolved.clone();
        run.config.datasets.resolved_prompt_files =
            self.run.config.datasets.resolved_prompt_files.clone();
        stack.extend(
            self.operations
                .stack
                .iter()
                .filter(|(source, _)| matches!(source.layer, Layer::Env | Layer::Cli))
                .cloned(),
        );
        Self {
            run,
            operations: CanonicalOperationBags {
                stack,
                input_config_fields: self.operations.input_config_fields.clone(),
                input_config_datasets: self.operations.input_config_datasets.clone(),
                ..CanonicalOperationBags::default()
            },
            // The coordinate base supplies this run's authored-field
            // projection; it is never the CLI converter's default seed.
            input_config_fields_are_converter_defaults: false,
        }
    }

    /// Record one authoring operation in its source's layer.
    pub fn apply(&mut self, source: OpSource, overlay: CanonicalOverlay) {
        self.operations.stack.push((source, overlay));
    }

    /// Every command-line flag the stack records, as the user spelled it
    /// (`--streaming`, `--no-streaming`).
    pub fn cli_flags(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.operations
            .stack
            .iter()
            .filter_map(|(source, _)| match source.spelling {
                Spelling::Flag(flag) if source.layer == Layer::Cli => Some(flag),
                _ => None,
            })
    }

    /// Whether the effective CLI API-host operation is explicitly empty. The
    /// `--show-env` caller uses this to keep an empty CLI host from being
    /// reported as the winning value while replay applies the env/default
    /// fallback instead.
    pub fn has_empty_cli_api_host(&self) -> bool {
        stack_has_empty_cli_api_host(&self.operations.stack)
    }

    /// The fallback variables (`AIPERF_API_SERVER_HOST`,
    /// `AIPERF_API_SERVER_PORT`, `AIPERF_UI_REALTIME_METRICS_INTERVAL`) whose
    /// field this plan's own YAML layer authors, judged by the predicate the
    /// replay uses to drop them. `--show-env` reports these fields' YAML
    /// provenance from this set: the plan holds the environment-substituted,
    /// rendered YAML value, whereas a document probe could see an unrendered
    /// `${VAR}` reference or template.
    pub fn yaml_authored_environment_fallbacks(&self) -> BTreeSet<&'static str> {
        ENVIRONMENT_FALLBACKS
            .iter()
            .filter(|fallback| stack_yaml_authors(&self.operations.stack, fallback))
            .map(|fallback| fallback.env_var)
            .collect()
    }

    /// Record a command-line operation authored by `flag`.
    pub fn apply_flag(&mut self, flag: &'static str, overlay: CanonicalOverlay) {
        self.apply(OpSource::flag(flag), overlay);
    }

    /// Record a CLI-layer value the compiler derives (labelled `label`).
    pub fn apply_derived(&mut self, label: &'static str, overlay: CanonicalOverlay) {
        self.apply(OpSource::derived(Layer::Cli, label), overlay);
    }

    /// Test helper: a CLI-layer operation without a user spelling.
    #[cfg(test)]
    pub(crate) fn apply_overlay(&mut self, overlay: CanonicalOverlay) {
        self.apply_derived("test", overlay);
    }

    /// Preserve an authored dataset-path spelling independently of its execution path.
    pub fn capture_input_path(&mut self, index: usize, path: PathBuf) {
        self.operations
            .input_config_datasets
            .entry(index)
            .or_default()
            .path = Some(path);
    }

    /// Reuse sparse authoring folds without applying them to execution policy.
    /// Lower the CLI dataset layer through `stage` against the authored
    /// dataset without applying it, surfacing the layer's authoring errors at
    /// compile time where the matching builders once ran. The layer's file
    /// reads resolve here, once: the resolution is recorded on the plan, so
    /// every later materialization replays it instead of re-reading the
    /// filesystem per coordinate.
    pub fn validate_dataset_cli_layer(
        &mut self,
        stage: crate::resolve::options::canonical_options::dataset::DatasetLayerStage,
    ) -> Result<()> {
        let mut datasets = self
            .clone()
            .apply_operation_stack_section()?
            .config
            .datasets;
        let config_authored = datasets.config.is_some();
        let mut cli = datasets.cli.clone();
        if cli.resolved.is_none()
            && let Some(resolved) = cli.resolve_file_reads(stage)?
        {
            cli.resolved = Some(resolved.clone());
            self.run.config.datasets.cli.resolved = Some(resolved);
        }
        let mut values = datasets
            .config
            .take()
            .unwrap_or_else(|| vec![default_dataset()]);
        let cli_overlays = crate::resolve::options::canonical_options::dataset::lower_cli_datasets(
            &mut values,
            config_authored,
            &cli,
            stage,
            None,
            &datasets.authored_media_batch,
        )?;
        let position = cli.position.min(datasets.overlays.len());
        datasets.overlays.splice(position..position, cli_overlays);
        for path in effective_dataset_prompt_files(&datasets, values.len())?.into_values() {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                self.run.config.datasets.resolved_prompt_files.entry(path)
            {
                let text =
                    crate::resolve::options::config::values::read_system_prompt_file(entry.key())?;
                ensure!(
                    !text.trim().is_empty(),
                    "system prompt file {} must not be blank",
                    entry.key().display()
                );
                entry.insert(Arc::from(text));
            }
        }
        Ok(())
    }

    /// Preserve coordinate-specific file snapshots without replacing its authoring.
    pub fn retain_dataset_prompt_snapshots_from(&mut self, other: &Self) {
        self.run
            .config
            .datasets
            .resolved_prompt_files
            .extend(other.run.config.datasets.resolved_prompt_files.clone());
    }

    /// Lower the CLI phase layer against the authored phase list without
    /// applying any selected operation, surfacing the layer's authoring
    /// errors at compile time.
    pub fn validate_phase_cli_layer(&self) -> Result<()> {
        let phases = self.clone().apply_operation_stack_section()?.config.phases;
        let config_authored = phases.config.is_some();
        let mut values = phases.config.unwrap_or_else(|| vec![default_phase()]);
        crate::resolve::options::canonical_options::phase::lower_cli_phases(
            &mut values,
            config_authored,
            &phases.cli,
            None,
        )
        .map(|_| ())
    }

    pub(crate) fn apply_static_coordinate(&mut self, overlay: CanonicalOverlay) {
        self.apply(
            OpSource {
                layer: Layer::StaticCoordinate,
                spelling: Spelling::Coordinate("static coordinate".to_owned()),
            },
            overlay,
        );
    }

    /// Record a static-coordinate-layer value the compiler derives for one
    /// coordinate (labelled `label`), rather than one the coordinate binds.
    pub fn apply_static_derived(&mut self, label: &'static str, overlay: CanonicalOverlay) {
        self.apply(OpSource::derived(Layer::StaticCoordinate, label), overlay);
    }

    pub fn apply_trial_identity(&mut self, overlay: CanonicalOverlay) {
        self.apply(
            OpSource::derived(Layer::TrialIdentity, "trial identity"),
            overlay,
        );
    }

    /// Apply one helper proposal after Rust has validated it against its
    /// initialized domain. Dynamic policy never mutates another layer.
    pub fn apply_dynamic_suggestion(&mut self, overlay: CanonicalOverlay) {
        self.apply(
            OpSource {
                layer: Layer::Adaptive,
                spelling: Spelling::Coordinate("adaptive suggestion".to_owned()),
            },
            overlay,
        );
    }

    /// Resolve frontend-owned plotting policy without preparing execution state.
    ///
    /// Plotting happens once after the whole profile operation, so adaptive
    /// search and fixed multi-run modes must not infer this policy from an
    /// arbitrary child run.
    pub fn post_run_plot_policy(self) -> Result<(bool, bool)> {
        let run = self.apply_operation_stack_section()?;
        let artifacts = materialize_artifacts(run.config.artifacts, run.config.artifacts_overlays)?;
        Ok((artifacts.auto_plot, artifacts.plot_required))
    }

    /// Resolve the scheduling seed without preparing or validating a run.
    ///
    /// Static-matrix scheduling needs this value before it creates concrete
    /// coordinate/trial plans. Running the final preparation pass here would
    /// validate an incomplete base plan that is never executed.
    pub fn scheduling_seed(self) -> Result<Option<u64>> {
        let run = self.apply_operation_stack_section()?;
        resolve_non_auto(run.random_seed, || None, "run.random_seed")
    }

    /// Resolve profiling concurrency for scheduler metadata only.
    ///
    /// This applies the same typed phase operations and automatic phase-kind
    /// detection as final preparation, but deliberately does not validate or
    /// frame the unfinished coordinate.
    pub fn scheduling_profiling_concurrency(
        self,
        detector: &mut impl CanonicalDetector,
    ) -> Result<u32> {
        let run = self.apply_operation_stack_section()?;
        let scenario = run
            .config
            .scenario
            .clone()
            .resolve_optional()
            .and_then(|name| crate::agentx::scenario::get_scenario(&name));
        let phases = materialize_phases(
            run.config.phases,
            detector,
            &mut Vec::new(),
            scenario.as_ref(),
            None,
            false,
        )?;
        Ok(phases
            .iter()
            .find(|phase| phase.common.kind == Some(PhaseRole::Profiling))
            .and_then(|phase| match phase.kind {
                PhaseKind::Concurrency { concurrency } => Some(concurrency),
                PhaseKind::Poisson { concurrency, .. }
                | PhaseKind::Gamma { concurrency, .. }
                | PhaseKind::NeymanScott { concurrency, .. }
                | PhaseKind::BartlettLewis { concurrency, .. }
                | PhaseKind::Cox { concurrency, .. }
                | PhaseKind::Constant { concurrency, .. } => concurrency,
                PhaseKind::UserCentric { concurrency, .. }
                | PhaseKind::FixedSchedule { concurrency, .. } => concurrency,
                // A `source_paced` concurrency counts root sessions, not
                // requests, so it is no request concurrency target.
                PhaseKind::SourcePaced { .. } => None,
            })
            .unwrap_or(1))
    }

    /// Compute the oracle's automatic per-run artifact subdirectory name for
    /// this plan's effective model/endpoint/stimulus view.
    ///
    /// Ports `ArtifactDirResolver._compute_artifact_name`: the oracle names the shared base
    /// directory once from the first variation-resolved config, so callers
    /// pass a plan that already carries the first static coordinate's values.
    /// Naming replays the same typed overlays as preparation but deliberately
    /// skips validation and endpoint detection — endpoint type is not
    /// auto-detectable anyway (the reserved `auto` spelling is refused on
    /// both authoring surfaces), and the oracle has no endpoint-type
    /// auto-detection to match.
    pub fn artifact_subdir_name(
        self,
        detector: &mut impl CanonicalDetector,
    ) -> Result<Option<String>> {
        let run = self.apply_operation_stack_section()?;
        let scenario = run
            .config
            .scenario
            .clone()
            .resolve_optional()
            .and_then(|name| crate::agentx::scenario::get_scenario(&name));
        let models = materialize_models(run.config.models)?;
        let endpoint_type = naming_endpoint_type(&run.config.endpoint);
        let phases = materialize_phases(
            run.config.phases,
            detector,
            &mut Vec::new(),
            scenario.as_ref(),
            None,
            false,
        )?;
        Ok(
            crate::resolve::options::artifact_name::compose_artifact_subdir(
                &models,
                &endpoint_type.0,
                &phases,
            ),
        )
    }

    /// The authored model names after the operation stack resolves, or `None`
    /// when no surface authored a model list.
    ///
    /// Reads the same resolved value `materialize_models` consumes, so a
    /// caller resolving an endpoint-discovered model sees exactly the authored
    /// list the plan would otherwise materialize. The reserved `auto` spelling
    /// arrives as an ordinary explicit name; the caller owns its meaning.
    pub fn resolved_model_names(&self) -> Result<Option<Vec<String>>> {
        let partial = self.clone().apply_operation_stack_section()?;
        Ok(match partial.config.models.items {
            AuthoredValue::Explicit(items) => {
                Some(items.into_iter().map(|item| item.name).collect())
            }
            AuthoredValue::Absent | AuthoredValue::Auto => None,
        })
    }

    /// The authoring source of the list [`Self::resolved_model_names`]
    /// returns, or `None` when no surface authored one.
    ///
    /// The resolved list is the winning `ModelItems` operation: the highest
    /// precedence layer, and — within a layer — the one inserted last, which
    /// is exactly the operation the stable layer sort in `replay_operations`
    /// applies last. A caller that must decide something from argv alone can
    /// therefore tell a flag-authored list (`Layer::Cli`) from one a Config v2
    /// document, an environment variable, or a derived source authored.
    pub fn resolved_model_names_source(&self) -> Option<OpSource> {
        self.operations
            .stack
            .iter()
            .filter(|(_, overlay)| matches!(overlay, CanonicalOverlay::ModelItems(_)))
            // `max_by_key` returns the last equally-maximal element, so the
            // tie-break matches the stable layer sort's insertion order.
            .max_by_key(|(source, _)| source.layer)
            .map(|(source, _)| source.clone())
    }

    /// The scenario name after the operation stack resolves, including a
    /// Config-v2-authored value overlaid by any higher-precedence CLI layer.
    /// Runtime scenario defaults use this resolved name rather than inspecting
    /// only the invocation's `--scenario` flag.
    pub fn resolved_scenario(&self) -> Result<Option<String>> {
        Ok(self
            .clone()
            .apply_operation_stack_section()?
            .config
            .scenario
            .resolve_optional())
    }

    /// The transport the operation stack resolves to.
    ///
    /// Replays the stack exactly as preparation does
    /// ([`Self::apply_operation_stack_section`]) and returns the value the
    /// resolver lands on, so a caller asking "does this plan select the
    /// dry-run transport?" sees the same answer `prepare` acts on. Reading
    /// the operation records directly would instead expose insertion order,
    /// where a YAML-layer operation can be recorded after a CLI one.
    pub fn resolved_transport(&self) -> Result<AuthoredValue<Transport>> {
        Ok(self
            .clone()
            .apply_operation_stack_section()?
            .config
            .transport)
    }

    /// The telemetry sources the resolved plan enables, as a `--dry-run`
    /// suppression message needs them.
    ///
    /// Replays the stack exactly as preparation does and reads the resolved
    /// `server_metrics` and `gpu_telemetry` owners, so enablement authored by
    /// any layer — a Config-v2 `enabled: false`, a `--no-server-metrics` /
    /// `--no-gpu-telemetry` switch, or a later CLI overlay — is honoured with
    /// the same precedence `prepare` applies. A disabled collector
    /// contributes no source: a dry run suppresses nothing the run was not
    /// already going to collect, so warning about it would be noise.
    ///
    /// The dry run's own derived force-off
    /// ([`DRY_RUN_DERIVED_LABEL`]) is excluded from the replay: it is the
    /// suppression rather than authored intent, so a plan that already
    /// carries it still reports what the dry run suppressed.
    ///
    /// GPU-telemetry source authorship is read from the plan's authoring
    /// records ([`Self::authored_gpu_telemetry_source`]), not from the
    /// resolved values: an explicitly authored `collector: dcgm` equals the
    /// default and would otherwise look unauthored.
    pub fn resolved_telemetry_sources(&self) -> Result<ResolvedTelemetrySources> {
        let mut plan = self.clone();
        plan.operations
            .stack
            .retain(|(source, _)| !is_dry_run_derived(source));
        let partial = plan.apply_operation_stack_section()?;
        let server_metrics = partial.config.server_metrics;
        let server_metrics_enabled = resolved_telemetry_enabled(
            server_metrics.enabled,
            server_metrics.config.as_ref().map(|config| config.enabled),
        );
        let server_metrics_urls = if server_metrics_enabled {
            server_metrics
                .config
                .map(|config| config.urls)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let gpu_telemetry = partial.config.gpu_telemetry;
        let gpu_telemetry_enabled = resolved_telemetry_enabled(
            gpu_telemetry.enabled,
            gpu_telemetry.config.as_ref().map(|config| config.enabled),
        );
        let gpu_telemetry_authors_a_source = gpu_telemetry_enabled
            && self.authored_gpu_telemetry_source(gpu_telemetry.config.as_ref());
        Ok(ResolvedTelemetrySources {
            server_metrics_urls,
            gpu_telemetry: gpu_telemetry.config.filter(|_| gpu_telemetry_enabled),
            gpu_telemetry_authors_a_source,
        })
    }

    /// Whether the plan's authoring records name a GPU-telemetry source.
    ///
    /// Authorship is read from presence, never from value equality with the
    /// defaults. Three records carry it:
    ///
    /// - The Config-v2 document walk records the exact authored leaves in
    ///   `input_config_fields` (`gpu_telemetry.collector` is present for a
    ///   user who wrote `collector: dcgm`, and a list leaf appears per element
    ///   as `gpu_telemetry.urls.0`), so an explicitly selected default
    ///   collector is still authored intent.
    /// - A CLI `--gpu-telemetry` flag records a whole-section
    ///   [`CanonicalOverlay::GpuTelemetry`] only when the flag was passed, so
    ///   its presence in the stack is authorship. A bare `--gpu-telemetry`
    ///   records a CLI-layer `GpuTelemetryEnabled(Explicit(true))` instead,
    ///   which asks for the default source and is authorship too.
    /// - An authored `gpu_telemetry.enabled` is intent too: `enabled: true`
    ///   turns on the default DCGM collector, which is a real source. It is
    ///   read from the same projection, but only when that projection is not
    ///   the CLI converter's default seed ([`Self::from_cli_only`]): the
    ///   converter authors `gpu_telemetry.enabled` on every minimal CLI
    ///   (`converter_authors`), so counting presence there would make every
    ///   bare `--dry-run` warn. A converter default is not authored intent.
    ///
    /// A plan with no provenance (`input_config_fields` is `None`; synthetic
    /// CLI-only test plans) falls back to the resolved value so a directly
    /// installed non-default section still reports.
    fn authored_gpu_telemetry_source(&self, resolved: Option<&GpuTelemetryConfig>) -> bool {
        if let Some(fields) = &self.run.config.input_config_fields {
            let authors_source = GPU_TELEMETRY_SOURCE_FIELDS.iter().any(|field| {
                fields
                    .iter()
                    .any(|path| path_is_field_or_below(path, field))
            }) || self.operations.stack.iter().any(|(source, overlay)| {
                !is_dry_run_derived(source)
                    && match overlay {
                        CanonicalOverlay::GpuTelemetry(_) => true,
                        // A bare CLI `--gpu-telemetry` names no source but
                        // explicitly asks for the default one.
                        CanonicalOverlay::GpuTelemetryEnabled(AuthoredValue::Explicit(true)) => {
                            source.layer == Layer::Cli
                        }
                        _ => false,
                    }
            });
            let authors_enable = !self.input_config_fields_are_converter_defaults
                && fields
                    .iter()
                    .any(|path| path_is_field_or_below(path, "gpu_telemetry.enabled"));
            return authors_source || authors_enable;
        }
        resolved.is_some_and(gpu_telemetry_differs_from_default)
    }

    fn apply_operation_stack(mut self) -> Result<PartialCanonicalRun> {
        let operations = std::mem::take(&mut self.operations);
        self.replay_operations(operations, ReplayBookkeeping::Full)?;
        Ok(self.run)
    }

    /// Replay the recorded operation bag for a caller that reads resolved
    /// policy out of the run and discards it (`validate_dataset_cli_layer`,
    /// `validate_phase_cli_layer`, `resolved_model_names`,
    /// `scheduling_profiling_concurrency`, `scheduling_seed`,
    /// `post_run_plot_policy`, `artifact_subdir_name`).
    ///
    /// The overlay application is the same as [`Self::apply_operation_stack`];
    /// only the authoring bookkeeping is skipped. Both bookkeeping outputs are
    /// read exclusively by materialization (`input_config_fields` at
    /// `materialize_*`, `input_config_datasets` at the run's input-config
    /// projection) and never by an overlay application, so a reader of the
    /// resolved run cannot observe them.
    ///
    /// Callers holding `&self` clone first, as they do around
    /// [`Self::apply_operation_stack`].
    fn apply_operation_stack_section(mut self) -> Result<PartialCanonicalRun> {
        let operations = std::mem::take(&mut self.operations);
        self.replay_operations(operations, ReplayBookkeeping::SectionRead)?;
        Ok(self.run)
    }

    /// Apply `operations` onto this plan's run in layer order.
    fn replay_operations(
        &mut self,
        operations: CanonicalOperationBags,
        bookkeeping: ReplayBookkeeping,
    ) -> Result<()> {
        if bookkeeping == ReplayBookkeeping::Full {
            for (index, authored) in operations.input_config_datasets {
                let target = self
                    .run
                    .config
                    .input_config_datasets
                    .entry(index)
                    .or_default();
                if authored.path.is_some() {
                    target.path = authored.path;
                }
                if authored.name.is_some() {
                    target.name = authored.name;
                }
            }
            if let Some(fields) = &mut self.run.config.input_config_fields {
                fields.extend(operations.input_config_fields);
            }
        }
        let _declared_expansion_environment = operations.expansion_environment;
        let mut stack = operations.stack;
        drop_shadowed_environment_fallbacks(&mut stack);
        // Stable: insertion order holds within a layer.
        stack.sort_by_key(|(source, _)| source.layer);
        for (source, overlay) in stack {
            if bookkeeping == ReplayBookkeeping::Full {
                if source.layer >= Layer::StaticCoordinate {
                    self.refresh_replacement_input_paths(&overlay);
                }
                // The Config v2 document's provenance still comes from its
                // document walk (`input_config_provenance::config_fields`).
                if source.layer != Layer::Yaml
                    && let Some(fields) = &mut self.run.config.input_config_fields
                {
                    crate::resolve::options::input_config_provenance::capture_overlay(
                        fields, &overlay,
                    );
                }
            }
            self.apply_one_overlay(overlay)?;
        }
        self.recompute_coordinate_cli_contexts();
        Ok(())
    }

    /// Refresh CLI facts derived from the authored dataset after every layer,
    /// including the coordinate, has been applied. Section readers and final
    /// preparation must see the same coordinate-local dataset and phase policy.
    fn recompute_coordinate_cli_contexts(&mut self) {
        let PartialConfig {
            datasets, phases, ..
        } = &mut self.run.config;
        let mut values = datasets.config.as_deref().unwrap_or(&[]);
        // Sparse discovery has not materialized yet. Fold source replacements
        // and format-only discovery in their actual order, borrowing nodes so
        // even inline corpora are not cloned or rewritten for policy reads.
        let mut resolved_remote_format = None;
        if values.len() == 1 {
            for selected in &datasets.overlays {
                if resolve_dataset_selector(&selected.selector, values.len()).ok() != Some(0) {
                    continue;
                }
                match &selected.overlay {
                    DatasetOverlay::Replace(value) => {
                        values = std::slice::from_ref(value);
                        resolved_remote_format = None;
                    }
                    DatasetOverlay::ResolvedRemoteFormat { source, format }
                        if resolved_remote_format.is_none()
                            && matches!(values, [Dataset::File(file)]
                                if file.format.is_none()
                                    && file.path.as_deref() == Some(source.as_str()))
                            && crate::dataset::remote_ref::is_remote_ref(source) =>
                    {
                        resolved_remote_format = Some(format.as_str());
                    }
                    _ => {}
                }
            }
        }
        datasets
            .cli
            .recompute_coordinate_context(values, resolved_remote_format);
        let source_paced_dataset = datasets
            .cli
            .source_paced_dataset(values, resolved_remote_format);
        if let Some(context) = phases.cli.context.as_mut() {
            context.source_paced_dataset = source_paced_dataset;
        }
    }

    /// Coordinate-or-later replacements author a new path; CLI constructors retain the
    /// original spelling captured before their eager absolute-path lowering.
    fn refresh_replacement_input_paths(&mut self, overlay: &CanonicalOverlay) {
        let replacement = |dataset: &Dataset| match dataset {
            Dataset::File(file) => file.path.as_deref().map(PathBuf::from),
            _ => None,
        };
        if let CanonicalOverlay::Dataset(selected) = overlay
            && let DatasetOverlay::Replace(dataset) = &selected.overlay
        {
            let index = match selected.selector {
                DatasetSelector::Only => 0,
                #[cfg(test)]
                DatasetSelector::Index(index) => index,
            };
            self.run
                .config
                .input_config_datasets
                .entry(index)
                .or_default()
                .path = replacement(dataset);
        }
    }

    fn apply_document_section(&mut self, section: DocumentSection) {
        let config = &mut self.run.config;
        match section {
            DocumentSection::Variables(value) => self.run.variables.config = Some(value),
            DocumentSection::UserFileTemplates(value) => {
                self.run.user_files_templates.config = Some(value);
            }
            DocumentSection::Artifacts(value) => config.artifacts.config = Some(value),
            DocumentSection::Metadata(value) => config.metadata.config = Some(value),
            DocumentSection::Logging(value) => config.logging.config = Some(value),
            DocumentSection::GpuTelemetry(value) => config.gpu_telemetry.config = Some(value),
            DocumentSection::DatasetStreams(value) => config.dataset_streams.config = Some(value),
            DocumentSection::ShadowReplay(value) => config.shadow_replay.config = Some(value),
            DocumentSection::Agent(value) => config.agent.config = Some(value),
            DocumentSection::IgnoreTraceDelays(value) => {
                config.ignore_trace_delays.config = Some(value);
            }
            DocumentSection::GenaiPerfJson(value) => {
                config
                    .export_overlays
                    .push(ExportOverlay::GenaiPerfJson(value));
            }
        }
    }

    fn apply_one_overlay(&mut self, overlay: CanonicalOverlay) -> Result<()> {
        match overlay {
            CanonicalOverlay::DynamicPath { path, value } => {
                self.run.dynamic_paths.push((path, value));
            }
            CanonicalOverlay::ArtifactDir(value) => {
                self.run.artifact_dir = self
                    .run
                    .artifact_dir
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::Trial(value) => {
                self.run.trial = self
                    .run
                    .trial
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::RandomSeed(value) => {
                self.run.random_seed = self.run.random_seed.clone().overlay(value);
            }
            CanonicalOverlay::Variation(value) => {
                self.run.variation = self
                    .run
                    .variation
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::SweepId(value) => {
                self.run.sweep_id = self
                    .run
                    .sweep_id
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::BenchmarkId(value) => {
                self.run.benchmark_id = self
                    .run
                    .benchmark_id
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::ModelItems(value) => {
                self.run.config.models.items = self
                    .run
                    .config
                    .models
                    .items
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::ModelStrategy(value) => {
                self.run.config.models.strategy = self
                    .run
                    .config
                    .models
                    .strategy
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::Endpoint(value) => self.run.config.endpoint.overlays.push(value),
            CanonicalOverlay::TokenizerName(value) => {
                self.run.config.tokenizer.name =
                    self.run.config.tokenizer.name.clone().overlay(value);
            }
            CanonicalOverlay::TokenizerRevision(value) => {
                self.run.config.tokenizer.revision = self
                    .run
                    .config
                    .tokenizer
                    .revision
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::TokenizerTrustRemoteCode(value) => {
                self.run.config.tokenizer.trust_remote_code = self
                    .run
                    .config
                    .tokenizer
                    .trust_remote_code
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::TokenizerApplyChatTemplate(value) => {
                self.run.config.tokenizer.apply_chat_template = self
                    .run
                    .config
                    .tokenizer
                    .apply_chat_template
                    .clone()
                    .overlay(AuthoredValue::Explicit(value));
            }
            CanonicalOverlay::Transport(value) => {
                self.run.config.transport =
                    merge_transport_overlay(self.run.config.transport.clone(), value);
            }
            CanonicalOverlay::TokenizerServerUrl(value) => {
                self.run.config.tokenizer.server_url =
                    self.run.config.tokenizer.server_url.clone().overlay(value);
            }
            CanonicalOverlay::RuntimeField(value) => {
                self.run.config.runtime_overlays.push(value);
            }
            CanonicalOverlay::Logging(value) => self.run.config.logging.cli = Some(value),
            CanonicalOverlay::MetricsField(value) => {
                self.run.config.metrics_overlays.push(value);
            }
            CanonicalOverlay::MetricVisibility(value) => {
                self.run.config.metric_visibility_overlays.push(value);
            }
            CanonicalOverlay::OtelField(value) => {
                self.run.config.otel_overlays.push(value);
            }
            CanonicalOverlay::MlflowField(value) => {
                self.run.config.mlflow_overlays.push(value);
            }
            CanonicalOverlay::WandbField(value) => {
                self.run.config.wandb_overlays.push(value);
            }
            CanonicalOverlay::ArtifactsField(value) => {
                self.run.config.artifacts_overlays.push(value);
            }
            CanonicalOverlay::Dataset(value) => self.run.config.datasets.overlays.push(value),
            CanonicalOverlay::Phase(value) => self.run.config.phases.overlays.push(value),
            CanonicalOverlay::DatasetCliContext(context) => {
                let datasets = &mut self.run.config.datasets;
                datasets.cli.context = Some(context);
                datasets.cli.position = datasets.overlays.len();
            }
            CanonicalOverlay::DatasetField(value) => {
                tracing::trace!(
                    spelling = value.spelling,
                    selector = ?value.selector,
                    "fold dataset CLI field"
                );
                self.run.config.datasets.cli.item.apply(value.field);
            }
            CanonicalOverlay::PhaseField(value) => {
                tracing::trace!(spelling = value.spelling, "fold phase CLI field");
                let cli = &mut self.run.config.phases.cli;
                match value.selector {
                    PhaseSelector::Role(PhaseRole::Warmup) => cli.warmup.apply(value.field),
                    _ => cli.profiling.apply(value.field),
                }
            }
            CanonicalOverlay::PhaseCliContext(context) => {
                self.run.config.phases.cli.context = Some(context);
            }
            CanonicalOverlay::RemoveWarmupPhases => self.run.config.phases.remove_warmup = true,
            CanonicalOverlay::PhaseItems { items, scenario } => {
                // The declared absence policy on the run-level knobs
                // (`absence = derived(PhaseAgenticKnobs::collect)`): the
                // agreed per-phase values fill the run-level slots the
                // document's root keys and the dataset's `synthesis`
                // spelling left absent. The three-spelling conflict policy
                // and the window validation fired at decode; this fold only
                // derives what decode already validated.
                let knobs =
                    crate::resolve::options::canonical_options::phase::PhaseAgenticKnobs::collect(
                        items.iter().map(|(item, _)| item),
                    )?;
                knobs.derive_run_knobs(&mut self.run.config);
                self.run.config.phases.config = Some(
                    crate::resolve::options::canonical_options::phase::lower_phase_items(
                        &items,
                        scenario.as_deref(),
                    )?,
                );
            }
            CanonicalOverlay::DatasetItems {
                items,
                has_trajectory_window,
                uuid_and_strip,
            } => {
                // `dataset.synthesis.trajectoryStart*` is the third spelling
                // of the run-level window: it fills the slots the root keys
                // left absent (the phase spelling's fill runs at its own
                // overlay; the three-spelling agreement check fired at
                // decode, so either order resolves the same pair). The store
                // matches the benchmark owner's generated operations (the
                // `cli` slot; a CLI flag's operation applies in the higher
                // CLI layer and wins).
                if let Some(synthesis) = items.first().and_then(|item| item.synthesis.explicit()) {
                    if self.run.config.trajectory_start_min_ratio.cli.is_none() {
                        self.run.config.trajectory_start_min_ratio.cli =
                            synthesis.trajectory_start_min_ratio;
                    }
                    if self.run.config.trajectory_start_max_ratio.cli.is_none() {
                        self.run.config.trajectory_start_max_ratio.cli =
                            synthesis.trajectory_start_max_ratio;
                    }
                }
                self.run.config.datasets.config = Some(
                    crate::resolve::options::canonical_options::dataset::lower_dataset_items(
                        &items,
                        has_trajectory_window,
                        uuid_and_strip,
                    )?,
                );
                self.run.config.datasets.authored_media_batch = items
                    .iter()
                    .map(
                        crate::resolve::options::canonical_options::dataset::AuthoredMediaBatch::of,
                    )
                    .collect();
                self.run.config.datasets.prompt_files = items
                    .iter()
                    .enumerate()
                    .filter_map(|(index, item)| {
                        item.system_prompt_file
                            .explicit()
                            .cloned()
                            .map(|path| (index, path))
                    })
                    .collect();
            }
            CanonicalOverlay::Document(section) => self.apply_document_section(section),
            // A CLI field overrides only its YAML sibling; `--accuracy-benchmark`
            // alone creates the section.
            CanonicalOverlay::Accuracy(AccuracyOverlay::Field(op)) => {
                use crate::resolve::options::canonical_options::accuracy::AccuracyOp;
                let accuracy = &mut self.run.config.accuracy;
                let base = accuracy.cli.take().or_else(|| accuracy.config.clone());
                let mut section = match (base, &op) {
                    (Some(base), _) => base,
                    (None, AccuracyOp::Benchmark(_)) => Accuracy {
                        benchmark: String::new(),
                        tasks: None,
                        n_shots: None,
                        enable_cot: None,
                        grader: None,
                        grader_engine: None,
                        system_prompt: None,
                        verbose: false,
                    },
                    (None, _) => return Ok(()),
                };
                op.apply(&mut section);
                accuracy.cli = Some(section);
            }
            CanonicalOverlay::GpuTelemetry(value) => {
                self.run.config.gpu_telemetry.config = Some(value)
            }
            CanonicalOverlay::GpuTelemetryEnabled(value) => {
                self.run.config.gpu_telemetry.enabled =
                    self.run.config.gpu_telemetry.enabled.clone().overlay(value);
            }
            CanonicalOverlay::ServerMetricsUrls(value) => {
                self.run
                    .config
                    .server_metrics
                    .config
                    .get_or_insert_with(ServerMetricsConfig::default)
                    .urls = value
            }
            CanonicalOverlay::ServerMetricsFormats(value) => {
                self.run
                    .config
                    .server_metrics
                    .config
                    .get_or_insert_with(ServerMetricsConfig::default)
                    .formats = value
            }
            CanonicalOverlay::ServerMetricsEnabled(value) => {
                self.run.config.server_metrics.enabled = self
                    .run
                    .config
                    .server_metrics
                    .enabled
                    .clone()
                    .overlay(value);
            }
            CanonicalOverlay::ServerMetricsDiscovery(value) => {
                self.run
                    .config
                    .server_metrics
                    .config
                    .get_or_insert_with(ServerMetricsConfig::default)
                    .discovery = value;
            }
            CanonicalOverlay::NetworkLatency(value) => {
                self.run.config.network_latency_overlays.push(value);
            }
            CanonicalOverlay::ContentServer(value) => {
                self.run.config.content_server_overlays.push(value);
            }
            CanonicalOverlay::Benchmark(op) => op.apply(&mut self.run.config),
            CanonicalOverlay::IgnoreTraceDelays(value) => {
                self.run.config.ignore_trace_delays.cli = Some(value);
            }
        }
        Ok(())
    }

    /// Resolve defaults and auto values once, retain detection evidence, and
    /// validate the complete typed run before protocol framing.
    pub fn prepare(
        self,
        detector: &mut impl CanonicalDetector,
        catalog: PlanningCatalog<'_>,
    ) -> Result<PreparedCanonicalRun> {
        let (run, detection_evidence) = self.resolve_for_admission(detector, catalog, false)?;
        Ok(PreparedCanonicalRun {
            request: RunRequestV2 {
                protocol_version: PROTOCOL_V2,
                run,
            },
            detection_evidence,
        })
    }

    /// Resolve credential/deployment admission inputs without granting an
    /// executable prepared-run capability. Only the post-resolution format
    /// refusal for an unresolved remote file is deferred; static validation,
    /// authored-format refusals and local source validation remain mandatory.
    /// Callers must perform ordinary preparation after remote format resolution.
    pub fn project_for_credential_admission(
        self,
        detector: &mut impl CanonicalDetector,
        catalog: PlanningCatalog<'_>,
    ) -> Result<CredentialAdmissionView> {
        self.resolve_for_admission(detector, catalog, true)
            .map(|(run, _)| CredentialAdmissionView { run })
    }

    fn resolve_for_admission(
        self,
        detector: &mut impl CanonicalDetector,
        catalog: PlanningCatalog<'_>,
        allow_unresolved_remote_format: bool,
    ) -> Result<(BenchmarkRun, Vec<DetectionEvidence>)> {
        // `--use-think-time-only` is CLI-only by design (registry exception
        // `cli.use-think-time-only`), so the operation bags are its complete
        // source. Scanning before the replay catches it on every surface path
        // (base run, static coordinates, and trials all converge here).
        let use_think_time_only = self
            .operations
            .stack
            .iter()
            .map(|(_, overlay)| overlay)
            .any(|overlay| {
                matches!(
                    overlay,
                    CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                        overlay: DatasetOverlay::TraceSynthesis(
                            TraceSynthesisOverlay::UseThinkTimeOnly(true)
                        ),
                        ..
                    })
                )
            });
        let api_host_environment_fallback = api_host_environment_fallback(&self.operations.stack);
        let mut http_environment_defaults = http_environment_defaults(&self.operations);
        let partial = self.apply_operation_stack()?;
        for (path, _) in &partial.dynamic_paths {
            match path.strip_prefix("benchmark.").unwrap_or(path) {
                "endpoint.connection_limit" => http_environment_defaults.connection_limit = false,
                "endpoint.keepalive_timeout" => {
                    http_environment_defaults.keepalive_timeout = false;
                }
                "endpoint.http2" => http_environment_defaults.http2 = false,
                _ => {}
            }
        }
        let use_think_time_only =
            use_think_time_only || partial.config.datasets.cli.authors_think_time_only();
        // Post-resolution mutual exclusion: `ignore_trace_delays` resolves from
        // the merged CLI > YAML layers, so the guard holds for the authored
        // `benchmark.dataset.ignoreTraceDelays` home as well as the CLI flag —
        // the raw-args check in `compile_profile_inner` covers only the
        // CLI pair. The check lives at preparation (not inside
        // `apply_operation_stack`) so compile-time artifact naming and
        // scheduling metadata reads stay validation-free; every executed run
        // materializes through here. The message keeps the long-shipped native
        // spelling; the pinned oracle words the same exclusion in reverse.
        let ignore_trace_delays = partial
            .config
            .ignore_trace_delays
            .cli
            .or(partial.config.ignore_trace_delays.config)
            .unwrap_or(false);
        ensure!(
            !(ignore_trace_delays && use_think_time_only),
            "--use-think-time-only and --ignore-trace-delays are mutually exclusive"
        );
        let mut evidence = Vec::new();
        let mut run = materialize_run(partial, detector, &mut evidence)?;
        aiperf_core::endpoints::profile_validation::normalize_streaming(
            &mut run,
            catalog.endpoints,
        );
        if let Some(endpoint) = run.cfg.endpoint.as_mut() {
            endpoint.http_environment_defaults = Some(http_environment_defaults);
        }
        for profile in run.cfg.endpoint_profiles.values_mut() {
            let Some(profile) = profile.as_object_mut() else {
                continue;
            };
            if profile.contains_key("http_environment_defaults") {
                continue;
            }
            let inheritance = aiperf_core::model::exchange::endpoint::HttpEnvironmentDefaults {
                connection_limit: !(profile.contains_key("connection_limit")
                    || profile.contains_key("connectionLimit")),
                keepalive_timeout: !(profile.contains_key("keepalive_timeout")
                    || profile.contains_key("keepaliveTimeout")),
                http2: !profile.contains_key("http2"),
            };
            profile.insert(
                "http_environment_defaults".to_owned(),
                serde_json::json!({
                    "connection_limit": inheritance.connection_limit,
                    "keepalive_timeout": inheritance.keepalive_timeout,
                    "http2": inheritance.http2,
                }),
            );
        }
        let format_resolution = resolve_graph_dataset_formats(&mut run, catalog.dataset_formats)?;
        let pending_remote_format = allow_unresolved_remote_format
            && matches!(run.cfg.datasets.as_deref(), Some([Dataset::File(file)])
                if file.format.is_none()
                    && file.path.as_deref().is_some_and(crate::dataset::remote_ref::is_remote_ref));
        if !pending_remote_format {
            aiperf_core::config::validate::validate_finite_replay_format_resolution(
                &run.cfg,
                matches!(format_resolution, DatasetFormatResolution::Deferred),
            )?;
        }
        resolve_console_title(&mut run, catalog.endpoints);
        if let Some(accuracy) = run.cfg.accuracy.as_ref() {
            refuse_unlinked_live_only(
                &PLUGIN_DESCRIPTORS,
                PluginFamily::Accuracy,
                "accuracy",
                &accuracy.benchmark,
            )?;
        }
        run.validate_run_outer()
            .context("validate canonical benchmark run")?;
        validate(&run.cfg).context("validate canonical benchmark configuration")?;
        // Ahead of the timing probe: the oracle runs its Parquet format gate
        // before the profiling builder's format-specific readers open the
        // input as text, so a Parquet file never dies as a JSON or Unicode
        // error (`reject_parquet_without_reader`,
        // `config/flags/_converter_dataset.py:1510`).
        validate_parquet_dataset_format(&run.cfg, catalog.dataset_formats)
            .context("validate dataset format against local Parquet input")?;
        validate_fixed_schedule_timing_files(&run.cfg, catalog.dataset_formats)
            .context("probe fixed-schedule dataset timing data")?;
        // Registry-specific validation remains owned by the frozen child
        // Application. Initial-request ownership is static and source-neutral.
        RunRole::InitialPython
            .validate(&run)
            .context("validate canonical initial-run ownership")?;
        catalog
            .registry_options
            .validate_registry_options(&run)
            .context("validate canonical registry options")?;
        // An empty host that survives replay (an empty CLI host, or an empty
        // YAML host with no environment host) reached presence validation
        // above as `Some("")`, so it still required an effective port before
        // its falsey value may select the environment or the listener's
        // loopback default. An empty YAML host with an environment host was
        // already replaced by that host during replay, which also requires a
        // port.
        if let Some(runtime) = run.cfg.runtime.as_mut()
            && runtime.api_host.as_deref() == Some("")
        {
            runtime.api_host = api_host_environment_fallback;
        }
        Ok((run, evidence))
    }

    #[cfg(test)]
    pub fn into_request(self) -> Result<RunRequestV2> {
        self.prepare(&mut TestTransportDetector, testing_catalog())
            .map(PreparedCanonicalRun::into_request)
    }
}

/// Overlay one authored transport onto another, preserving a lower layer's
/// analytic `dry_run` payload when a higher layer selects the dry-run
/// transport without re-authoring every member.
///
/// A `--dry-run` switch authors a `DryRun` transport carrying only the
/// `--dry-run-*` value flags; members the user did not spell stay `None`. A
/// wholesale replace would drop a Config-v2 `benchmark.endpoint.dryRun`
/// section's authored `ttftMs`/`itlMs`/`clock`/... and let the runtime
/// defaults take over, so a `DryRun`-over-`DryRun` overlay merges member-wise
/// (the higher layer wins per member, an unset higher-layer member keeps the
/// lower layer's value). Every other pair keeps the plain layer precedence.
///
/// Both documented authoring surfaces reach this arm, because both author the
/// same transport overlay: `benchmark.endpoint.dryRun` and
/// `benchmark.transport.type: dry_run`.
///
/// `virtual_workers` is the one member taken whole from the higher layer when
/// that layer authors it: its `enabled` is a non-`Option` bool, so a partially
/// authored block cannot be distinguished from a full one. A higher layer that
/// authors no block keeps the lower layer's block unchanged.
///
/// The pairwise fold is order-dependent — the overlay applied last wins — and
/// equals layer precedence only because `replay_operations` sorts the stack by
/// `OpSource::layer` before applying it.
fn merge_transport_overlay(
    existing: AuthoredValue<Transport>,
    incoming: AuthoredValue<Transport>,
) -> AuthoredValue<Transport> {
    let (base, over) = match (existing, incoming) {
        (
            AuthoredValue::Explicit(Transport::DryRun(base)),
            AuthoredValue::Explicit(Transport::DryRun(over)),
        ) => (base, over),
        // Every other pair keeps the plain layer precedence: the higher
        // layer's authored value wins, and an unresolved value never weakens
        // an existing explicit one.
        (existing, incoming) => return existing.overlay(incoming),
    };
    let merged = DryRunConfig {
        ttft_ms: over.ttft_ms.or(base.ttft_ms),
        itl_ms: over.itl_ms.or(base.itl_ms),
        ttft_per_isl_token_ms: over.ttft_per_isl_token_ms.or(base.ttft_per_isl_token_ms),
        ttft_concurrency_quad_ms: over
            .ttft_concurrency_quad_ms
            .or(base.ttft_concurrency_quad_ms),
        itl_per_osl_token_ms: over.itl_per_osl_token_ms.or(base.itl_per_osl_token_ms),
        itl_concurrency_lin_ms: over.itl_concurrency_lin_ms.or(base.itl_concurrency_lin_ms),
        ttft_jitter_cv: over.ttft_jitter_cv.or(base.ttft_jitter_cv),
        itl_jitter_cv: over.itl_jitter_cv.or(base.itl_jitter_cv),
        seed: over.seed.or(base.seed),
        latency_model: over.latency_model.or(base.latency_model),
        kv_utilization: over.kv_utilization.or(base.kv_utilization),
        clock: over.clock.or(base.clock),
        virtual_workers: over.virtual_workers.or(base.virtual_workers),
    };
    AuthoredValue::Explicit(Transport::DryRun(Box::new(merged)))
}

impl PartialCanonicalPlan {
    /// Read the operation records without replaying the stack. Records retain
    /// insertion order; consumers resolving precedence must order by layer.
    pub fn sourced_operations(&self) -> impl Iterator<Item = &(OpSource, CanonicalOverlay)> {
        self.operations.stack.iter()
    }

    /// Materialize just the network-latency owner for its declared rules.
    /// This fold uses the same defaults and overlays as final preparation,
    /// without lowering unrelated list owners or performing detection or IO.
    pub fn materialized_network_latency(&self) -> NetworkLatencyConfig {
        let authored = self.run.config.network_latency.clone();
        let mut overlays = self.run.config.network_latency_overlays.clone();
        let mut operations: Vec<_> = self
            .sourced_operations()
            .filter_map(|(source, overlay)| match overlay {
                CanonicalOverlay::NetworkLatency(overlay) => Some((source, overlay)),
                _ => None,
            })
            .collect();
        operations.sort_by_key(|(source, _)| source.layer);
        for (_, overlay) in operations {
            overlays.push(overlay.clone());
        }
        materialize_network_latency(authored, overlays)
    }
}

/// Whether a custom dataset format opts into the CLI's one-full-pass default.
///
/// Metadata comes from the same loader registry used for detection and loading;
/// an unknown format returns `false` and keeps the existing format diagnostic.
pub fn custom_dataset_full_pass_by_default(format: &str) -> Result<bool> {
    let formats = LoaderRegistry::with_builtin_formats()?;
    Ok(formats
        .get(format)
        .is_ok_and(|registration| registration.loader.full_pass_by_default()))
}

/// CLI-conversion Parquet format gate
/// (`reject_parquet_without_reader`, `config/flags/_converter_dataset.py:1510`).
///
/// A format paired with local Parquet input that its loader cannot read is
/// refused here, in the authoring process, before the run is framed into a
/// `RunRequestV2`. The oracle runs the same check inside
/// `_assemble_envelope_dict`, ahead of every format-specific reader, so a
/// Parquet file never dies as a JSON or Unicode error; native keeps that
/// ordering by running it ahead of [`validate_fixed_schedule_timing_files`].
///
/// The format is the one the plan carries at this point: declared by the user,
/// or filled by the plan-time detection pass
/// (`resolve_graph_dataset_formats`). The
/// oracle gates both at config resolution — the CLI converter for a declared
/// `--custom-dataset-type`, and `DatasetResolver._resolve_one`
/// (`config/dataset/resolver.py:200`) for a detected one.
///
/// The loader registry's build-time gate (`LoaderRegistry::load`) stays as
/// defense in depth: a distributed or Kubernetes run whose request was built
/// elsewhere still reaches it worker-side.
///
/// A format the registry does not know is left to the existing unknown-format
/// diagnostics rather than re-reported here. A built-in graph format is not a
/// dataset loader at all — its input compiler opens the source as text — so it
/// is refused like any other format without a Parquet reader, matching the
/// oracle's `dag_jsonl`/`tracelab`/`weka_trace` cases
/// (`tests/unit/config/test_parquet_format_guard.py`).
///
/// Deliberate precedence difference: the oracle runs its gate as the first
/// statement of `_assemble_envelope_dict`, ahead of envelope validation, while
/// native runs it after [`validate`]. A config that is both malformed and
/// Parquet/format-mismatched therefore reports the shape error first natively
/// and the Parquet error first in the oracle. Both fail closed before any
/// reader opens the input, and the native order keeps the more fundamental
/// diagnostic.
fn validate_parquet_dataset_format(cfg: &BenchmarkConfig, formats: &LoaderRegistry) -> Result<()> {
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        let (Some(format), Some(path)) = (file.format.as_deref(), file.path.as_deref()) else {
            continue;
        };
        let path = std::path::Path::new(path);
        if !crate::dataset::loader::parquet::is_parquet_input(path)
            .with_context(|| format!("classify dataset input {}", path.display()))?
        {
            continue;
        }
        let (name, reads_parquet, reads_parquet_directories) = match formats.get(format) {
            Ok(registration) => (
                registration.name.as_str(),
                registration.loader.reads_parquet(),
                registration.loader.reads_parquet_directories(),
            ),
            // A graph format has no loader to ask. `reads_parquet_directories`
            // is inert here — `require_parquet_reader` returns on the first
            // refusal — but `true` is the safe value if that ever reorders.
            Err(_)
                if aiperf_core::config::model::workload_kind::is_builtin_graph_format(format) =>
            {
                (format, false, true)
            }
            Err(_) => continue,
        };
        crate::dataset::loader::parquet::require_parquet_reader(
            name,
            reads_parquet,
            reads_parquet_directories,
            path.is_dir(),
        )?;
    }
    Ok(())
}

/// CLI plan-time layer of the fixed-schedule timing gate. Static validation
/// defers every path-backed file dataset in a probe-able format to this probe.
/// The oracle's `TimingResolver._validate_fixed_schedule_timing` supplies the
/// generic diagnostic, while native additionally reads a `dag_jsonl` first
/// turn's timestamp below the conversation root. The oracle's resolution
/// ordering is otherwise preserved: its
/// `DatasetResolver` runs before `TimingResolver`
/// (`build_default_resolver_chain`), so an
/// unauthored format is structurally detected first and a detected
/// implicit-timing format passes by type (`_check_timing_data` over
/// `_implicit_timing_types`),
/// and anything else falls through to the bounded first-record probe. The
/// oracle stores a plain bool that is false for unparseable, empty, and
/// timing-field-free first records alike, and raises its no-timing-data
/// message for any entry that is not true. A path the probe could not open or
/// read is not one of those: the oracle raises `FileNotFoundError` from its own
/// open before probing, and natively the probe reports the path and the
/// underlying I/O cause (`read_first_record_for_timing_strict`) rather than
/// claiming a first record that was never read. Detection
/// only reads; the engine re-detects at dataset build
/// (`engine/src/phase/execute/dataset_build.rs`) and stays authoritative, and its
/// post-load rejection stays as defense in depth.
fn validate_fixed_schedule_timing_files(
    cfg: &BenchmarkConfig,
    formats: &LoaderRegistry,
) -> Result<()> {
    let Some(phase) = cfg
        .phases
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .find(|phase| matches!(phase.kind, PhaseKind::FixedSchedule { .. }))
    else {
        return Ok(());
    };
    let Some(Dataset::File(file)) = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
    else {
        return Ok(());
    };
    if file.records.is_some()
        || file
            .format
            .as_deref()
            .is_some_and(|format| IMPLICIT_TIMING_FORMATS.contains(&format))
    {
        return Ok(());
    }
    let Some(path) = &file.path else {
        return Ok(());
    };
    let path = std::path::Path::new(path);
    if crate::resolve::options::canonical_options::dataset::is_remote_input_path(path)
        || crate::dataset::remote_ref::is_remote_ref_path(path)
    {
        // The native parent resolves and pins first, then applies this same
        // timing probe to the materialized record instead of opening a URL as
        // a file.
        return Ok(());
    }
    // One Parquet first-record read serves both probes below. The generic
    // record reader decodes a whole row group per open, so probing the same
    // file twice — which this function did whenever the format was unauthored —
    // paid that decode twice. The detection probe needs the full row; the
    // timing probe reuses it rather than reading the file again.
    let parquet_probe = parquet_file_probe(path)?;
    let FixedScheduleTimingProbe::FirstRecord(format) = fixed_schedule_timing_probe(
        formats,
        path,
        file.format.as_deref(),
        parquet_probe.as_ref(),
    )?
    else {
        return Ok(());
    };
    ensure!(
        trace_first_record_has_timing_with(
            path,
            format.as_deref(),
            &phase.common.name,
            parquet_probe.as_ref(),
        )?,
        "{}",
        aiperf_core::config::validate::fixed_schedule_missing_timing_message(
            &phase.common.name,
            format.as_deref(),
        )
    );
    Ok(())
}

/// The Parquet first record of a regular file, or `None` when `path` is not a
/// Parquet file.
///
/// Only a regular file is pre-probed. A directory keeps its own probe paths —
/// the detection probe reads a directory's first `.jsonl` child while the
/// timing probe reads Parquet shards — so one shared record would change what
/// either sees.
fn parquet_file_probe(path: &std::path::Path) -> Result<Option<Option<serde_json::Value>>> {
    if !crate::dataset::loader::parquet::is_parquet_input(path)?
        || !std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
    {
        return Ok(None);
    }
    Ok(Some(
        crate::resolve::options::config::values::parquet_probe_record(path)?,
    ))
}

/// Plan-time structural detection for an unauthored dataset format: detect
/// through the dataset-format registry exactly as the engine does at dataset
/// build (`LoaderRegistry::detect`), and pass by type when the detected format
/// carries implicit timing (`IMPLICIT_TIMING_FORMATS`, the oracle's exact
/// `_implicit_timing_types`). The probe is the bounded
/// `bounded_path_probe_with` one, so a directory is detected from its first
/// `.jsonl` record rather than by handing the registry a path to walk. No match
/// and ambiguous matches both fall through to
/// `FixedScheduleTimingProbe::FirstRecord(None)`, so the caller runs the
/// first-record timing probe unchanged.
///
/// An unauthored `dag_jsonl` corpus is detected by the same structural probe
/// format resolution and the request-cap autofill use
/// ([`crate::graph::input::detects_dag_jsonl_record`]), so its first record is
/// classified by the DAG timing rule (its first turn's `timestamp`, a
/// request-free orchestrator deferring to its lowered children) and refused
/// with the DAG diagnostic, never the generic `timestamp` or `delay` one.
///
/// Shared by local and remote fixed-schedule validation.
pub fn fixed_schedule_timing_probe(
    formats: &LoaderRegistry,
    path: &std::path::Path,
    format: Option<&str>,
    parquet_probe: Option<&Option<serde_json::Value>>,
) -> Result<FixedScheduleTimingProbe> {
    match format {
        Some(format) if IMPLICIT_TIMING_FORMATS.contains(&format) => {
            Ok(FixedScheduleTimingProbe::Implicit)
        }
        Some(format) => Ok(FixedScheduleTimingProbe::FirstRecord(Some(
            format.to_owned(),
        ))),
        None => detected_fixed_schedule_timing_probe(formats, path, parquet_probe),
    }
}

/// How the fixed-schedule gate verifies a file dataset's timing data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FixedScheduleTimingProbe {
    /// The authored or detected format carries implicit timing.
    Implicit,
    /// Probe the first record, classified by this authored or detected
    /// format (`None` when nothing was detected).
    FirstRecord(Option<String>),
}

/// Internal structural detection for an unauthored format.
fn detected_fixed_schedule_timing_probe(
    formats: &LoaderRegistry,
    path: &std::path::Path,
    parquet_probe: Option<&Option<serde_json::Value>>,
) -> Result<FixedScheduleTimingProbe> {
    let Some(probe) = bounded_path_probe_with(path, parquet_probe)? else {
        return Ok(FixedScheduleTimingProbe::FirstRecord(None));
    };
    // A directory probe carries the first child's record but no path, so a
    // file/value-only loader could match it by row shape alone. Resolve a
    // directory against directory-capable loaders only; the oracle passes
    // `data=None` for a directory, which excludes exactly those loaders.
    let is_directory =
        std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_dir());
    let label = path.display().to_string();
    let detected = if is_directory {
        formats.detect_in_directory(&probe, &label)
    } else {
        formats.detect(&probe, &label)
    };
    if detected
        .ok()
        .is_some_and(|registration| IMPLICIT_TIMING_FORMATS.contains(&registration.name.as_str()))
    {
        return Ok(FixedScheduleTimingProbe::Implicit);
    }
    // Graph formats are not dataset-loader registrations; format resolution
    // detects `dag_jsonl` from a regular file's first record alone.
    let dag_jsonl = !is_directory
        && probe
            .value
            .as_ref()
            .is_some_and(crate::graph::input::detects_dag_jsonl_record);
    Ok(FixedScheduleTimingProbe::FirstRecord(
        dag_jsonl.then(|| "dag_jsonl".to_owned()),
    ))
}

/// Bounded no-follow dataset probe for plan-time detection.
///
/// Like the engine's `crate::dataset::loader::probe_file`, local Parquet input
/// is probed by its first record through the dataset reader (the oracle's
/// `_probe_first_record` does the same); `*.arrow`/`*.ipc` keep path-only
/// detection. Textual inputs (including .csv and .json) inspect a nonempty
/// record framed with universal newlines (`\n`, `\r\n`, or a lone `\r`).
/// Planning uses `read_first_trace_record`'s configurable 1 MiB
/// decoded-header bound; the engine's plain probe streams its first record
/// without that cap and retains structured .json fallback.
/// In the file branch a single-line JSON array reduces to its first element,
/// like `probe_value`; the directory branch keeps the record as parsed,
/// matching the engine's `first_json_value`.
/// A directory is detected from the first record of its first regular
/// `.jsonl` child, read through the same bounded no-follow reader as a file
/// probe but without gzip decoding (`first_directory_record`), because the
/// engine and the oracle read that child as stored. The probe carries no path: a
/// path-bearing directory probe would send the registry's `can_load` into
/// unbounded whole-tree reads that follow symlinked children, which the
/// plan-time probe must not do. `symlink_metadata` keeps the no-follow policy
/// — a symlink to a directory is not a directory here, and symlinked or
/// non-regular children are skipped rather than followed. The 1 MiB header
/// bound covers both branches. Metadata failures and other non-regular paths
/// fall through without following them; regular-file read, header-limit and
/// environment errors are handled by the bounded reader, with
/// limit/environment failures propagated.
///
/// `parquet_probe` is `Some` only when the caller read the record for a
/// regular Parquet file and wants this probe to reuse it; `Some(None)` means
/// the file was read and holds no record. `None` reads the file here. A
/// directory ignores it, because the directory branch reads a `.jsonl` child.
fn bounded_path_probe_with(
    path: &std::path::Path,
    parquet_probe: Option<&Option<serde_json::Value>>,
) -> Result<Option<DatasetProbe>> {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return Ok(None);
    };
    if metadata.file_type().is_dir() {
        let mut value = first_directory_record(path)?;
        // The oracle passes `data=None` for a directory, so its row-level
        // `type` precedence never applies to directory detection
        // (`_detect_type`), and a capture record carrying an extra `type`
        // field is still detected by its capture shape. Drop the key so
        // detection here matches: `LoaderRegistry::detect` routes a top-level
        // `type` to that format before any structural match
        // (`dataset/loaders/src/registry.rs:159-174`). The gate additionally
        // resolves a directory against `accepts_directory` loaders only, which
        // keeps file/value-only loaders out of directory detection.
        if let Some(object) = value.as_mut().and_then(serde_json::Value::as_object_mut) {
            object.remove("type");
        }
        return Ok(Some(DatasetProbe { value, path: None }));
    }
    if !metadata.file_type().is_file() {
        return Ok(None);
    }
    let value = if crate::dataset::loader::parquet::is_parquet_input(path)? {
        match parquet_probe {
            Some(record) => record.clone(),
            None => crate::resolve::options::config::values::parquet_probe_record(path)?,
        }
    } else {
        match path.extension().and_then(|suffix| suffix.to_str()) {
            Some("arrow" | "ipc") => None,
            _ => read_first_record_for_timing(path)?
                .and_then(|record| {
                    serde_json::from_slice::<serde_json::Value>(
                        crate::dataset::loader::trim_jsonl_line(record.as_bytes()),
                    )
                    .ok()
                })
                .map(|value| match value {
                    serde_json::Value::Array(values) => {
                        values.into_iter().next().unwrap_or(serde_json::Value::Null)
                    }
                    other => other,
                }),
        }
    };
    Ok(Some(DatasetProbe {
        value,
        path: Some(path.to_path_buf()),
    }))
}

/// First record of a directory's first regular `.jsonl` child, over the same
/// no-follow, 1 MiB-bounded reader a file probe uses.
///
/// Directory detection only needs the record the registry's `can_load`
/// inspects, so reading it here keeps the plan-time probe's read bounded and
/// no-follow: symlinked children and non-regular entries are skipped rather
/// than followed, and only the first child is read, as the oracle's
/// `_detect_type` and the engine's `directory_starts_with_capture` each do.
/// The traversal itself is whole-tree (the minimum path is only known after
/// every entry is seen), but it is metadata-only and holds no per-file state.
/// A running minimum over traversal order selects the lexicographically first
/// child, so the choice is deterministic (the repository's stable-ordering
/// rule); the engine's detection (`directory_starts_with_capture`) takes the
/// smallest path of the whole tree, while the oracle's `can_load` takes the
/// first `rglob` result in filesystem order, so a mixed directory whose first
/// child differs between these rules can be detected differently at plan time
/// than at load time. That seam is deliberate and pinned by
/// `bounded_path_probe_selects_the_first_sorted_jsonl_child`.
/// A directory without a readable `.jsonl` child yields `None`, which leaves
/// the gate's first-record fall-through unchanged (pinned by
/// `fixed_schedule_empty_directory_still_rejects`).
///
/// Custody is retained for the whole walk: the root is opened no-follow, every
/// child directory is opened as one component relative to its retained parent
/// (refusing a symlinked component), and the selected file is opened the same
/// way and read from that descriptor. A concurrent replacement of a path
/// component therefore cannot redirect either the traversal or the read — the
/// names come from `read_dir`, but every open resolves against a held handle.
/// The walk is depth-first, so it holds one handle per descent level rather
/// than one per pending directory, and it opens directories read-only so a
/// listable-but-not-writable tree is still walkable.
// Test-only seam: a callback invoked with a child path once it has been
// classified as a directory and before it is opened for traversal.
//
// A test uses it to substitute the entry at exactly the point a
// path-based walk would reopen it, so the custody guarantee is exercised
// deterministically instead of by racing a swapper thread.
#[cfg(test)]
type DirectoryClassifiedHook = Box<dyn Fn(&std::path::Path)>;

#[cfg(test)]
thread_local! {
    static DIRECTORY_CLASSIFIED: std::cell::RefCell<Option<DirectoryClassifiedHook>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn notify_directory_classified(path: &std::path::Path) {
    DIRECTORY_CLASSIFIED.with(|slot| {
        if let Some(callback) = slot.borrow().as_ref() {
            callback(path);
        }
    });
}

// The only callers are inside `bounded_path_probe_does_not_escape_through_a_swapped_ancestor`,
// which is `#[cfg(unix)]`, so this is dead on Windows targets and a
// warnings-denied build there rejects it.
#[cfg(all(test, unix))]
fn set_directory_classified_hook(callback: Option<DirectoryClassifiedHook>) {
    DIRECTORY_CLASSIFIED.with(|slot| *slot.borrow_mut() = callback);
}

fn first_directory_record(path: &std::path::Path) -> Result<Option<serde_json::Value>> {
    use aiperf_core::fsio::artifact_file::{open_directory_at_read, open_regular_file_at};

    /// One directory on the descent path: its retained handle and that
    /// directory's name enumeration.
    struct Frame {
        handle: std::fs::File,
        entries: std::fs::ReadDir,
    }

    let Ok(root) = aiperf_core::fsio::artifact_file::open_directory_no_follow_read(path) else {
        return Ok(None);
    };
    let Ok(root_entries) = std::fs::read_dir(path) else {
        return Ok(None);
    };
    // Depth-first, so only the descent path holds handles: a wide directory
    // does not open one handle per pending child.
    let mut stack = vec![Frame {
        handle: root,
        entries: root_entries,
    }];
    // The winning candidate: the ordering path, the retained parent handle it
    // was found under, and its single-component name.
    let mut first: Option<(std::path::PathBuf, std::fs::File, std::ffi::OsString)> = None;
    // Pop-and-repush keeps the descent path on the stack while the entry is
    // processed, so a child frame can be pushed without holding a borrow.
    while let Some(mut frame) = stack.pop() {
        let entry = match frame.entries.next() {
            Some(Ok(entry)) => entry,
            Some(Err(_)) => {
                stack.push(frame);
                continue;
            }
            None => continue,
        };
        let name = entry.file_name();
        let child_path = entry.path();
        let mut descend = None;
        if let Ok(metadata) = std::fs::symlink_metadata(&child_path) {
            let file_type = metadata.file_type();
            if file_type.is_dir() {
                // Test-only seam: a test substitutes the entry
                // between this classification and the traversal below, which
                // is exactly the window a path-based walk leaves open.
                #[cfg(test)]
                notify_directory_classified(&child_path);
                // Handle-relative: a symlinked or substituted component is
                // refused here rather than followed.
                if let Ok(child) = open_directory_at_read(&frame.handle, &name)
                    && let Ok(child_entries) = std::fs::read_dir(&child_path)
                {
                    descend = Some(Frame {
                        handle: child,
                        entries: child_entries,
                    });
                }
            } else if file_type.is_file()
                && std::path::Path::new(&name)
                    .extension()
                    .and_then(|suffix| suffix.to_str())
                    == Some("jsonl")
                && first
                    .as_ref()
                    .is_none_or(|(current, _, _)| child_path < *current)
                && let Ok(parent) = frame.handle.try_clone()
            {
                first = Some((child_path, parent, name));
            }
        }
        stack.push(frame);
        if let Some(child) = descend {
            stack.push(child);
        }
    }
    let Some((child_path, parent, name)) = first else {
        return Ok(None);
    };
    // Open the winner relative to its retained parent so a later replacement of
    // any path component cannot redirect the read, then read it as stored, not
    // gzip-decoded: the engine's `directory_starts_with_capture` and the
    // oracle's plain-text open both see the raw bytes, so decoding here would
    // let the gate accept a gzip-bodied `.jsonl` that neither can detect.
    let Ok(file) = open_regular_file_at(&parent, &name) else {
        return Ok(None);
    };
    Ok(
        read_first_record_for_timing_raw_from(&child_path, file)?.and_then(|record| {
            serde_json::from_slice::<serde_json::Value>(crate::dataset::loader::trim_jsonl_line(
                record.as_bytes(),
            ))
            .ok()
        }),
    )
}

/// Root-level Parquet columns the fixed-schedule timing check reads.
///
/// [`aiperf_core::config::validate::record_has_timing`] reads `timestamp`, `delay`,
/// and a multi-turn row's first `turns` entry, so those are the only columns
/// this probe needs. Projecting them keeps every other column — a media
/// `bytes` column, a long `turns` list — from being decoded at all.
const TIMING_PROBE_COLUMNS: &[&str] = &["timestamp", "delay", "turns"];

/// Bounded first-record `timestamp`/`delay` presence probe, mirroring the
/// oracle's `_check_timing_data` probe
/// over the shared no-follow, 1 MiB-bounded read (`read_first_trace_record`,
/// `profile.rs`). An empty, unparseable, or timing-free first record returns
/// false so the caller fails closed. A path the probe could not open or read is
/// reported as a path diagnostic naming `phase` and the file instead: there is
/// no "first record" to report on for a path that never produced one. Env
/// validation and decoded-header bound failures propagate with the
/// variable-naming remedy.
/// The oracle accepts any non-null value, so
/// presence, not numeric finiteness, is tested.
///
/// Parquet directories use the shard reader. Other directories retain the
/// oracle's no-timing result rather than probing a `.jsonl` child.
/// `parquet_probe` is `Some` when the caller read the file's first record for
/// the detection probe in the same gate; `Some(None)` means the file was read
/// and holds no record. `None` reads the file here, projected to
/// [`TIMING_PROBE_COLUMNS`].
pub fn trace_first_record_has_timing_with(
    path: &std::path::Path,
    format: Option<&str>,
    phase: &str,
    parquet_probe: Option<&Option<serde_json::Value>>,
) -> Result<bool> {
    if crate::dataset::loader::parquet::is_parquet_input(path)? {
        // The oracle's `_check_timing_data` reuses the already-read Parquet
        // first record; a text read cannot see one.
        match parquet_probe {
            Some(record) => {
                return Ok(record.as_ref().is_some_and(|record| {
                    aiperf_core::config::validate::record_has_timing(record, format)
                }));
            }
            None => {
                let Some(record) =
                    crate::resolve::options::config::values::parquet_probe_record_projected(
                        path,
                        TIMING_PROBE_COLUMNS,
                    )?
                else {
                    return Ok(false);
                };
                return Ok(aiperf_core::config::validate::record_has_timing(
                    &record, format,
                ));
            }
        }
    }
    let Some(first) = read_first_record_for_timing_strict(path, phase)? else {
        return Ok(false);
    };
    let Ok(record) = serde_json::from_slice::<serde_json::Value>(
        crate::dataset::loader::trim_jsonl_line(first.as_bytes()),
    ) else {
        return Ok(false);
    };
    Ok(aiperf_core::config::validate::record_has_timing(
        &record, format,
    ))
}

/// [`read_first_record_for_timing`] for the fixed-schedule timing gate: an
/// open, metadata, read, or gzip-decode failure on the path is reported as a
/// path diagnostic naming `phase` and the file, because a path that produced no
/// record has no first record to classify. A corrupt gzip body is one of those
/// read failures — the file was opened, but its content could not be decoded,
/// so the diagnostic carries the decoder's cause rather than claiming an absent
/// timing field. A path whose *shape* the reader refuses (a directory, or a
/// symlinked final component) carries no I/O error and keeps the lenient "no
/// record" result, so the gate fails closed with its existing message rather
/// than turning a shape refusal into an I/O story it did not observe.
///
/// Reads the first **data** record: a leading `_format` header is metadata the
/// loader consumes before any row, so asking it for `timestamp` would refuse a
/// headered trace whose every row carries one.
fn read_first_record_for_timing_strict(
    path: &std::path::Path,
    phase: &str,
) -> Result<Option<String>> {
    match crate::resolve::options::config::values::read_first_trace_data_record(path) {
        // Env failures and bound exceedance are not evidence of absent timing,
        // and already name their remedy.
        Err(error) if error.is::<aiperf_core::env::EnvError>() => Err(error),
        Err(error) => match trace_read_io_kind(&error) {
            Some(kind) => Err(trace_read_error(phase, path, kind, &error)),
            None => Ok(None),
        },
        value => value,
    }
}

/// I/O failure kind behind a bounded trace read: an open, metadata, or
/// read/decode failure on the path. A shape refusal (`ensure!` over the file
/// type) carries no `io::Error` and yields `None`, which is what keeps it out
/// of the path diagnostic.
fn trace_read_io_kind(error: &anyhow::Error) -> Option<std::io::ErrorKind> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<std::io::Error>())
        .map(std::io::Error::kind)
}

/// Diagnostic for a fixed-schedule dataset path the probe could not read,
/// naming the phase so it is symmetric with the no-timing-data message.
fn trace_read_error(
    phase: &str,
    path: &std::path::Path,
    kind: std::io::ErrorKind,
    error: &anyhow::Error,
) -> anyhow::Error {
    match kind {
        std::io::ErrorKind::NotFound => anyhow!(
            "Phase '{phase}' uses fixed_schedule, but dataset file '{}' does not exist; \
             check the dataset path",
            path.display()
        ),
        std::io::ErrorKind::PermissionDenied => anyhow!(
            "Phase '{phase}' uses fixed_schedule, but dataset file '{}' is not readable \
             (permission denied); check the file permissions",
            path.display()
        ),
        _ => anyhow!(
            "Phase '{phase}' uses fixed_schedule, but dataset file '{}' could not be read: \
             {error:#}",
            path.display()
        ),
    }
}

/// Lenient first-record read for plan-time format *detection*: any non-env
/// failure means there is no record to detect from, so the probe falls through
/// to the next detection stage. The fixed-schedule timing gate uses
/// [`read_first_record_for_timing_strict`] instead, which reports an unopened
/// path rather than folding it into "no record".
fn read_first_record_for_timing(path: &std::path::Path) -> Result<Option<String>> {
    match read_first_trace_record(path) {
        // Env failures and bound exceedance are not evidence of absent timing.
        Err(error) if error.is::<aiperf_core::env::EnvError>() => Err(error),
        Err(_) => Ok(None),
        value => value,
    }
}

/// [`read_first_record_for_timing`] over an already-open descriptor, reading
/// the stored bytes without gzip decoding and preserving the caller's retained
/// custody through the read.
fn read_first_record_for_timing_raw_from(
    path: &std::path::Path,
    file: std::fs::File,
) -> Result<Option<String>> {
    match crate::resolve::options::config::values::read_first_trace_record_raw_from(path, file) {
        // Env failures and bound exceedance are not evidence of absent timing.
        Err(error) if error.is::<aiperf_core::env::EnvError>() => Err(error),
        Err(_) => Ok(None),
        value => value,
    }
}

/// Reject a sampled scalar phase rate when its target retains a fixed rate
/// series. The selector follows the dynamic-path phase grammar: exact name,
/// positional index, then the unique profiling-role alias.
pub fn validate_adaptive_rate_series_exclusion<'a>(
    cfg: &BenchmarkConfig,
    paths: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    for path in paths {
        let mut segments = path.split('.');
        let selector = match (
            segments.next(),
            segments.next(),
            segments.next(),
            segments.next(),
        ) {
            (Some("phases"), Some(selector), Some("rate"), None) => selector,
            _ => continue,
        };
        let Some(phases) = cfg.phases.as_deref() else {
            return Ok(());
        };
        let phase = phases
            .iter()
            .find(|phase| phase.common.name == selector)
            .or_else(|| {
                selector
                    .parse::<usize>()
                    .ok()
                    .and_then(|index| phases.get(index))
            })
            .or_else(|| {
                if selector != "profiling" {
                    return None;
                }
                let mut candidates = phases
                    .iter()
                    .filter(|phase| phase.common.kind == Some(PhaseRole::Profiling));
                let candidate = candidates.next()?;
                candidates.next().is_none().then_some(candidate)
            });
        if let Some(phase) = phase {
            ensure!(
                phase.common.rate_series.is_none(),
                "adaptive search cannot sample {path} while phase {:?} defines rate_series; \
                 remove the scalar rate dimension or replace the fixed rate series with a scalar rate",
                phase.common.name
            );
        }
    }
    Ok(())
}

/// Lower one adaptive-search suggestion onto a dotted `BenchmarkConfig` path.
///
/// See [`apply_dynamic_paths`]; this is the one-path form.
#[cfg(any(test, feature = "test-util"))]
pub fn apply_dynamic_path(cfg: &mut BenchmarkConfig, path: &str, value: &Value) -> Result<()> {
    apply_dynamic_paths(cfg, std::iter::once((path, value)))
}

/// Record the authored provenance of adaptive-search paths on the resolved
/// config, and clear the pod environment defaults those paths override.
///
/// Kubernetes writes adaptive values after canonical inheritance was computed.
/// A sampled endpoint value is authored for this trial, so pod environment
/// defaults must not overwrite it or downgrade an explicit HTTP/2 +
/// force-close conflict into HTTP/1.
pub fn record_dynamic_path_provenance<'a>(
    cfg: &mut aiperf_core::config::model::config::BenchmarkConfig,
    paths: impl IntoIterator<Item = &'a str>,
) {
    for path in paths {
        if let Some(defaults) = cfg
            .endpoint
            .as_mut()
            .and_then(|endpoint| endpoint.http_environment_defaults.as_mut())
        {
            match path.strip_prefix("benchmark.").unwrap_or(path) {
                "endpoint.connection_limit" => defaults.connection_limit = false,
                "endpoint.keepalive_timeout" => defaults.keepalive_timeout = false,
                "endpoint.http2" => defaults.http2 = false,
                _ => {}
            }
        }
        if let Some(fields) = cfg.input_config_fields.as_mut() {
            fields.insert(
                crate::resolve::options::input_config_provenance::adaptive_provenance_path(path),
            );
        }
    }
}

/// Lower a whole adaptive-search suggestion onto dotted `BenchmarkConfig`
/// paths.
///
/// The oracle dumps the resolved config, writes every sampled value with
/// `_set_nested_value`, and re-validates the whole `BenchmarkConfig` once. Writing the
/// whole proposal before decoding matters: two dimensions of one suggestion
/// may fill two required members of the same block, and neither is valid
/// alone. A path that names no field fails at the same point the oracle's
/// re-validation does (pinned ai-dynamo/aiperf @ 62510dc2b).
///
/// Two properties of the rendered tree are protected rather than re-encoded:
/// inline file-dataset `records` are exact authored JSON text (a `RawValue`
/// kept so identifiers wider than 64 bits survive) and are detached across
/// the round trip, and a non-finite float is refused instead of silently
/// becoming `null` in the JSON value domain.
pub fn apply_dynamic_paths<'a>(
    cfg: &mut BenchmarkConfig,
    paths: impl IntoIterator<Item = (&'a str, &'a Value)>,
) -> Result<()> {
    let paths = paths.into_iter().collect::<Vec<_>>();
    let mut segments = Vec::with_capacity(paths.len());
    for (path, _) in &paths {
        let split = path.split('.').collect::<Vec<_>>();
        ensure!(
            split.iter().all(|segment| !segment.is_empty()),
            "adaptive search path {path:?} is not a valid dotted path"
        );
        segments.push(split);
    }
    validate_adaptive_rate_series_exclusion(cfg, paths.iter().map(|(path, _)| *path))?;
    ensure!(
        !has_non_finite_float(cfg)?,
        "adaptive search paths cannot be lowered onto a config that carries a non-finite \
         number: the JSON round trip would replace it with null"
    );
    let retained_records = detach_inline_records(cfg);
    let outputs_json_explicit = cfg
        .input_config_fields
        .as_ref()
        .is_some_and(|fields| fields.contains("artifacts.export_outputs_json"));
    let outcome = (|| -> Result<()> {
        let mut document = serde_json::to_value(&*cfg)
            .context("render the resolved config for an adaptive search suggestion")?;
        for ((path, value), split) in paths.iter().zip(&segments) {
            if apply_dynamic_artifact_path(&mut document, path, value, outputs_json_explicit)? {
                continue;
            }
            set_dynamic_segment(&mut document, split, "", path, value)?;
        }
        *cfg = serde_json::from_value(document)
            .context("an adaptive search suggestion does not resolve to a valid benchmark field")?;
        Ok(())
    })();
    reattach_inline_records(cfg, retained_records);
    outcome
}

/// Lower authored artifact export keys that have derived, rather than literal,
/// wire fields. The oracle writes `artifacts.raw` / `artifacts.records` onto its
/// authoring model and revalidates it; the native wire carries only the derived
/// paths. Work on the JSON document so a later decode failure still leaves the
/// caller's typed config untouched.
fn apply_dynamic_artifact_path(
    document: &mut Value,
    path: &str,
    value: &Value,
    outputs_json_explicit: bool,
) -> Result<bool> {
    if !matches!(path, "artifacts.raw" | "artifacts.records") {
        return Ok(false);
    }
    let mut artifacts: Artifacts = serde_json::from_value(document["artifacts"].take())
        .with_context(|| format!("decode resolved artifacts for adaptive search path {path:?}"))?;
    match path {
        "artifacts.raw" => {
            let enabled = match value {
                Value::Bool(enabled) => *enabled,
                Value::Number(number) if number.as_i64() == Some(0) => false,
                Value::Number(number) if number.as_i64() == Some(1) => true,
                _ => bail!("adaptive search path {path:?} expects a boolean or integer 0/1"),
            };
            let raw_name =
                artifacts.secondary_export_name("profile_export_raw.jsonl", "_raw.jsonl");
            artifacts.raw_path = enabled.then_some(raw_name);
            if !outputs_json_explicit {
                let outputs_name = artifacts.secondary_export_name("outputs.json", "_outputs.json");
                artifacts.outputs_path = enabled.then_some(outputs_name);
            }
        }
        "artifacts.records" => {
            let records: crate::resolve::options::config::shapes::ConfigRecords =
                serde_json::from_value(value.clone()).with_context(|| {
                    format!("adaptive search path {path:?} has an invalid records selection")
                })?;
            // A dynamic write replaces the complete authored records value, so
            // formats left by the base selection cannot survive into the cell.
            artifacts.records_csv_path = None;
            artifacts.records_parquet_path = None;
            records.apply(&mut artifacts)?;
        }
        _ => return Ok(false),
    }
    document["artifacts"] = serde_json::to_value(artifacts)
        .context("encode the resolved artifacts after an adaptive search suggestion")?;
    Ok(true)
}

/// Whether the config carries a non-finite float.
///
/// `serde_json`'s value domain has no NaN/infinity, so `to_value` would
/// replace one with `null` and the round trip would silently drop a bound.
/// The YAML value domain keeps them, which makes this a faithful probe.
fn has_non_finite_float(cfg: &BenchmarkConfig) -> Result<bool> {
    fn scan(value: &serde_yaml::Value) -> bool {
        match value {
            serde_yaml::Value::Number(number) => {
                number.as_f64().is_some_and(|value| !value.is_finite())
            }
            serde_yaml::Value::Sequence(items) => items.iter().any(scan),
            serde_yaml::Value::Mapping(mapping) => {
                mapping.iter().any(|(key, value)| scan(key) || scan(value))
            }
            serde_yaml::Value::Tagged(tagged) => scan(&tagged.value),
            serde_yaml::Value::Null | serde_yaml::Value::Bool(_) | serde_yaml::Value::String(_) => {
                false
            }
        }
    }
    let value = serde_yaml::to_value(cfg)
        .context("render the resolved config for the adaptive-search finiteness probe")?;
    Ok(scan(&value))
}

/// Take every inline file-dataset `records` block out of `cfg`.
fn detach_inline_records(
    cfg: &mut BenchmarkConfig,
) -> Vec<(usize, Box<serde_json::value::RawValue>)> {
    let mut retained = Vec::new();
    for (index, dataset) in cfg.datasets.iter_mut().flatten().enumerate() {
        if let aiperf_core::config::model::dataset::Dataset::File(file) = dataset
            && let Some(records) = file.records.take()
        {
            retained.push((index, records));
        }
    }
    retained
}

/// Put the detached inline `records` blocks back.
fn reattach_inline_records(
    cfg: &mut BenchmarkConfig,
    retained: Vec<(usize, Box<serde_json::value::RawValue>)>,
) {
    for (index, records) in retained {
        if let Some(aiperf_core::config::model::dataset::Dataset::File(file)) = cfg
            .datasets
            .as_mut()
            .and_then(|datasets| datasets.get_mut(index))
        {
            file.records = Some(records);
        }
    }
}

/// Write `value` at `segments` inside `current`, the oracle's
/// `_set_nested_value` traversal: object segments descend by key and
/// auto-vivify a mapping when absent (so a typo surfaces as the typed
/// model's unknown-field refusal, not a silent no-op), and a list segment
/// selects the entry its selector addresses.
fn set_dynamic_segment(
    current: &mut Value,
    segments: &[&str],
    parent: &str,
    full_path: &str,
    value: &Value,
) -> Result<()> {
    let (segment, remaining) = segments
        .split_first()
        .context("adaptive search path unexpectedly empty")?;
    if let Some(entries) = current.as_array_mut() {
        ensure!(
            !remaining.is_empty(),
            "adaptive search path {full_path:?} must name a field inside the {segment:?} entry"
        );
        let entry = select_dynamic_entry(entries, parent, segment, full_path)?;
        return set_dynamic_segment(entry, remaining, segment, full_path, value);
    }
    let kind = json_kind(current);
    let object = current.as_object_mut().with_context(|| {
        format!(
            "adaptive search path {full_path:?} cannot descend into {kind} at segment {segment:?}"
        )
    })?;
    if remaining.is_empty() {
        object.insert((*segment).to_owned(), dynamic_leaf_value(segment, value));
        return Ok(());
    }
    let child = object
        .entry((*segment).to_owned())
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    set_dynamic_segment(child, remaining, segment, full_path, value)
}

/// Fields whose authored scalar shorthand the oracle normalizes into a
/// `{duration, strategy}` mapping (pinned ai-dynamo/aiperf @ 62510dc2b).
const RAMP_LEAF_SEGMENTS: &[&str] = &["concurrency_ramp", "prefill_ramp", "rate_ramp"];

/// The value to write at a leaf, applying the oracle's ramp shorthand.
///
/// The oracle replaces the whole field with the sampled scalar and then
/// normalizes it to `{duration}` with the default `linear` strategy
/// (Python `config/ramp.py`), so an authored strategy is not carried over. Sampling `...rate_ramp.duration`
/// instead writes the member directly (pinned ai-dynamo/aiperf @ 62510dc2b).
fn dynamic_leaf_value(segment: &str, value: &Value) -> Value {
    if !value.is_number() || !RAMP_LEAF_SEGMENTS.contains(&segment) {
        return value.clone();
    }
    let mut ramp = serde_json::Map::new();
    ramp.insert("duration".to_owned(), value.clone());
    Value::Object(ramp)
}

/// Select the entry a list segment addresses.
///
/// The oracle's `_find_phase_or_recipe_alias` resolves, in order: an exact
/// `name`; a positional index when the parent is `phases`; and, for
/// `phases.profiling.*`, the unique profiling-kind phase
/// A Config-v2
/// document that authors `phases: {type: concurrency}` emits a phase named
/// `default`, and the swept value must still land on it (pinned ai-dynamo/aiperf @ 62510dc2b).
fn select_dynamic_entry<'a>(
    entries: &'a mut [Value],
    parent: &str,
    selector: &str,
    full_path: &str,
) -> Result<&'a mut Value> {
    let by_name = entries
        .iter()
        .position(|entry| entry.get("name").and_then(Value::as_str) == Some(selector));
    let position = by_name.or_else(|| {
        if parent == "phases"
            && let Ok(index) = selector.parse::<usize>()
            && index < entries.len()
        {
            return Some(index);
        }
        if selector != "profiling" || parent != "phases" {
            return None;
        }
        let candidates = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.get("kind").and_then(Value::as_str) == Some("profiling"))
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        (candidates.len() == 1).then(|| candidates[0])
    });
    let Some(position) = position else {
        let names = entries
            .iter()
            .filter_map(|entry| entry.get("name").and_then(Value::as_str))
            .collect::<Vec<_>>();
        let profiling = entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.get("kind").and_then(Value::as_str) == Some("profiling"))
            .map(|(index, entry)| {
                entry
                    .get("name")
                    .and_then(Value::as_str)
                    .map_or_else(|| index.to_string(), str::to_owned)
            })
            .collect::<Vec<_>>();
        if selector == "profiling" && parent == "phases" && profiling.len() > 1 {
            bail!(
                "adaptive search path {full_path:?} is ambiguous: {profiling:?} are all \
                 profiling-kind phases; address one by name or by its positional index"
            );
        }
        bail!(
            "adaptive search path {full_path:?} names no list entry {selector:?}; \
             available entries are {names:?}"
        );
    };
    Ok(&mut entries[position])
}

/// The JSON kind name used in traversal refusals.
fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "a list",
        Value::Object(_) => "a mapping",
    }
}

fn materialize_run(
    authored: PartialCanonicalRun,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
) -> Result<BenchmarkRun> {
    let artifact_dir = resolve_non_auto(
        authored.artifact_dir,
        || PathBuf::from("artifacts"),
        "run.artifact_dir",
    )?;
    // The operation stack already selected the final trial directory. Make it
    // absolute without requiring it to exist or resolving any symlink/`..`.
    let artifact_dir = std::path::absolute(artifact_dir)
        .context("resolve final run.artifact_dir to an absolute path")?;
    let mut cfg = materialize_config(authored.config, detector, evidence)?;
    if !authored.dynamic_paths.is_empty() {
        apply_dynamic_paths(
            &mut cfg,
            authored
                .dynamic_paths
                .iter()
                .map(|(path, value)| (path.as_str(), value)),
        )?;
    }
    let variables = authored.variables.resolve(serde_json::Map::new);
    let user_files_templates = authored.user_files_templates.resolve(Vec::new);
    if !user_files_templates.is_empty() {
        crate::resolve::options::user_files::render_local_user_files(
            &mut cfg,
            &variables,
            &artifact_dir,
            user_files_templates,
        )?;
    }
    Ok(BenchmarkRun {
        benchmark_id: try_resolve_non_auto(
            authored.benchmark_id,
            generate_benchmark_id,
            "run.benchmark_id",
        )?,
        artifact_dir,
        cfg,
        // Unauthored, the detector supplies the launching command (the host
        // captures its process argv), like the reference
        // `BenchmarkRun.cli_command` default factory.
        cli_command: resolve_non_auto(
            authored.cli_command,
            || Some(detector.launching_command()),
            "run.cli_command",
        )?,
        label: resolve_non_auto(authored.label, String::new, "run.label")?,
        random_seed: resolve_non_auto(authored.random_seed, || None, "run.random_seed")?,
        planned_replay_traces: resolve_non_auto(
            authored.planned_replay_traces,
            BTreeSet::new,
            "run.planned_replay_traces",
        )?,
        // Controller-only: written when a controller partitions this run for a
        // worker group, never authored.
        authored_corpus_bounds: None,
        sweep_id: resolve_non_auto(authored.sweep_id, || None, "run.sweep_id")?,
        trial: resolve_non_auto(authored.trial, || 0, "run.trial")?,
        variation: resolve_non_auto(authored.variation, || None, "run.variation")?,
        variables,
    })
}

/// The dataset-kind-specific slot a `--cache-bust`/scenario-locked target
/// lands in, mirroring `DatasetOverlay::CacheBust`'s own per-variant match.
fn dataset_cache_bust_mut(dataset: &mut Dataset) -> Option<&mut Option<CacheBust>> {
    match dataset {
        Dataset::Synthetic(value) => Some(&mut value.prompts.cache_bust),
        Dataset::File(value) => Some(&mut value.cache_bust),
        Dataset::Public(value) => Some(&mut value.cache_bust),
        // An agent task corpus carries no prompt bytes to cache-bust.
        Dataset::AgentTasks(_) => None,
    }
}

/// Project a scenario lock's shared marker target into the authored dataset DTO.
fn scenario_cache_bust_target(
    target: aiperf_core::model::exchange::cache_bust::CacheBustTarget,
) -> CacheBustTarget {
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget as MarkerTarget;
    match target {
        MarkerTarget::None => CacheBustTarget::None,
        MarkerTarget::SystemPrefix => CacheBustTarget::SystemPrefix,
        MarkerTarget::SystemSuffix => CacheBustTarget::SystemSuffix,
        MarkerTarget::FirstTurnPrefix => CacheBustTarget::FirstTurnPrefix,
        MarkerTarget::FirstTurnSuffix => CacheBustTarget::FirstTurnSuffix,
        MarkerTarget::WarmupIsolationSystem => CacheBustTarget::WarmupIsolationSystem,
        MarkerTarget::WarmupIsolationFirstTurn => CacheBustTarget::WarmupIsolationFirstTurn,
    }
}

fn materialize_config(
    mut authored: PartialConfig,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
) -> Result<BenchmarkConfig> {
    // The named scenario supplies defaults for the fields it locks or
    // defaults, applied only where the caller (CLI flag or Config-v2 file)
    // left the field unset -- matching the documented `--scenario` contract
    // regardless of which authoring surface named it. An authored value that
    // conflicts still reaches `validate_effective_scenario_locks` unchanged.
    let scenario = authored
        .scenario
        .clone()
        .resolve_optional()
        .and_then(|name| crate::agentx::scenario::get_scenario(&name));
    // Resolve the trajectory-start window before datasets materialize: the
    // completed pair is projected onto every dataset whose replay reads one
    // (`project_trajectory_window`), and that projection must land before the
    // synthesis-block finalization inside `materialize_datasets` fills the
    // block's defaults. The raw pair (absent when nothing authored a bound
    // and no scenario locks one) gates that projection: the resolved
    // defaults alone never put a synthesis block on a dataset.
    let raw_trajectory_window = (
        authored
            .trajectory_start_min_ratio
            .resolve_optional()
            .or_else(|| {
                scenario
                    .as_ref()
                    .and_then(|spec| spec.default_trajectory_start_min_ratio)
            }),
        authored
            .trajectory_start_max_ratio
            .resolve_optional()
            .or_else(|| {
                scenario
                    .as_ref()
                    .and_then(|spec| spec.default_trajectory_start_max_ratio)
            }),
    );
    let trajectory_window =
        complete_trajectory_window(raw_trajectory_window.0, raw_trajectory_window.1);
    let streams_authored =
        authored.dataset_streams.cli.is_some() || authored.dataset_streams.config.is_some();
    // The CLI dataset layer lowers first: without an authored dataset it
    // builds the dataset item itself, and its overlays join the owner's
    // operations at the layer's position.
    let config_authored = authored.datasets.config.is_some();
    let mut dataset_values = authored
        .datasets
        .config
        .take()
        .unwrap_or_else(|| vec![default_dataset()]);
    let cli_overlays = crate::resolve::options::canonical_options::dataset::lower_cli_datasets(
        &mut dataset_values,
        config_authored,
        &authored.datasets.cli,
        crate::resolve::options::canonical_options::dataset::DatasetLayerStage::All,
        authored.input_config_fields.as_mut(),
        &authored.datasets.authored_media_batch,
    )?;
    let cli_built = !config_authored && authored.datasets.cli.builds_dataset();
    let datasets_authored = config_authored || cli_built;
    let dataset_overlays_authored =
        !authored.datasets.overlays.is_empty() || !cli_overlays.is_empty();
    let position = authored
        .datasets
        .cli
        .position
        .min(authored.datasets.overlays.len());
    authored
        .datasets
        .overlays
        .splice(position..position, cli_overlays);
    if let Some(fields) = authored.input_config_fields.as_mut() {
        fields.extend(
            effective_dataset_prompt_files(&authored.datasets, dataset_values.len())?
                .into_keys()
                .map(|index| format!("datasets.{index}.system_prompt")),
        );
    }
    authored.datasets.config = Some(dataset_values);

    let dataset_streams = authored.dataset_streams.resolve_optional();
    let shadow_replay = authored.shadow_replay.resolve_optional();
    let mut datasets = if streams_authored && !datasets_authored && !dataset_overlays_authored {
        None
    } else {
        // A loop scenario (agentperf-v2) places every lane on its loop, so no
        // dataset reads a trajectory-start window; the oracle's loop ignores
        // the scenario's ratios the same way. The run-level pair stays.
        let dataset_window = if scenario
            .as_ref()
            .is_some_and(|spec| spec.loop_rules.is_some())
        {
            (None, None)
        } else {
            raw_trajectory_window
        };
        Some(materialize_datasets(authored.datasets, dataset_window)?)
    };
    if let Some(target) = scenario.as_ref().and_then(|spec| spec.require_cache_bust)
        && let Some(dataset) = datasets.as_mut().and_then(|datasets| datasets.first_mut())
    {
        let cache_bust = dataset_cache_bust_mut(dataset).ok_or_else(|| {
            anyhow!("a scenario that requires cache busting cannot run an agent task corpus")
        })?;
        cache_bust.get_or_insert_with(|| CacheBust {
            target: scenario_cache_bust_target(target),
            media_uuids: false,
        });
    }
    let metrics = materialize_metrics(authored.metrics, authored.metrics_overlays);
    let mut artifacts = materialize_artifacts(authored.artifacts, authored.artifacts_overlays)?;
    if metrics.sketch == Some(true) {
        artifacts.records_path = None;
        artifacts.records_csv_path = None;
        artifacts.records_parquet_path = None;
        artifacts.raw_path = None;
        artifacts.outputs_path = None;
        artifacts.trace = false;
    }
    if datasets.as_ref().is_some_and(|datasets| {
        datasets
            .iter()
            .any(|dataset| matches!(dataset, Dataset::File(file) if file.graph.is_some()))
    }) {
        artifacts
            .graph_tool_time_path
            .get_or_insert_with(|| "profile_export_graph_tool_time.json".to_owned());
        artifacts
            .graph_trace_summary_path
            .get_or_insert_with(|| "profile_export_graph_trace_summary.json".to_owned());
        artifacts
            .graph_replay_metrics_path
            .get_or_insert_with(|| "metrics.json".to_owned());
        artifacts
            .graph_replay_failures_path
            .get_or_insert_with(|| "failures.tsv".to_owned());
        artifacts
            .graph_replay_provenance_path
            .get_or_insert_with(|| "replay-provenance.json".to_owned());
        artifacts
            .graph_replay_backend_metadata_path
            .get_or_insert_with(|| "backend-metadata.json".to_owned());
    }
    let models = materialize_models(authored.models)?;
    // The SageMaker derivation reads two provenance facts the resolution
    // below consumes: whether the transport was explicitly authored (an
    // explicit non-sagemaker transport conflicts with a set endpoint name,
    // while an absent or detected one yields to it), and whether the
    // endpoint URLs were authored on any surface (the CLI default
    // `http://127.0.0.1:8000` is a default, not an authored value, so the
    // derivation replaces it with the derived SageMaker runtime host).
    let transport_explicit = matches!(authored.transport, AuthoredValue::Explicit(_));
    // The empty URL list a URL-less dialect implies is not an authored URL.
    let endpoint_urls_authored = authored
        .endpoint
        .overlays
        .iter()
        .any(|overlay| match overlay {
            EndpointOverlay::Urls(AuthoredValue::Explicit(urls)) => !urls.is_empty(),
            EndpointOverlay::Urls(AuthoredValue::Auto) => true,
            _ => false,
        });
    let mut server_metrics =
        materialize_server_metrics(authored.server_metrics, detector, evidence)?;
    let mut gpu_telemetry = materialize_gpu_telemetry(authored.gpu_telemetry, detector, evidence)?;
    // Materialized here rather than at the struct literal below so the
    // dry-run force-off can see it: the transport is resolved after the
    // endpoint, and the network-latency policy is one of the collectors that
    // force-off must reach.
    let mut network_latency =
        materialize_network_latency(authored.network_latency, authored.network_latency_overlays);
    let mut export = authored.export.resolve(default_export);
    for overlay in authored.export_overlays {
        match overlay {
            ExportOverlay::GenaiPerfJson(value) => export.genai_perf.json = value,
        }
    }
    // Export-sink operations (YAML, then env and CLI) materialize their sink
    // from its declared default on first use and update it field by field,
    // so a CLI flag of one sink keeps the YAML-authored others (the oracle's
    // deep merge).
    for overlay in authored.otel_overlays {
        let otel = export.otel.get_or_insert_with(otel_sink_default);
        match overlay {
            OtelOverlay::Section => {}
            OtelOverlay::Field(op) => op.apply(otel),
            OtelOverlay::ResourceAttributes(value) => otel.resource_attributes = value,
            OtelOverlay::StreamMetricsEnabled(value) => otel.stream_metrics_enabled = value,
            OtelOverlay::StreamTimingEnabled(value) => otel.stream_timing_enabled = value,
        }
    }
    for overlay in authored.wandb_overlays {
        let wandb = export.wandb.get_or_insert_with(wandb_sink_default);
        match overlay {
            WandbOverlay::Section => {}
            WandbOverlay::Field(op) => op.apply(wandb),
        }
    }
    for overlay in authored.mlflow_overlays {
        let mlflow = export.mlflow.get_or_insert_with(mlflow_sink_default);
        match overlay {
            MlflowOverlay::Section => {}
            MlflowOverlay::Field(op) => op.apply(mlflow),
            MlflowOverlay::Tags(value) => mlflow.tags = value,
            MlflowOverlay::ArtifactGlobs(value) => mlflow.artifact_globs = value,
        }
    }
    let (visibility, disabled_without_dev_mode) =
        resolve_metric_visibility(export.visibility, authored.metric_visibility_overlays);
    export.visibility = visibility;
    for env_var in disabled_without_dev_mode {
        tracing::warn!("Developer mode is not enabled, disabling {env_var}");
    }
    if let Some(percent) = metrics.usage_diff_threshold_pct {
        export.console_txt.usage_diff_threshold_pct = percent;
    }
    if let Some(percent) = metrics.osl_mismatch_threshold_pct {
        export.console_txt.osl_mismatch_threshold_pct = percent;
    }
    if let Some(tokens) = metrics.osl_mismatch_max_tokens {
        export.console_txt.osl_mismatch_max_tokens = tokens;
    }
    // The HTTP trace-timing console table gates on the resolved trace fold:
    // native `--trace`/`--show-trace-timing` are one capture switch, and the
    // table renders exactly when trace capture is on.
    export.console_txt.trace_timing = artifacts.trace;
    // Artifact admission belongs to export.consoleTxt, not a scrape sidecar.
    // Preserve an explicitly authored false even when server metrics are on.
    if export.console_txt.model_names.is_empty() {
        export.console_txt.model_names = models
            .items
            .iter()
            .map(|model| model.name.clone())
            .collect();
    }

    // Inspect the operations, not the resolved value: explicitly authoring
    // the disabled default still requests a policy gRPC/WebSocket cannot apply.
    let read_idle_authored = authored.endpoint.overlays.iter().any(|overlay| {
        matches!(
            overlay,
            EndpointOverlay::Field(
                crate::resolve::options::canonical_options::endpoint::EndpointOp::ReadIdleTimeout(
                    AuthoredValue::Explicit(_)
                )
            )
        )
    });
    let mut endpoint = materialize_endpoint(
        authored.endpoint,
        detector,
        evidence,
        scenario.as_ref(),
        authored.input_config_fields.as_mut(),
    )?;
    // Transport selection resolves after the endpoint: an omitted transport is
    // selected from the first endpoint URL's scheme against the registered
    // transports' declared `url_schemes` metadata (the oracle's
    // `detect_transport_from_url`), so the endpoint must be materialized
    // first. `http`/`https` still resolve to `http`; the native-only `grpc`
    // and `websocket` transports become reachable by scheme. Unlike the other
    // auto-capable fields, an omitted transport is *detected* rather than
    // defaulted: the previous fixed `http` default was itself the oracle's
    // single-outcome detection, and this keeps that outcome while letting the
    // wider native transport set answer for its own schemes.
    let transport_url = endpoint
        .urls
        .first()
        .cloned()
        .unwrap_or_else(|| default_endpoint().urls[0].clone());
    let transport_target = DetectionTarget::Transport {
        url: transport_url.clone(),
    };
    // An endpoint URL is a supported credential carrier, so the diagnostics
    // around detection name it redacted rather than Debug-printing the raw
    // value.
    let transport_label = format!(
        "Transport {{ url: {:?} }}",
        aiperf_core::model::exchange::redact::redact_url(&transport_url)
    );
    let mut transport = match authored.transport {
        AuthoredValue::Explicit(transport) => transport,
        absent_or_auto => {
            let result = detector
                .detect(&transport_target)
                .with_context(|| format!("detect {transport_label}"))?;
            let DetectedValue::Transport(transport) = result.value else {
                bail!("detector returned the wrong value type for {transport_label}");
            };
            if matches!(absent_or_auto, AuthoredValue::Auto) {
                evidence.push(DetectionEvidence {
                    target: transport_target,
                    detail: result.detail,
                });
            }
            transport
        }
    };
    if read_idle_authored {
        let unsupported = match &transport {
            Transport::Grpc => Some(("gRPC", "endpoint.timeout")),
            Transport::Websocket(_) => Some((
                "WebSocket",
                "benchmark.transport.stream_idle_timeout_seconds",
            )),
            _ => None,
        };
        if let Some((name, alternative)) = unsupported {
            bail!(
                "endpoint.readIdleTimeout (--read-idle-timeout-seconds) applies to HTTP \
                 transports; this run uses {name}. Remove the option (including an explicit \
                 300 or 0) and use {alternative} instead."
            );
        }
    }
    // Server-metrics and GPU-telemetry scraping dial a real inference-server
    // URL; under `transport: dry_run` that URL is not a live server (the CLI
    // `--dry-run` flag path already forces both off via
    // `CanonicalOverlay::{GpuTelemetryEnabled,ServerMetricsEnabled}` in
    // `profile.rs`, but a Config-v2 author who sets `transport.type: dry_run`
    // directly bypasses that CLI-only overlay). Force both off here so either
    // authoring surface gets the same fail-safe default.
    //
    // Network-latency calibration is the third collector that dials, and it is
    // keyed on the *resolved transport* for the same reason: its active probe
    // opens a fresh TCP connection to the endpoint at every ping interval, so
    // against the reserved `dry-run.invalid` name it can only fail. Only the
    // probe mode is suppressed — a fixed `mean_ms` dials nothing and still
    // adjusts the analytic metrics, so it must survive a dry run.
    if matches!(transport, Transport::DryRun(_)) {
        server_metrics.enabled = false;
        gpu_telemetry.enabled = false;
        if network_latency.enabled && network_latency.mean_ms.is_none() {
            network_latency.enabled = false;
        }
        // The two endpoint-control hooks dial the benchmarked endpoint too,
        // and both consumers key on section *presence* with no transport
        // check: the single-process executor POSTs the KV-cache reset
        // (`aiperf/src/execute_mode.rs` `run_single_process_reset_kv_cache`) and the
        // profiler phase sidecar starts/stops the server profiler
        // (`engine/runtime` `attach_server_profiler_hook`). Under `dry_run`
        // the endpoint is the CLI's reserved `http://dry-run.invalid` name
        // (RFC 2606) or, for a Config-v2 `endpoint.dryRun` with no authored
        // URL, an empty URL list, so either hook can only fail. Clear both
        // here so neither endpoint-control hook attempts a dial on either
        // authoring surface. `profile.rs` announces authored hook removal;
        // these two fields are dropped from the resolved config, not recorded
        // as disabled.
        endpoint.reset_kv_cache = None;
        endpoint.server_profiler = None;
    }
    // The GPU telemetry console sections gate on resolved telemetry
    // enablement; the report's telemetry series supply the data. This projects
    // *after* the dry-run force-off above so the export surface stays
    // consistent with the resolved enablement.
    export.console_txt.gpu_telemetry = gpu_telemetry.enabled;
    if server_metrics.enabled {
        let has_format = |format: &str| server_metrics.formats.iter().any(|value| value == format);
        export.server_metrics = Some(ServerMetricsExport {
            json: has_format("json"),
            csv: has_format("csv"),
        });
        export.parquet = has_format("parquet").then_some(ParquetExport { enabled: true });
    }
    // The single SageMaker derivation seam: CLI `profile` and
    // `config validate` both funnel through here, so the oracle's
    // before/after-validator behavior (transport fill and conflict, URL
    // derivation, readiness rejection, SigV4 default, region requirement)
    // applies identically on every authoring surface.
    aiperf_core::config::sagemaker::apply_sagemaker_derivation(
        &mut endpoint,
        &mut transport,
        aiperf_core::config::sagemaker::SageMakerDerivation {
            transport_explicit,
            urls_authored: endpoint_urls_authored,
        },
    )?;

    let tokenizer = materialize_tokenizer(authored.tokenizer, detector, evidence, &models)?;

    // The CLI phase layer captures its authored provenance while it lowers.
    let mut input_config_fields = authored.input_config_fields;
    let finite_replay = authored.finite_replay.resolve_optional();
    let finite_replay_enabled = finite_replay == Some(true);
    let mut config = BenchmarkConfig {
        input_config_fields: None,
        input_config_datasets: authored.input_config_datasets,
        models: Some(models),
        endpoint: Some(endpoint),
        tokenizer: Some(tokenizer),
        transport: Some(transport),
        runtime: Some(materialize_runtime(
            authored.runtime,
            authored.runtime_overlays,
        )),
        logging: authored.logging.resolve(Logging::default),
        metrics: Some(metrics),
        artifacts: Some(artifacts),
        metadata: authored.metadata.resolve_optional(),
        datasets,
        dataset_streams,
        shadow_replay,
        phases: Some(materialize_phases(
            authored.phases,
            detector,
            evidence,
            scenario.as_ref(),
            input_config_fields.as_mut(),
            finite_replay_enabled,
        )?),
        export: Some(export),
        gpu_telemetry: Some(gpu_telemetry),
        server_metrics: Some(server_metrics),
        network_latency: Some(network_latency),
        content_server: materialize_content_server(
            authored.content_server,
            authored.content_server_overlays,
        ),
        accuracy: authored.accuracy.resolve_optional(),
        agent: authored.agent.resolve_optional(),
        endpoint_profiles: authored.endpoint_profiles.resolve(serde_json::Map::new),
        scenario: authored.scenario.resolve_optional(),
        replay_engine: authored.replay_engine.resolve_optional(),
        system_idle_gap_cap_seconds: authored
            .system_idle_gap_cap_seconds
            .resolve_optional()
            .or_else(|| {
                scenario
                    .as_ref()
                    .and_then(|spec| spec.system_idle_gap_cap_seconds)
            }),
        burst_phase_starts: authored.burst_phase_starts.resolve_optional(),
        finite_replay,
        ignore_trace_delays: authored.ignore_trace_delays.resolve(|| false),
        trajectory_start_max_ratio: trajectory_window.1,
        trajectory_start_min_ratio: trajectory_window.0,
        unsafe_override: authored.unsafe_override.resolve(|| false),
        agentx_fast: authored.agentx_fast.resolve(|| false),
    };
    config.input_config_fields = input_config_fields;
    Ok(config)
}

fn materialize_network_latency(
    authored: RootNode<NetworkLatencyConfig>,
    overlays: Vec<NetworkLatencyOverlay>,
) -> NetworkLatencyConfig {
    let mut value = authored.resolve(NetworkLatencyConfig::default);
    for overlay in overlays {
        match overlay {
            NetworkLatencyOverlay::Automatic(automatic) => {
                value.enabled = automatic;
                if automatic {
                    value.mean_ms = None;
                }
            }
            NetworkLatencyOverlay::MeanMs(mean_ms) => {
                value.enabled = true;
                value.mean_ms = Some(mean_ms);
            }
            NetworkLatencyOverlay::PingInterval(ping_interval) => {
                value.ping_interval = ping_interval;
            }
            NetworkLatencyOverlay::Enabled(enabled) => value.enabled = enabled,
            NetworkLatencyOverlay::MeanMsExact(mean_ms) => value.mean_ms = mean_ms,
        }
    }
    value
}

/// Materialize the optional content-server policy. Unlike the telemetry
/// policies the section stays absent unless it is enabled: an unconfigured
/// run owns no content server, and `Enabled(false)` drops an authored
/// section from the wire entirely.
fn materialize_content_server(
    authored: RootNode<ContentServerConfig>,
    overlays: Vec<ContentServerOverlay>,
) -> Option<ContentServerConfig> {
    let base = authored.resolve_optional();
    if base.is_none() && overlays.is_empty() {
        return None;
    }
    let mut value = base.unwrap_or_else(
        crate::resolve::options::canonical_options::benchmark::content_server::default_config,
    );
    for overlay in overlays {
        match overlay {
            ContentServerOverlay::Section => {}
            ContentServerOverlay::Field(op) => op.apply(&mut value),
            ContentServerOverlay::Enabled(enabled) => value.enabled = enabled,
            ContentServerOverlay::Dir(dir) => value.content_dir = Some(dir),
            ContentServerOverlay::Host(host) => value.host = host,
            ContentServerOverlay::Port(port) => value.port = port,
            ContentServerOverlay::MaxTrackedRecords(max) => value.max_tracked_records = max,
        }
    }
    value.enabled.then_some(value)
}

/// Whether a resolved run still names the reserved discovery spelling.
///
/// The spelling is resolved during planning, so a run that still carries it
/// would benchmark a model literally called `auto`. `materialize_models`
/// refuses it while a plan is being built; this is the same check for a run
/// that arrives already materialized over the protocol-v2 boundary.
pub fn names_reserved_model(run: &aiperf_core::config::model::run::BenchmarkRun) -> bool {
    run.cfg.models.as_ref().is_some_and(|models| {
        models.items.iter().any(|item| {
            item.name == crate::resolve::options::canonical_options::benchmark::RESERVED_AUTO_MODEL
        })
    })
}

fn materialize_models(authored: PartialModels) -> Result<Models> {
    // The reserved discovery spelling is resolved against the endpoint's model
    // listing by `aiperf profile` before this runs. Every other surface reaches
    // here with it still authored — `config validate`, which validates a
    // document without a live endpoint; a Kubernetes direct submission or
    // sweep; and the Kubernetes operator's in-cluster materialization, which is
    // deliberately network-free and never plans through `aiperf profile`.
    // Refuse rather than benchmark a model literally named `auto`.
    if let AuthoredValue::Explicit(items) = &authored.items
        && items.iter().any(|item| {
            item.name == crate::resolve::options::canonical_options::benchmark::RESERVED_AUTO_MODEL
        })
    {
        bail!(
            "`{}` is the reserved spelling for adopting the endpoint's served model, and \
             this surface cannot query the endpoint; pass --model <name>",
            crate::resolve::options::canonical_options::benchmark::RESERVED_AUTO_MODEL
        );
    }
    if matches!(authored.items, AuthoredValue::Absent) {
        // `resolve_discovered_model` authors the endpoint's model before
        // materialization. Refuse callers that bypass discovery without an
        // explicit model. The default below supplies strategy settings, while
        // model items must come from exactly one authoring surface.
        bail!(
            "missing required option --model: pass --model <name> or --model-names \
             <name>[,<name>...], or set `model` in the config file; there is no default model"
        );
    }
    let mut value = default_models();
    apply_non_auto(
        &mut value.strategy,
        authored.strategy,
        false,
        "run.cfg.models.strategy",
    )?;
    apply_non_auto(
        &mut value.items,
        authored.items,
        false,
        "run.cfg.models.items",
    )?;
    Ok(value)
}

fn materialize_runtime(authored: RootNode<Runtime>, overlays: Vec<RuntimeOverlay>) -> Runtime {
    let mut value = authored.resolve(Runtime::default);
    for overlay in overlays {
        match overlay {
            RuntimeOverlay::Field(op) => op.apply(&mut value),
            RuntimeOverlay::Section => {}
            RuntimeOverlay::WorkersMax(workers_max) => value.workers_max = Some(workers_max),
        }
    }
    // The materializer owns the unauthored live-cadence default: an authored
    // `stats_interval` (including 0, "no custom tick") stays as authored, and
    // an unset interval resolves to the per-UI cadence here rather than at the
    // consumer (`Runtime::realtime_metrics_interval`).
    if value.stats_interval.is_none() {
        value.stats_interval = Some(value.ui.default_stats_interval_seconds());
    }
    value
}

fn materialize_metrics(authored: RootNode<Metrics>, overlays: Vec<MetricsOverlay>) -> Metrics {
    let mut value = authored.resolve(default_metrics);
    for overlay in overlays {
        match overlay {
            MetricsOverlay::Field(op) => op.apply(&mut value),
            MetricsOverlay::SteadyStateSection => {
                value.steady_state.get_or_insert_with(
                    crate::resolve::options::canonical_options::metrics::steady_state_section_default,
                );
            }
            MetricsOverlay::SteadyStateEnabled(enabled) => {
                value
                    .steady_state
                    .get_or_insert_with(
                        crate::resolve::options::canonical_options::metrics::steady_state_section_default,
                    )
                    .enabled = enabled;
            }
            MetricsOverlay::SteadyStateFraction(fraction) => {
                value
                    .steady_state
                    .get_or_insert_with(
                        crate::resolve::options::canonical_options::metrics::steady_state_section_default,
                    )
                    .fraction = fraction;
            }
            MetricsOverlay::SteadyStateHybridLatency(hybrid_latency) => {
                value
                    .steady_state
                    .get_or_insert_with(
                        crate::resolve::options::canonical_options::metrics::steady_state_section_default,
                    )
                    .hybrid_latency = hybrid_latency;
            }
            MetricsOverlay::SliceDurationSeconds(seconds) => {
                value.slice_duration_seconds = Some(seconds)
            }
            MetricsOverlay::Slos(slos) => value.slos.extend(slos),
            MetricsOverlay::TdigestCompression(compression) => {
                value.tdigest_compression = Some(compression)
            }
        }
    }
    value
}

fn materialize_artifacts(
    authored: RootNode<Artifacts>,
    overlays: Vec<ArtifactsOverlay>,
) -> Result<Artifacts> {
    let mut value = authored.resolve(default_artifacts);
    // An authored `export_outputs_json` bool is explicit policy, whether it
    // came from Config-v2 YAML (pushed as a config-sourced overlay before any
    // CLI overlay) or from an explicit `--export-outputs-json` /
    // `--no-export-outputs-json` flag. The `--export-level raw` implication
    // fills `outputs_path` only while no such overlay has spoken, so an
    // authored `false` survives a later raw level while an explicit CLI
    // override still wins by folding after the config-sourced marker.
    let mut outputs_explicit = false;
    for overlay in overlays {
        match overlay {
            ArtifactsOverlay::Field(op) => op.apply(&mut value),
            ArtifactsOverlay::OutputsJson(enabled) => {
                outputs_explicit = true;
                value.outputs_path = enabled.then(|| "outputs.json".to_owned())
            }
            ArtifactsOverlay::Raw(raw) => {
                value.raw_path = raw.then(|| "profile_export_raw.jsonl".to_owned());
                if raw && !outputs_explicit {
                    value.outputs_path = Some("outputs.json".to_owned());
                }
            }
            ArtifactsOverlay::ExportLevel(level) => {
                // The level arms assign derived DEFAULT names. The oracle keys
                // every export name off `ArtifactsConfig._base()`, so under an
                // authored export stem (a config-sourced `artifacts.prefix`
                // folds before any CLI overlay) the defaults follow the stem;
                // with no stem they stay the built-in filenames.
                let records_name = value.secondary_export_name("profile_export.jsonl", ".jsonl");
                match level.as_str() {
                    "summary" => {
                        value.records_path = None;
                        value.records_csv_path = None;
                        value.records_parquet_path = None;
                        value.raw_path = None;
                    }
                    "records" => {
                        value.records_path = Some(records_name);
                        value.records_csv_path = None;
                        value.records_parquet_path = None;
                        value.raw_path = None;
                    }
                    "raw" => {
                        value.records_path = Some(records_name);
                        value.records_csv_path = None;
                        value.records_parquet_path = None;
                        let raw_name =
                            value.secondary_export_name("profile_export_raw.jsonl", "_raw.jsonl");
                        value.raw_path = Some(raw_name);
                        if !outputs_explicit {
                            let outputs_name =
                                value.secondary_export_name("outputs.json", "_outputs.json");
                            value.outputs_path.get_or_insert(outputs_name);
                        }
                    }
                    _ => bail!("--export-level must be one of: summary, records, raw"),
                }
            }
            ArtifactsOverlay::ProfileExportPrefix(prefix, field) => {
                let prefix = reduce_absolute_export_prefix(&prefix);
                if prefix.is_empty() {
                    // `Path('')` stringifies to `.` in the oracle's CLI model.
                    apply_export_stem(&mut value, ".".to_owned());
                } else {
                    apply_export_stem(&mut value, normalize_profile_export_prefix(&prefix, field)?);
                }
            }
            ArtifactsOverlay::ConfigProfileExportPrefix(prefix, field) => {
                let normalized = if prefix.is_empty() {
                    String::new()
                } else {
                    normalize_profile_export_prefix(&prefix, field)?
                };
                apply_export_stem(&mut value, normalized);
            }
            ArtifactsOverlay::ProfileContract(contract, field) => {
                value.profile_contract = Some(parse_profile_contract(&contract, field)?);
            }
        }
    }
    // The oracle derives `export_outputs_json` from the FINAL `raw` value when
    // the user did not author it explicitly
    // (`ArtifactsConfig._apply_raw_implies_outputs_json`), so a CLI export
    // level that downgrades a config-authored `raw: true` also withdraws the
    // implied `outputs.json`. The in-loop `Raw` arm fills the implication
    // eagerly, and the level arms only null the raw path, so recompute it once
    // here from the resolved `raw_path`. An explicitly authored
    // `exportOutputsJson` (either surface) sets `outputs_explicit` and keeps
    // its own decision — the oracle honors an explicit True/False at any
    // level.
    if !outputs_explicit {
        let implied = value
            .raw_path
            .as_ref()
            .map(|_| value.secondary_export_name("outputs.json", "_outputs.json"));
        value.outputs_path = implied;
    }
    Ok(value)
}

/// Assign a normalized export stem and re-derive the records, raw, and
/// outputs names that are already present; an empty stem clears an earlier one
/// and restores the default names instead. The records CSV and Parquet paths
/// are not renamed here. Shared by both authoring surfaces' prefix overlays.
fn apply_export_stem(value: &mut Artifacts, prefix: String) {
    if prefix.is_empty() {
        // A Config-v2 empty string is a falsy prefix in the oracle: clear any
        // earlier stem and restore the default names on existing outputs.
        value.export_stem = None;
        if value.records_path.is_some() {
            value.records_path = Some("profile_export.jsonl".to_owned());
        }
        if value.raw_path.is_some() {
            value.raw_path = Some("profile_export_raw.jsonl".to_owned());
        }
        if value.outputs_path.is_some() {
            value.outputs_path = Some("outputs.json".to_owned());
        }
        return;
    }
    value.export_stem = Some(prefix.clone());
    if value.records_path.is_some() {
        value.records_path = Some(format!("{prefix}.jsonl"));
    }
    if value.raw_path.is_some() {
        value.raw_path = Some(format!("{prefix}_raw.jsonl"));
    }
    if value.outputs_path.is_some() {
        value.outputs_path = Some(format!("{prefix}_outputs.json"));
    }
}

/// Normalize the authored export prefix at the authoring boundary, naming the
/// authoring knob in the rejection.
///
/// The rule set lives once in `aiperf_core::model::report::export_prefix::normalize_export_prefix`
/// so the archive reader and the runs index — which re-derive the stem from
/// the recorded prefix — cannot drift from what the runtime wrote.
///
/// This is the shared fold for both authoring surfaces. The oracle's
/// absolute-prefix reduction (`_converter_runtime.py`: `p.name if
/// p.is_absolute() else str(p)`) applies only to CLI conversion, so only the
/// CLI overlay variant ([`ArtifactsOverlay::ProfileExportPrefix`]) reduces
/// before calling this fold. A Config-v2 `artifacts.prefix`
/// ([`ArtifactsOverlay::ConfigProfileExportPrefix`]) is not reduced, so the
/// stem rules here reject an absolute one. That is a deliberate fail-closed
/// divergence, not oracle behavior: the oracle's `ArtifactsConfig` has no
/// `prefix` validator and `_base()` only strips known suffixes, so it accepts
/// a configured absolute prefix and writes the family outside the artifact
/// directory (`self.dir / f"{base}.json"`).
fn normalize_profile_export_prefix(prefix: &str, field: &str) -> Result<String> {
    aiperf_core::model::report::export_prefix::normalize_export_prefix(prefix)
        .map_err(|error| anyhow!("{field} {error}"))
}

/// Reduce an absolute CLI-authored export prefix to its final component,
/// matching the oracle's `build_artifacts` (`_converter_runtime.py`: `p.name
/// if p.is_absolute() else str(p)`).
///
/// The oracle's comment gives the reason: the directory portion would bypass
/// per-run artifact isolation, so an absolute prefix names a file *inside* the
/// run's artifact directory. The reduction happens only for the CLI overlay
/// variant, because the oracle applies it only when converting CLI flags; a
/// Config-v2 `artifacts.prefix` is not reduced and an absolute one is still
/// rejected (see `normalize_profile_export_prefix` for why that fail-closed
/// divergence is deliberate).
///
/// `Path::is_absolute` is the platform's own notion, so `C:\bench` reduces on
/// Windows exactly as the oracle's `Path.is_absolute()` does, while the same
/// spelling stays a relative, `:`-bearing stem — and is still refused — on
/// Unix. A prefix with no ordinary file name is returned unchanged and is
/// rejected by the stem rules: a root-only prefix (`/`) reports the empty
/// stem, and a `..`-terminated one (`/a/..`) reports a non-relative stem.
fn reduce_absolute_export_prefix(prefix: &str) -> String {
    let path = std::path::Path::new(prefix);
    if !path.is_absolute() {
        return prefix.to_owned();
    }
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| prefix.to_owned())
}

/// Parse the explicitly selected profile artifact contract at the shared
/// fold, naming the authoring knob in the closed-set rejection. Both
/// surfaces validate before pushing the overlay (the CLI declared
/// validator; the Config-v2 typed decode), so this is the fold's
/// defense-in-depth re-check.
fn parse_profile_contract(
    contract: &str,
    field: &str,
) -> Result<aiperf_core::model::report::profile_contract::ProfileArtifactContract> {
    aiperf_core::model::report::profile_contract::ProfileArtifactContract::parse(contract)
        .map_err(|_| anyhow!("{field} must be one of: native, agentx-1.0.12"))
}

/// Test helper: the endpoint a decoded document's YAML layer materializes
/// on its own (no environment or CLI operations).
#[cfg(any(test, feature = "test-util"))]
pub fn materialize_yaml_endpoint(
    run: &PartialCanonicalRun,
    detector: &mut impl CanonicalDetector,
) -> Result<Endpoint> {
    let overlays = run
        .yaml_operations
        .iter()
        .filter_map(|(_, overlay)| match overlay {
            CanonicalOverlay::Endpoint(overlay) => Some(overlay.clone()),
            _ => None,
        })
        .collect();
    materialize_endpoint(
        PartialEndpoint { overlays },
        detector,
        &mut Vec::new(),
        None,
        None,
    )
}

/// Trial identity's warmup retirement (one policy for local and Kubernetes
/// trials): drop every warmup phase, hand the new first phase no seamless
/// predecessor, and drop the warmup work the profiling phases
/// carry (agentic cache warmup, per-lane warmup requests).
pub fn retire_warmup(phases: &mut Vec<Phase>) {
    phases.retain(|phase| phase.common.kind != Some(PhaseRole::Warmup));
    if let Some(first) = phases.first_mut() {
        first.common.seamless = false;
    }
    for phase in phases {
        phase.common.agentic_cache_warmup_duration = None;
        phase.common.warmup_requests_per_lane = None;
    }
}

/// Effective endpoint-type spelling for artifact naming, without running
/// detection: the last explicit `type` overlay wins over the configured (or
/// default) endpoint type. Endpoint type is not auto-detectable, so no
/// `auto` overlay can reach here.
fn naming_endpoint_type(endpoint: &PartialEndpoint) -> EndpointType {
    let mut value = default_endpoint().endpoint_type;
    for overlay in &endpoint.overlays {
        if let EndpointOverlay::Type(AuthoredValue::Explicit(endpoint_type)) = overlay {
            value = endpoint_type.clone();
        }
    }
    value
}

/// Apply `--extra-inputs` onto the endpoint and return the provenance paths
/// it authored (its constructor already refused a non-string
/// `payload_template`). The oracle converter lifts a string `payload_template`
/// (and a `response_field` riding with it) out of the extras
/// (pinned ai-dynamo/aiperf @ 62510dc2b): under a non-template type the lifted
/// keys are dropped; under the template type a config-authored typed
/// `endpoint.template` is replaced wholesale by the CLI body, and
/// without one the `extra.payload_template` source keeps both keys (pinned ai-dynamo/aiperf @ 62510dc2b).
/// An authored empty object clears the map; extras emptied only by
/// the lift leave the configured map alone.
fn apply_cli_extra(
    value: &mut Endpoint,
    mut extra: serde_json::Map<String, Value>,
    config_has_typed_template: bool,
) -> Result<Vec<&'static str>> {
    let authored_empty = extra.is_empty();
    let is_template = value.endpoint_type.0 == "template";
    if !is_template && extra.remove("payload_template").is_some() {
        extra.remove("response_field");
    }
    if is_template {
        ensure!(
            extra.get("response_field").is_none_or(Value::is_string),
            "endpoint.extra.response_field must be a string for template endpoints; \
             use a string JMESPath selector or remove response_field for auto-detection"
        );
    }
    let mut captured = Vec::new();
    if is_template
        && config_has_typed_template
        && let Some(body) = extra
            .get("payload_template")
            .and_then(Value::as_str)
            .map(str::to_owned)
    {
        value.response_field = extra
            .get("response_field")
            .and_then(Value::as_str)
            .map(str::to_owned);
        value.template = Some(body);
        extra.remove("payload_template");
        extra.remove("response_field");
        captured.push("endpoint.template");
    }
    if authored_empty {
        value.extra.clear();
        captured.push("endpoint.extra");
    } else if !extra.is_empty() {
        // As headers, plus recursion into nested maps: the
        // oracle's `deep_merge` recurses object-into-object, so a CLI
        // `{"nested": {"y": 2}}` keeps the YAML `nested.x`.
        deep_merge_endpoint_maps(&mut value.extra, extra);
        captured.push("endpoint.extra");
    }
    Ok(captured)
}

fn materialize_endpoint(
    authored: PartialEndpoint,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
    scenario: Option<&crate::agentx::scenario::ScenarioSpec>,
    mut input_config_fields: Option<&mut BTreeSet<String>>,
) -> Result<Endpoint> {
    // Per-field authorship: `Auto` detects only while no earlier layer
    // authored the field explicitly (an explicit value is never weakened).
    let mut urls_explicit = false;
    let mut has_typed_template = false;
    let mut value = default_endpoint();
    for overlay in authored.overlays {
        match overlay {
            EndpointOverlay::Field(op) => op.apply(&mut value)?,
            EndpointOverlay::Urls(authored) => {
                let explicit = matches!(authored, AuthoredValue::Explicit(_));
                apply_detected_field(
                    &mut value.urls,
                    authored,
                    urls_explicit,
                    DetectionTarget::EndpointUrls,
                    detector,
                    evidence,
                    |value| match value {
                        DetectedValue::EndpointUrls(value) => Some(value),
                        _ => None,
                    },
                )?;
                urls_explicit |= explicit;
            }
            EndpointOverlay::Type(authored) => {
                match authored {
                    AuthoredValue::Absent => {}
                    AuthoredValue::Explicit(endpoint_type) => value.endpoint_type = endpoint_type,
                    // Endpoint type is not auto-detectable, and no authoring
                    // surface can reach this arm: the CLI validator and the
                    // YAML fold both refuse the reserved `auto` token. Fail
                    // closed rather than inventing a type.
                    AuthoredValue::Auto => bail!(
                        "{}",
                        crate::resolve::options::canonical_options::endpoint::endpoint_type_auto_refusal(
                            "endpoint.type"
                        )
                    ),
                }
            }
            EndpointOverlay::Template {
                body,
                response_field,
            } => {
                value.template = Some(body);
                value.response_field = Some(response_field);
                has_typed_template = true;
            }
            EndpointOverlay::Extra(extra) => value.extra = extra,
            EndpointOverlay::Headers(headers) => {
                // Per-key merge: the oracle deep-merges
                // YAML-authored map entries with CLI entries — YAML siblings
                // survive, CLI wins on collisions. Wholesale replacement
                // silently dropped the earlier surface's keys. An authored
                // empty object (`--header '{}'`) arrives as an empty overlay
                // and CLEARS the map (oracle `deep_merge` replaces
                // the section on an empty dict).
                if headers.is_empty() {
                    value.headers.clear();
                } else {
                    value.headers.extend(headers);
                }
            }
            EndpointOverlay::CliExtra(extra) => {
                let captured = apply_cli_extra(&mut value, extra, has_typed_template)?;
                if let Some(fields) = input_config_fields.as_deref_mut() {
                    fields.extend(captured.iter().map(|path| (*path).to_owned()));
                }
            }
            EndpointOverlay::ResetKvCache(reset_kv_cache) => value.reset_kv_cache = reset_kv_cache,
            // Merge populated members without clearing unauthored YAML siblings.
            EndpointOverlay::ServerProfiler(Some(profiler)) => merge_profiler(&mut value, profiler),
            EndpointOverlay::ServerProfiler(None) => value.server_profiler = None,
            EndpointOverlay::SageMaker(routing) => {
                // Per-field merge: the section collects four independent
                // optional strings, and a later surface (CLI over YAML)
                // overrides member-by-member rather than wholesale.
                let target = value.sagemaker.get_or_insert_with(Default::default);
                if routing.endpoint_name.is_some() {
                    target.endpoint_name = routing.endpoint_name;
                }
                if routing.target_model.is_some() {
                    target.target_model = routing.target_model;
                }
                if routing.inference_component_name.is_some() {
                    target.inference_component_name = routing.inference_component_name;
                }
                if routing.target_variant.is_some() {
                    target.target_variant = routing.target_variant;
                }
            }
        }
    }
    if scenario.is_some_and(|spec| spec.require_streaming) {
        value.streaming = true;
    }
    // Record the effective values after CLI/config merge and URL detection,
    // before validation can report them and before a trial captures its
    // snapshot. Preparation stays on the scope-owning profile entry thread.
    crate::resolve::options::config::template::record_endpoint_secrets(&value);
    ensure!(
        !value.per_chunk_usage || value.use_server_token_count,
        "--per-chunk-usage requires --use-server-token-count"
    );
    ensure!(
        !value.per_chunk_usage || value.endpoint_type.0 == "chat",
        "--per-chunk-usage requires endpoint type 'chat'"
    );
    ensure!(
        !value.per_chunk_usage || value.streaming,
        "--per-chunk-usage requires --streaming"
    );
    // The chat-only gate for `uuid_and_strip` lives here, on the fully
    // resolved endpoint, rather than only at the CLI merge site
    // (`profile.rs` `compile_profile_inner`), which reads a single
    // default-coordinate endpoint type. Every executed run — the base run,
    // each static sweep cell, and every trial — materializes its endpoint
    // through this function, so a sweep cell whose resolved endpoint type is
    // not `chat` refuses here with the offending cell named by the caller's
    // coordinate context. The pinned oracle enforces the same
    // constraint per variation: `build_benchmark_plan` validates each
    // expanded `BenchmarkConfig` (`config/loader/plan.py:87`), whose
    // `_validate_uuid_and_strip` (`config/endpoint.py:635-638`) rejects
    // `uuid_and_strip` on any non-CHAT endpoint type.
    ensure!(
        !value.uuid_and_strip || value.endpoint_type.0 == "chat",
        "endpoint.uuid_and_strip is only supported by the chat endpoint"
    );
    // The session_header trimmed-non-empty rule runs at surface entry on
    // every authoring path (the canonical declaration's validators in
    // `canonical_options::endpoint`); no authored value can violate it here.
    Ok(value)
}

fn materialize_tokenizer(
    authored: PartialTokenizer,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
    models: &Models,
) -> Result<Tokenizer> {
    let config_authored = authored.config.is_some();
    let mut value = authored.config.unwrap_or_else(default_tokenizer);
    // An absent `--tokenizer` derives its name from the required primary
    // model, using the same detection as `--tokenizer auto`. Python
    // `TokenizerConfig.get_tokenizer_name_for_model` returns `self.name or model_name`,
    // with placeholder model names falling back to `builtin` WITH a warning
    // (the detector owns that
    // substitution). An explicit `--tokenizer builtin` still selects the
    // builtin tokenizer, and a Config-v2 tokenizer section keeps its own
    // name.
    //
    // The oracle's swap condition is `not (tokenizer_cfg and
    // tokenizer_cfg.name)` — a
    // nameless tokenizer section (CLI-absent and YAML `tokenizer:` without
    // `name`, which materializes below as `Explicit(None)`) is "no tokenizer
    // name authored" and still derives from the primary model, placeholder
    // swap and warning included. `tokenizer.name: auto` authors `Auto`
    // directly and is unaffected.
    let name = match authored.name {
        AuthoredValue::Absent if !config_authored => AuthoredValue::Auto,
        AuthoredValue::Explicit(None) => AuthoredValue::Auto,
        other => other,
    };
    // Oracle parity: the oracle's placeholder partition runs per
    // model, warning once per
    // placeholder name whenever no tokenizer name is authored, in model
    // order. The primary's warning fires inside `apply_detected_field`
    // below; the loop after it covers the remaining models, so multi-model
    // runs emit the complete oracle warning set in the oracle's model
    // order.
    //
    // Per-model RESOLUTION: with no tokenizer name authored, the oracle
    // resolves one tokenizer name per model
    // (`tokenizer_validator.validate_tokenizer_early` returns
    // `{**fake_to_builtin, **resolved}` over `config.get_model_names()`, and
    // `TokenizerConfig.get_tokenizer_name_for_model` returns that entry), and
    // `InferenceResultParser` tokenizes each request with the tokenizer of the
    // model it names. `run.cfg.tokenizer.per_model` carries those authored
    // names so the engine can build one tokenizer per model; an explicitly
    // authored name wins for every model and leaves the map empty, exactly as
    // the oracle collapses to `{model: resolved[name] for model in model_names}`.
    let is_tokenizer_auto = matches!(name, AuthoredValue::Auto);
    apply_detected_field(
        &mut value.name,
        name,
        config_authored,
        DetectionTarget::TokenizerName,
        detector,
        evidence,
        |value| match value {
            DetectedValue::TokenizerName(value) => Some(value),
            _ => None,
        },
    )?;
    if is_tokenizer_auto {
        // A single-model run needs no table: its one model already resolves to
        // the derived default, so leaving the map empty keeps every artifact
        // and every dispatch on the pre-existing path.
        if models.items.len() > 1 {
            value.per_model = models
                .items
                .iter()
                .map(|model| {
                    let name = if aiperf_core::config::model::tokenizer::is_placeholder_model_name(
                        &model.name,
                    ) {
                        "builtin".to_owned()
                    } else {
                        model.name.clone()
                    };
                    (model.name.clone(), name)
                })
                .collect();
        }
        for placeholder in models
            .items
            .iter()
            .skip(1)
            .map(|model| &model.name)
            .filter(|name| aiperf_core::config::model::tokenizer::is_placeholder_model_name(name))
        {
            // Oracle-verbatim message text; the model also rides as a
            // structured field so log pipelines can filter without parsing
            // the prose.
            tracing::warn!(
                target: aiperf_core::config::logging::TOKENIZER_SUBSTITUTION_TARGET,
                model = %placeholder,
                "{}",
                crate::resolve::options::config::values::placeholder_tokenizer_warning(placeholder)
            );
        }
    }
    apply_non_auto(
        &mut value.revision,
        authored.revision,
        config_authored,
        "run.cfg.tokenizer.revision",
    )?;
    apply_non_auto(
        &mut value.trust_remote_code,
        authored.trust_remote_code,
        config_authored,
        "run.cfg.tokenizer.trust_remote_code",
    )?;
    apply_non_auto(
        &mut value.apply_chat_template,
        authored.apply_chat_template,
        config_authored,
        "run.cfg.tokenizer.apply_chat_template",
    )?;
    apply_non_auto(
        &mut value.server_url,
        authored.server_url,
        config_authored,
        "run.cfg.tokenizer.server_url",
    )?;
    Ok(value)
}

fn materialize_gpu_telemetry(
    authored: PartialTelemetry<GpuTelemetryConfig>,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
) -> Result<GpuTelemetryConfig> {
    let config_authored = authored.config.is_some();
    let mut value = authored.config.unwrap_or_else(default_gpu_telemetry);
    apply_detected_field(
        &mut value.enabled,
        authored.enabled,
        config_authored,
        DetectionTarget::GpuTelemetryEnabled,
        detector,
        evidence,
        detected_enabled,
    )?;
    Ok(value)
}

fn materialize_server_metrics(
    authored: PartialTelemetry<ServerMetricsConfig>,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
) -> Result<ServerMetricsConfig> {
    let config_authored = authored.config.is_some();
    let mut value = authored.config.unwrap_or_else(default_server_metrics);
    apply_detected_field(
        &mut value.enabled,
        authored.enabled,
        config_authored,
        DetectionTarget::ServerMetricsEnabled,
        detector,
        evidence,
        detected_enabled,
    )?;
    Ok(value)
}

fn detected_enabled(value: DetectedValue) -> Option<bool> {
    match value {
        DetectedValue::Enabled(value) => Some(value),
        _ => None,
    }
}

/// Merge base for an output-length overlay on a run that carries no authored
/// OSL. Carries only the engine-required `stddev: 0.0`, so a mean-only overlay
/// decodes as the oracle's `NormalDistribution(mean, stddev=0.0)` (pinned ai-dynamo/aiperf @ 62510dc2b; `stddev`
/// defaults to 0.0). No mean is
/// seeded: the oracle leaves OSL unset
/// unless `--osl` is given — "When not set, the model determines output
/// length" and the converter
/// emits only explicitly-set fields.
fn osl_merge_base() -> Distribution {
    Distribution {
        stddev: Some(0.0),
        ..Distribution::default()
    }
}

/// Merge a prompt-length overlay field-wise onto the run's current
/// distribution: only the fields the overlay sets are written and the rest
/// survive. On dict-authored targets this matches the oracle's per-flag
/// dotted-path mapping plus CLI deep-merge (pinned ai-dynamo/aiperf @ 62510dc2b).
/// A scalar `value` shorthand cannot sit beside parametric fields — the
/// engine's `FixedDistributionSpec` is `deny_unknown_fields` and the config
/// grammar dispatches `value` before `mean` — so the first mean/stddev write
/// rewrites it to `mean`, materializing `stddev: 0.0` when neither side
/// carries one: the engine's `NormalDistributionSpec` requires `stddev`, and
/// the oracle materializes the same 0.0 default for a mean-only normal (the
/// oracle's own deep-merge validation-errors on this scalar edge instead, a
/// known divergence). Other
/// discriminator keys (`peaks`/`points`/`median`) are deliberately left in
/// place, so a mixed result fails closed at engine decode rather than
/// silently discarding the authored distribution kind.
fn merge_length_overlay(target: &mut Distribution, overlay: Distribution) {
    if target.value.is_some() && (overlay.mean.is_some() || overlay.stddev.is_some()) {
        target.mean = overlay.mean.or(target.value);
        target.value = None;
        // `NormalDistributionSpec` requires `stddev` beside `mean`; mirror the
        // oracle's materialized 0.0 default when neither side carries one (the
        // `decode_normal_config_distribution` pattern). An overlay stddev
        // still wins via the write below.
        target.stddev = target.stddev.or(Some(0.0));
    } else if let Some(mean) = overlay.mean {
        target.mean = Some(mean);
    }
    if let Some(stddev) = overlay.stddev {
        target.stddev = Some(stddev);
    }
}

fn effective_dataset_prompt_files(
    authored: &PartialDatasets,
    count: usize,
) -> Result<BTreeMap<usize, PathBuf>> {
    let mut files = authored.prompt_files.clone();
    for selected in &authored.overlays {
        if matches!(
            &selected.overlay,
            DatasetOverlay::Replace(_) | DatasetOverlay::SystemPrompt(_)
        ) {
            files.remove(&resolve_dataset_selector(&selected.selector, count)?);
        }
    }
    Ok(files)
}

/// Refuses a lone media-dimension stddev when the modality's authored document
/// carries no subtable to supply its required `mean`.
///
/// The oracle deep-merges every CLI media override into one document and merges
/// it onto the authored dataset; a lone `stddev` with no authored `mean` leaves
/// the `NormalDistribution`'s required `mean` unfilled and validation refuses
/// (`images.width.normal.mean Field required`). The decision is taken over the modality's *whole* overlay set,
/// not per overlay: the first dimension overlay materializes the subtable, so a
/// per-overlay `is_none()` check would accept a lone stddev that lands after a
/// sibling dimension's mean (`--image-width-mean 100 --image-height-stddev 5`, pinned ai-dynamo/aiperf @ 62510dc2b).
fn refuse_lone_media_stddev_without_an_authored_block(
    overlays: &[SelectedDatasetOverlay],
    values: &[Dataset],
) -> Result<()> {
    // The document each modality overlay merges onto: the authored dataset, or
    // a wholesale replacement when a selecting flag produced one.
    let mut merge_targets: Vec<&Dataset> = values.iter().collect();
    for selected in overlays {
        if let DatasetOverlay::Replace(replacement) = &selected.overlay {
            let index = resolve_dataset_selector(&selected.selector, values.len())?;
            if let Some(slot) = merge_targets.get_mut(index) {
                *slot = replacement;
            }
        }
    }
    for selected in overlays {
        let index = resolve_dataset_selector(&selected.selector, values.len())?;
        let Some(Dataset::Synthetic(target)) = merge_targets.get(index).copied() else {
            continue;
        };
        let message = match &selected.overlay {
            DatasetOverlay::SyntheticImage(ImageOverlay::Width {
                mean: None,
                stddev: Some(_),
            }) if target.images.is_none() => {
                "an image-width stddev requires a mean; \
                 pass --image-width-mean or author images.width.mean"
            }
            DatasetOverlay::SyntheticImage(ImageOverlay::Height {
                mean: None,
                stddev: Some(_),
            }) if target.images.is_none() => {
                "an image-height stddev requires a mean; \
                 pass --image-height-mean or author images.height.mean"
            }
            DatasetOverlay::SyntheticAudio(AudioOverlay::Length {
                mean: None,
                stddev: Some(_),
            }) if target.audio.is_none() => {
                "an audio-length stddev requires a mean; \
                 pass --audio-length-mean or author audio.length.mean"
            }
            _ => continue,
        };
        bail!("dataset[{index}]: {message}");
    }
    Ok(())
}

fn materialize_datasets(
    authored: PartialDatasets,
    trajectory_window: (Option<f64>, Option<f64>),
) -> Result<Vec<Dataset>> {
    let count = authored.config.as_ref().map_or(1, Vec::len);
    let files = effective_dataset_prompt_files(&authored, count)?;
    let mut values = authored.config.unwrap_or_else(|| vec![default_dataset()]);
    for (index, path) in files {
        let prompt = match authored.resolved_prompt_files.get(&path) {
            Some(text) => text.to_string(),
            None => crate::resolve::options::config::values::read_system_prompt_file(&path)?,
        };
        ensure!(
            !prompt.trim().is_empty(),
            "system prompt file {} must not be blank",
            path.display()
        );
        match values
            .get_mut(index)
            .ok_or_else(|| anyhow!("dataset prompt source index {index} is out of range"))?
        {
            Dataset::Synthetic(value) => value.system_prompt = Some(prompt),
            Dataset::File(value) => value.system_prompt = Some(prompt),
            Dataset::Public(value) => value.system_prompt = Some(prompt),
            Dataset::AgentTasks(_) => {
                bail!("dataset[{index}] is an agent task corpus; cannot set a system prompt")
            }
        }
    }
    refuse_lone_media_stddev_without_an_authored_block(&authored.overlays, &values)?;
    for selected in authored.overlays {
        let index = resolve_dataset_selector(&selected.selector, values.len())?;
        let dataset = values
            .get_mut(index)
            .ok_or_else(|| anyhow!("dataset selector index {index} is out of range"))?;
        match selected.overlay {
            DatasetOverlay::Replace(value) => *dataset = value,
            DatasetOverlay::ResolvedRemoteFormat { source, format } => {
                if let Dataset::File(file) = dataset
                    && file.format.is_none()
                    && file.path.as_deref() == Some(source.as_str())
                    && crate::dataset::remote_ref::is_remote_ref(&source)
                {
                    file.format = Some(format);
                }
            }
            DatasetOverlay::Entries(entries, entries_explicit) => match dataset {
                Dataset::Synthetic(value) => value.entries = entries,
                Dataset::File(value) => value.entries = entries,
                Dataset::Public(value) => {
                    value.entries = entries;
                    // A CLI-written count always pins its provenance, so a
                    // `--num-conversations`/`--request-count` backfill over an
                    // authored public dataset never masquerades as an explicit
                    // `--num-dataset-entries` (oracle `_entries_explicit`).
                    value.entries_explicit = entries_explicit;
                }
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set entries")
                }
            },
            DatasetOverlay::SyntheticInputLength(isl) => match dataset {
                Dataset::Synthetic(value) => {
                    if isl.mean.is_none()
                        && value.prompts.isl.mean.is_none()
                        && value.prompts.isl.value == Some(0.0)
                    {
                        // An absent `prompts.isl` lowers to the fixed zero, so
                        // a lone `--isl-stddev` would silently build a
                        // `{mean: 0, stddev}` that disables text. The oracle
                        // writes a mean-less `isl: {stddev}`, whose
                        // `NormalDistribution.mean` is required, and refuses it
                        // at validation (as it refuses the scalar `isl: 0`
                        // deep-merge edge); mirror the output-length refusal.
                        bail!(
                            "dataset[{index}]: an input-length stddev requires a mean; \
                             pass --isl or author prompts.isl.mean"
                        );
                    }
                    merge_length_overlay(&mut value.prompts.isl, isl)
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set input length"),
            },
            DatasetOverlay::PromptCorpus(corpus) => match dataset {
                Dataset::Synthetic(value) => value.prompts.corpus = corpus,
                Dataset::File(value) => {
                    value.prompts.get_or_insert_with(Default::default).corpus = corpus
                }
                Dataset::Public(value) => {
                    value.prompts.get_or_insert_with(Default::default).corpus = corpus
                }
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set a prompt corpus")
                }
            },
            DatasetOverlay::SystemPrompt(prompt) => match dataset {
                Dataset::Synthetic(value) => value.system_prompt = Some(prompt),
                Dataset::File(value) => value.system_prompt = Some(prompt),
                Dataset::Public(value) => value.system_prompt = Some(prompt),
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set a system prompt")
                }
            },
            DatasetOverlay::CacheBust(cache_bust) => {
                let Some(current) = dataset_cache_bust_mut(dataset) else {
                    bail!("dataset[{index}] is an agent task corpus; cannot set cache busting")
                };
                let preserve_media = current.as_ref().is_some_and(|current| current.media_uuids);
                *current = cache_bust.map(|mut overlay| {
                    overlay.media_uuids |= preserve_media;
                    overlay
                });
            }
            DatasetOverlay::CacheBustMediaUuids(enabled) => match dataset {
                Dataset::Synthetic(value) => {
                    value
                        .prompts
                        .cache_bust
                        .get_or_insert_with(Default::default)
                        .media_uuids = enabled;
                }
                Dataset::File(value) => {
                    value
                        .cache_bust
                        .get_or_insert_with(Default::default)
                        .media_uuids = enabled;
                }
                Dataset::Public(value) => {
                    value
                        .cache_bust
                        .get_or_insert_with(Default::default)
                        .media_uuids = enabled;
                }
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set cache busting")
                }
            },
            DatasetOverlay::SyntheticPromptBatchSize(batch_size) => match dataset {
                Dataset::Synthetic(value) => value.prompts.batch_size = batch_size,
                _ => bail!("dataset[{index}] is not synthetic; cannot set prompt batch size"),
            },
            DatasetOverlay::PromptBlockSize(block_size) => match dataset {
                // The document's synthetic `blockSize`/`prompts.blockSize`
                // lands on `prompts.block_size`; the CLI flag writes the same
                // field so the last layer wins.
                Dataset::Synthetic(value) => value.prompts.block_size = Some(block_size),
                // A file dataset carries the block size in its loader options
                // bag, where the document's `blockSize` lands
                // (`lower_dataset_item`'s file branch) and where the trace and
                // random-pool loaders read it.
                Dataset::File(value) => {
                    value
                        .options
                        .insert("block_size".to_owned(), serde_json::Value::from(block_size));
                }
                Dataset::Public(_) | Dataset::AgentTasks(_) => bail!(
                    "dataset[{index}]: --isl-block-size is only supported by synthetic, \
                     random_pool, or hash-id trace datasets"
                ),
            },
            DatasetOverlay::SyntheticSequenceDistribution(value) => match dataset {
                Dataset::Synthetic(synthetic) => {
                    synthetic.prompts.sequence_distribution = Some(
                        crate::resolve::options::canonical_options::dataset::sequence_distribution_entries(&value)?
                            .into_iter()
                            .map(|entry| entry.into_entry())
                            .collect::<Result<Vec<_>>>()?,
                    );
                }
                _ => bail!("dataset[{index}]: --seq-dist is only supported by a synthetic dataset"),
            },
            DatasetOverlay::SyntheticPrefixPrompts(prefixes) => match dataset {
                Dataset::Synthetic(value) => {
                    let current = value.prefix_prompts.get_or_insert_with(Default::default);
                    if prefixes.shared_system_length.is_some() {
                        current.shared_system_length = prefixes.shared_system_length;
                    }
                    if prefixes.user_context_length.is_some() {
                        current.user_context_length = prefixes.user_context_length;
                    }
                    if prefixes.length.is_some() {
                        current.length = prefixes.length;
                    }
                    if prefixes.pool_size.is_some() {
                        current.pool_size = prefixes.pool_size;
                    }
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set prefix prompts"),
            },
            DatasetOverlay::SyntheticRandomRangeRatio(ratio) => match dataset {
                Dataset::Synthetic(value) => value.prompts.random_range_ratio = Some(ratio),
                _ => bail!("dataset[{index}] is not synthetic; cannot set random range ratio"),
            },
            DatasetOverlay::SyntheticRandomCorpusStyle(style) => match dataset {
                Dataset::Synthetic(value) => value.prompts.random_corpus_style = style,
                _ => bail!("dataset[{index}] is not synthetic; cannot set random corpus style"),
            },
            DatasetOverlay::SyntheticPrefixReuseFraction(fraction) => match dataset {
                Dataset::Synthetic(value) => value.prompts.prefix_reuse_fraction = Some(fraction),
                _ => bail!("dataset[{index}] is not synthetic; cannot set prefix reuse fraction"),
            },
            DatasetOverlay::SyntheticPrefixReuseRatio(ratio) => match dataset {
                Dataset::Synthetic(value) => value.prompts.prefix_reuse_ratio = Some(ratio),
                _ => bail!("dataset[{index}] is not synthetic; cannot set prefix reuse ratio"),
            },
            DatasetOverlay::OutputLength(osl) => match dataset {
                Dataset::Synthetic(value) => match osl {
                    Some(overlay) => {
                        if value.prompts.osl.is_none() && overlay.mean.is_none() {
                            // Mirror the oracle: a stddev-only OSL dict selects
                            // `NormalDistribution`, whose `mean` is required, so
                            // the config fails validation (pinned ai-dynamo/aiperf @ 62510dc2b).
                            bail!(
                                "dataset[{index}]: an output-length stddev requires a mean; \
                                 pass --osl or author prompts.osl.mean"
                            );
                        }
                        merge_length_overlay(
                            value.prompts.osl.get_or_insert_with(osl_merge_base),
                            overlay,
                        );
                    }
                    None => value.prompts.osl = None,
                },
                Dataset::File(value) => match osl {
                    // The oracle's `_apply_file_osl` routes `--osl` onto file
                    // datasets only when the mean flag is set; a lone
                    // `--osl-stddev` is ignored there (pinned ai-dynamo/aiperf @ 62510dc2b).
                    Some(overlay) if overlay.mean.is_some() => {
                        merge_length_overlay(value.osl.get_or_insert_with(osl_merge_base), overlay)
                    }
                    Some(_) => {}
                    None => value.osl = None,
                },
                Dataset::Public(value) => match osl {
                    Some(overlay) if overlay.mean.is_some() => {
                        merge_length_overlay(value.osl.get_or_insert_with(osl_merge_base), overlay)
                    }
                    Some(_) => {}
                    None => value.osl = None,
                },
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] does not own an output-length distribution")
                }
            },
            DatasetOverlay::Sampling(sampling) => match dataset {
                Dataset::Synthetic(value) => value.sampling = sampling,
                Dataset::File(value) => value.sampling = sampling,
                Dataset::Public(value) => value.sampling = sampling,
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set sampling")
                }
            },
            DatasetOverlay::ContextMode(context_mode) => match dataset {
                Dataset::Synthetic(value) => value.context_mode = context_mode,
                Dataset::File(value) => value.context_mode = context_mode,
                Dataset::Public(value) => value.context_mode = context_mode,
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set a context mode")
                }
            },
            DatasetOverlay::SyntheticAudio(overlay) => match dataset {
                Dataset::Synthetic(value) => {
                    // A lone `--audio-length-stddev` against a dataset that
                    // authors no audio subtable is refused up front by
                    // `refuse_lone_media_stddev_without_an_authored_block`,
                    // which decides from the modality's whole overlay set
                    // rather than from whichever overlay lands first.
                    let audio = value.audio.get_or_insert_with(default_audio_spec);
                    match overlay {
                        AudioOverlay::BatchSize(v) => audio.batch_size = v,
                        AudioOverlay::Channels(v) => audio.channels = v,
                        AudioOverlay::Depths(v) => audio.depths = v,
                        AudioOverlay::Format(v) => audio.format = v,
                        AudioOverlay::Length { mean, stddev } => {
                            if mean.is_some() {
                                audio.length.mean = mean;
                            }
                            if stddev.is_some() {
                                audio.length.stddev = stddev;
                            }
                        }
                        AudioOverlay::SampleRates(v) => audio.sample_rates = v,
                    }
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set audio"),
            },
            DatasetOverlay::SyntheticVideo(overlay) => match dataset {
                Dataset::Synthetic(value) => {
                    let video = value.video.get_or_insert_with(default_video_spec);
                    match overlay {
                        VideoOverlay::BatchSize(v) => video.batch_size = v,
                        VideoOverlay::Width(v) => video.width = Some(v),
                        VideoOverlay::Height(v) => video.height = Some(v),
                        VideoOverlay::Duration(v) => video.duration = v,
                        VideoOverlay::Fps(v) => video.fps = v,
                        VideoOverlay::Format(v) => video.format = v,
                        VideoOverlay::Codec(v) => video.codec = v,
                        VideoOverlay::SynthType(v) => video.synth_type = v,
                        VideoOverlay::AudioChannels(v) => video.audio.channels = v,
                        VideoOverlay::AudioSampleRate(v) => video.audio.sample_rate = v,
                        VideoOverlay::AudioCodec(v) => video.audio.codec = Some(v),
                        VideoOverlay::AudioDepth(v) => video.audio.depth = v,
                    }
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set video"),
            },
            DatasetOverlay::SyntheticRankings(overlay) => match dataset {
                Dataset::Synthetic(value) => {
                    let rankings = value.rankings.get_or_insert_with(default_rankings);
                    merge_length_overlay(&mut rankings.passages, overlay.passages);
                    merge_length_overlay(&mut rankings.passage_tokens, overlay.passage_tokens);
                    merge_length_overlay(&mut rankings.query_tokens, overlay.query_tokens);
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set rankings"),
            },
            DatasetOverlay::SyntheticImage(overlay) => match dataset {
                Dataset::Synthetic(value) => {
                    // The image twin of the audio-length refusal, likewise
                    // decided up front over the modality's whole overlay set by
                    // `refuse_lone_media_stddev_without_an_authored_block`.
                    let image = value.images.get_or_insert_with(default_image_spec);
                    match overlay {
                        ImageOverlay::BatchSize(batch_size) => image.batch_size = batch_size,
                        ImageOverlay::Width { mean, stddev } => {
                            if mean.is_some() {
                                image.width.mean = mean;
                            }
                            if stddev.is_some() {
                                image.width.stddev = stddev;
                            }
                        }
                        ImageOverlay::Height { mean, stddev } => {
                            if mean.is_some() {
                                image.height.mean = mean;
                            }
                            if stddev.is_some() {
                                image.height.stddev = stddev;
                            }
                        }
                        ImageOverlay::Format(format) => image.format = format,
                        ImageOverlay::Source(source) => image.source = source,
                        ImageOverlay::SourceSampling(source_sampling) => {
                            image.source_sampling = source_sampling
                        }
                    }
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set images"),
            },
            DatasetOverlay::SyntheticTurnDelay { mean, stddev } => match dataset {
                Dataset::Synthetic(value) => {
                    let delay = value.turn_delay_ms.get_or_insert_with(|| Distribution {
                        mean: Some(0.0),
                        stddev: Some(0.0),
                        ..Distribution::default()
                    });
                    if mean.is_some() {
                        delay.mean = mean;
                    }
                    if stddev.is_some() {
                        delay.stddev = stddev;
                    }
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set turn delay"),
            },
            DatasetOverlay::SyntheticTurnDelayRatio(ratio) => match dataset {
                Dataset::Synthetic(value) => value.turn_delay_ratio = ratio,
                _ => bail!("dataset[{index}] is not synthetic; cannot set turn delay ratio"),
            },
            DatasetOverlay::SyntheticTurns { mean, stddev } => match dataset {
                Dataset::Synthetic(value) => {
                    let turns = value.turns.get_or_insert_with(|| Distribution {
                        mean: Some(1.0),
                        stddev: Some(0.0),
                        ..Distribution::default()
                    });
                    if mean.is_some() {
                        turns.mean = mean;
                    }
                    if stddev.is_some() {
                        turns.stddev = stddev;
                    }
                }
                _ => bail!("dataset[{index}] is not synthetic; cannot set turns"),
            },
            DatasetOverlay::InterTurnDelayCapSeconds(value) => match dataset {
                Dataset::File(dataset) => {
                    dataset
                        .options
                        .insert("inter_turn_delay_cap_seconds".to_owned(), value.into());
                }
                Dataset::Public(dataset) => {
                    dataset
                        .options
                        .insert("inter_turn_delay_cap_seconds".to_owned(), value.into());
                }
                Dataset::Synthetic(_) => {
                    bail!("dataset[{index}] is synthetic; cannot set inter-turn delay cap")
                }
                Dataset::AgentTasks(_) => {
                    bail!(
                        "dataset[{index}] is an agent task corpus; cannot set an inter-turn delay cap"
                    )
                }
            },
            DatasetOverlay::WekaNestedTimestampBasis(value) => match dataset {
                Dataset::File(dataset) => {
                    dataset.weka_nested_timestamp_basis = Some(value);
                }
                Dataset::Public(dataset) => {
                    dataset.weka_nested_timestamp_basis = Some(value);
                }
                Dataset::Synthetic(_) => {
                    bail!(
                        "dataset[{index}] is synthetic; cannot set the Weka nested timestamp basis"
                    )
                }
                Dataset::AgentTasks(_) => {
                    bail!(
                        "dataset[{index}] is an agent task corpus; cannot set the Weka nested timestamp basis"
                    )
                }
            },
            DatasetOverlay::FileOptions(overlay) => match dataset {
                Dataset::File(value) => {
                    if let Some(flag) = overlay.generated_agent_flag()
                        && value.format.as_deref() != Some("generated_agent")
                    {
                        bail!(
                            "{flag} applies only to a generated_agent dataset; dataset[{index}] \
                             has format {:?}",
                            value.format.as_deref().unwrap_or("<unset>")
                        )
                    }
                    apply_file_options_overlay(&mut value.options, overlay)
                }
                _ => match overlay.generated_agent_flag() {
                    Some(flag) => bail!(
                        "{flag} applies only to a generated_agent dataset; dataset[{index}] is \
                         not file-backed"
                    ),
                    None => bail!("dataset[{index}] is not file-backed; cannot set file options"),
                },
            },
            DatasetOverlay::PrefetchMediaUrls(enabled) => match dataset {
                Dataset::File(value) => value.prefetch_media_urls = enabled,
                Dataset::Public(value) => value.prefetch_media_urls = enabled,
                Dataset::Synthetic(_) => {
                    bail!("dataset[{index}] is synthetic; cannot prefetch media URLs")
                }
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set media URL prefetch")
                }
            },
            DatasetOverlay::EndConversationOnTruncation(enabled) => match dataset {
                Dataset::File(value) => value.end_conversation_on_truncation = Some(enabled),
                Dataset::Public(value) => value.end_conversation_on_truncation = Some(enabled),
                Dataset::Synthetic(value) => value.end_conversation_on_truncation = Some(enabled),
                Dataset::AgentTasks(_) => {
                    bail!(
                        "dataset[{index}] is an agent task corpus; cannot set \
                         end_conversation_on_truncation"
                    )
                }
            },
            DatasetOverlay::TraceSynthesis(overlay) => match dataset {
                Dataset::File(value) => {
                    apply_trace_synthesis_overlay(&mut value.synthesis, overlay)?
                }
                Dataset::Public(value) => {
                    apply_trace_synthesis_overlay(&mut value.synthesis, overlay)?
                }
                Dataset::Synthetic(_) => {
                    bail!("dataset[{index}] is synthetic; cannot set trace synthesis")
                }
                Dataset::AgentTasks(_) => {
                    bail!("dataset[{index}] is an agent task corpus; cannot set trace synthesis")
                }
            },
            DatasetOverlay::RecordedAgentGraph(overlay) => match dataset {
                Dataset::File(value) if value.format.as_deref() == Some("agent_recording") => {
                    let graph = value.graph.get_or_insert_with(Default::default);
                    match overlay {
                        RecordedAgentGraphOverlay::SourceFormat(value) => {
                            graph.source_format = value
                        }
                        RecordedAgentGraphOverlay::IncludeSubagents(value) => {
                            graph.include_subagents = Some(value)
                        }
                        RecordedAgentGraphOverlay::ReplayRoot(value) => {
                            graph.replay_root = Some(value)
                        }
                        RecordedAgentGraphOverlay::ExecuteTools(value) => {
                            graph.execute_tools = value
                        }
                        RecordedAgentGraphOverlay::ToolImage(value) => {
                            graph.tool_image = Some(value)
                        }
                        RecordedAgentGraphOverlay::PinchImage(value) => {
                            graph.pinch_image = Some(value)
                        }
                        RecordedAgentGraphOverlay::CommandTimeoutSeconds(value) => {
                            graph.command_timeout_seconds = Some(value)
                        }
                        RecordedAgentGraphOverlay::ContainerStopTimeoutSeconds(value) => {
                            graph.container_stop_timeout_seconds = value
                        }
                        RecordedAgentGraphOverlay::SessionCloseGraceSeconds(value) => {
                            graph.session_close_grace_seconds = value
                        }
                        RecordedAgentGraphOverlay::EmitWarmup(value) => graph.emit_warmup = value,
                        RecordedAgentGraphOverlay::Resume(value) => graph.resume = value,
                        RecordedAgentGraphOverlay::PlaybackOutput(value) => {
                            graph.playback_output = Some(value)
                        }
                        RecordedAgentGraphOverlay::AtifAggregatedSteps(value) => {
                            graph.atif_aggregated_steps = value
                        }
                    }
                }
                _ => bail!(
                    "dataset[{index}] is not an agent_recording file dataset; cannot set recorded-agent graph configuration"
                ),
            },
        }
    }
    // Project the resolved window before the finalization below fills each
    // block's defaults: a block created only to carry the window must bring
    // its own idle-gap answer (an explicit null) rather than the
    // authored-block default.
    // Project only an authored (or scenario-locked) window; the resolved
    // defaults alone never put a synthesis block on a dataset (and never
    // refuse an agent_recording dataset).
    if trajectory_window.0.is_some() || trajectory_window.1.is_some() {
        project_trajectory_window(
            &mut values,
            complete_trajectory_window(trajectory_window.0, trajectory_window.1),
        )?;
    }
    for dataset in &mut values {
        match dataset {
            Dataset::File(value) if value.synthesis.is_some() => {
                materialize_trace_synthesis_defaults(&mut value.synthesis)?;
            }
            Dataset::Public(value) if value.synthesis.is_some() => {
                materialize_trace_synthesis_defaults(&mut value.synthesis)?;
            }
            _ => {}
        }
    }
    // A random-range window needs an input mean of at least one and an
    // explicit output mean. Refuse a missing or sub-one ISL here rather than
    // letting the disabled-text fixed-zero fallback form a valid plan, and refuse
    // a missing OSL before any run starts, as the oracle's PromptConfig
    // model_validator does (pinned ai-dynamo/aiperf @ 62510dc2b).
    // The engine's dataset_build gate stays as the protocol-v2 backstop.
    for dataset in &values {
        if let Dataset::Synthetic(value) = dataset
            && value.prompts.random_range_ratio.is_some()
        {
            ensure!(
                value
                    .prompts
                    .isl
                    .value
                    .or(value.prompts.isl.mean)
                    .is_some_and(|expected| expected >= 1.0),
                "random_range_ratio requires an expected input length of at least 1 (prompts.isl)"
            );
            ensure!(
                value.prompts.osl.is_some(),
                "random_range_ratio requires an explicitly authored fixed OSL"
            );
        }
    }
    Ok(values)
}

/// Resolve the trajectory-start window to the concrete pair the wire carries:
/// an authored bound beats the scenario lock, which beats the documented
/// 0.25/0.75 defaults (`BasePhaseConfig.trajectory_start_*_ratio`). The
/// materializer owns this resolution; execution reads the resolved values.
fn complete_trajectory_window(min: Option<f64>, max: Option<f64>) -> (Option<f64>, Option<f64>) {
    (
        Some(min.unwrap_or(DEFAULT_TRAJECTORY_START_MIN_RATIO)),
        Some(max.unwrap_or(DEFAULT_TRAJECTORY_START_MAX_RATIO)),
    )
}

/// Project the resolved trajectory-start window onto every dataset whose
/// replay reads one. Only the recorded-trace graph compilers consume
/// `synthesis.trajectory_start_*` (`graph_input::prepare_recorded_file` /
/// `prepare_recorded_public`); synthetic generation has no recorded span, and
/// the recorded-agent replay rejects a `synthesis` block outright, so an
/// authored window meeting an `agent_recording` dataset is refused by naming
/// the flags that carry it.
///
/// Moving the window must not introduce an idle cap. The default is uncapped;
/// the null marker keeps that explicit in generated plans and an authored
/// cap remains a profiling runtime watchdog for WEKA.
fn project_trajectory_window(
    datasets: &mut [Dataset],
    trajectory_window: (Option<f64>, Option<f64>),
) -> Result<()> {
    let (Some(min), Some(max)) = (trajectory_window.0, trajectory_window.1) else {
        return Ok(());
    };
    for (index, dataset) in datasets.iter_mut().enumerate() {
        let synthesis = match dataset {
            Dataset::File(file) => {
                ensure!(
                    file.format.as_deref() != Some("agent_recording"),
                    "--trajectory-start-min-ratio/--trajectory-start-max-ratio do not apply to \
                     agent_recording dataset {index}: the recorded-agent replay never reads a \
                     trajectory-start window"
                );
                &mut file.synthesis
            }
            Dataset::Public(public) => {
                ensure!(
                    public.format != "agent_recording",
                    "--trajectory-start-min-ratio/--trajectory-start-max-ratio do not apply to \
                     agent_recording dataset {index}: the recorded-agent replay never reads a \
                     trajectory-start window"
                );
                &mut public.synthesis
            }
            Dataset::Synthetic(_) | Dataset::AgentTasks(_) => continue,
        };
        let fields = synthesis
            .get_or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
            .as_object_mut()
            .context("file dataset synthesis must be an object")?;
        fields.insert(
            "trajectory_start_min_ratio".to_owned(),
            serde_json::Value::from(min),
        );
        fields.insert(
            "trajectory_start_max_ratio".to_owned(),
            serde_json::Value::from(max),
        );
        fields
            .entry("idle_gap_cap_seconds".to_owned())
            .or_insert(serde_json::Value::Null);
    }
    Ok(())
}

/// The plan-layer rankings defaults in fixed form, mirroring the oracle's
/// `RankingsConfig` (ai-dynamo/aiperf @ 62510dc2b) per-sub-distribution
/// `FixedDistribution(value=...)`
/// defaults and the engine's
/// `SyntheticRankingsConfig::default`
/// (`aiperf_workloads::dataset::synthesis::generator`). Fixed form, so a lone
/// mean/stddev overlay rewrites `value` to `mean` through
/// `merge_length_overlay` exactly as it does on a carried distribution.
/// Divergence in extent: the oracle's deep-merge takes its replace arm on this edge
/// — the sparse
/// `{stddev: ...}` override dict replaces the fixed-form default whole and
/// validation fails `passages.normal.mean — Field required`
/// (`NormalDistribution.mean` has no default) — while the native plan
/// layer deliberately accepts-and-preserves via these seeded defaults.
fn default_rankings() -> Rankings {
    Rankings {
        passages: Distribution {
            value: Some(10.0),
            ..Distribution::default()
        },
        passage_tokens: Distribution {
            value: Some(128.0),
            ..Distribution::default()
        },
        query_tokens: Distribution {
            value: Some(32.0),
            ..Distribution::default()
        },
    }
}

/// The Python oracle's `ImageConfig` defaults (62510dc2b), applied only when a CLI image overlay
/// lands on a dataset that authored **no** image subtable at all (the overlay's
/// `get_or_insert_with`). `batch_size` stays 1 because the oracle's override
/// path materializes the implicit batch of 1 for a media overlay with no
/// authored `batchSize` (`apply_implicit_media_batch_override`) — the same implicit
/// batch `push_implicit_media_batch_overlays` materializes when the subtable
/// *does* exist but carries no batch size. Each dimension keeps the model
/// default `FixedDistribution(512)` rather than collapsing to a
/// zero-pixel size that would disable images, and `format` keeps the model
/// default `jpeg`.
fn default_image_spec() -> ImageSpec {
    ImageSpec {
        batch_size: 1,
        format: "jpeg".to_owned(),
        height: crate::resolve::options::canonical_options::dataset::default_image_dimension(),
        width: crate::resolve::options::canonical_options::dataset::default_image_dimension(),
        source: "noise".to_owned(),
        source_sampling: "random-with-replacement".to_owned(),
    }
}

/// The oracle's `AudioConfig` defaults, applied only when a CLI audio overlay
/// lands on a dataset that authored **no** audio subtable at all. `batch_size`
/// stays 1 for the same implicit-batch reason as [`default_image_spec`], and
/// `length` keeps the model default `FixedDistribution(10.0)` seconds
/// rather than collapsing to a
/// zero-second clip that would disable audio.
fn default_audio_spec() -> AudioSpec {
    AudioSpec {
        batch_size: 1,
        channels: 1,
        depths: vec![16],
        format: "wav".to_owned(),
        length: crate::resolve::options::canonical_options::dataset::default_audio_length(),
        sample_rates: vec![16.0],
    }
}

/// The oracle's `VideoConfig` defaults, applied only when a CLI video overlay
/// lands on a dataset that authored **no** video subtable at all. `batch_size`
/// stays 1 for the same implicit-batch reason as [`default_image_spec`], and
/// `duration` keeps the model default 1.0 s
/// rather than the retired 5.0 s
/// CLI-level default.
fn default_video_spec() -> VideoSpec {
    VideoSpec {
        audio: aiperf_core::config::model::dataset::VideoAudio {
            channels: 0,
            codec: None,
            depth: 16,
            sample_rate: 44.1,
        },
        batch_size: 1,
        codec: "libvpx-vp9".to_owned(),
        duration: 1.0,
        format: "webm".to_owned(),
        fps: 4,
        synth_type: "moving_shapes".to_owned(),
        width: None,
        height: None,
    }
}

fn apply_file_options_overlay(
    options: &mut serde_json::Map<String, serde_json::Value>,
    overlay: FileOptionsOverlay,
) {
    let (key, value) = match overlay {
        FileOptionsOverlay::UuidAndStrip => ("uuid_and_strip", true.into()),
        FileOptionsOverlay::TextBatchSize(value) => ("text_batch_size", value.into()),
        FileOptionsOverlay::ImageBatchSize(value) => ("image_batch_size", value.into()),
        FileOptionsOverlay::AudioBatchSize(value) => ("audio_batch_size", value.into()),
        FileOptionsOverlay::VideoBatchSize(value) => ("video_batch_size", value.into()),
        FileOptionsOverlay::TraceSessionSampleRatio(value) => {
            ("trace_session_sample_ratio", value.into())
        }
        FileOptionsOverlay::MaxIdleGapCapSeconds(value) => {
            ("max_idle_gap_cap_seconds", value.into())
        }
        FileOptionsOverlay::ReplaySpeedup(value) => ("replay_speedup", value.into()),
        FileOptionsOverlay::OpenLoopReplay(value) => ("open_loop_replay", value.into()),
        FileOptionsOverlay::OpenLoopStrict(value) => ("open_loop_strict", value.into()),
        FileOptionsOverlay::OmitKvHints(value) => ("omit_kv_hints", value.into()),
        FileOptionsOverlay::ForceMinTokens(value) => ("force_min_tokens", value.into()),
        FileOptionsOverlay::HarnessHeaders(value) => ("harness_headers", value.into()),
        FileOptionsOverlay::DynamoSessionFinal(value) => ("dynamo_session_final", value.into()),
        FileOptionsOverlay::ArrivalRateScale(value) => ("arrival_rate_scale", value.into()),
        FileOptionsOverlay::PlanFidelityGate(value) => ("plan_fidelity_gate", value.into()),
        FileOptionsOverlay::Salt(value) => ("salt", value.into()),
        FileOptionsOverlay::ExecutionNonce(value) => ("execution_nonce", value.into()),
    };
    options.insert(key.to_owned(), value);
}

fn apply_trace_synthesis_overlay(
    synthesis: &mut Option<serde_json::Value>,
    overlay: TraceSynthesisOverlay,
) -> Result<()> {
    if synthesis.is_none() {
        *synthesis = Some(serde_json::Value::Object(serde_json::Map::new()));
    }
    let Some(serde_json::Value::Object(fields)) = synthesis.as_mut() else {
        bail!("file dataset synthesis must be an object")
    };
    match overlay {
        TraceSynthesisOverlay::SpeedupRatio(value) => {
            fields.insert("speedup_ratio".to_owned(), serde_json::Value::from(value));
        }
        TraceSynthesisOverlay::PrefixLenMultiplier(value) => {
            fields.insert(
                "prefix_len_multiplier".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::PrefixRootMultiplier(value) => {
            fields.insert(
                "prefix_root_multiplier".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::PromptLenMultiplier(value) => {
            fields.insert(
                "prompt_len_multiplier".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::OutputLenMultiplier(value) => {
            fields.insert(
                "output_len_multiplier".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::MaxIsl(value) => {
            fields.insert("max_isl".to_owned(), serde_json::Value::from(value));
        }
        TraceSynthesisOverlay::MaxOsl(value) => {
            fields.insert("max_osl".to_owned(), serde_json::Value::from(value));
        }
        TraceSynthesisOverlay::MaxContextLength(value) => {
            fields.insert(
                "max_context_length".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::IdleGapCapSeconds(value) => {
            fields.insert(
                "idle_gap_cap_seconds".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::AllowDatasetWrap(value) => {
            fields.insert(
                "allow_dataset_wrap".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::UseThinkTimeOnly(value) => {
            fields.insert(
                "use_think_time_only".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::TStarRandomSeed(value) => {
            fields.insert(
                "t_star_random_seed".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::DatasetSamplingStrategy(value) => {
            fields.insert(
                "dataset_sampling_strategy".to_owned(),
                serde_json::Value::from(value),
            );
        }
        TraceSynthesisOverlay::CacheBustTarget(value) => {
            fields.insert("cache_bust_target".to_owned(), serde_json::to_value(value)?);
        }
    }
    materialize_trace_synthesis_defaults(synthesis)
}

/// Complete the required serializable trace-synthesis fields at the one
/// canonical materialization boundary, regardless of whether YAML or a CLI
/// operation authored the object.
fn materialize_trace_synthesis_defaults(synthesis: &mut Option<serde_json::Value>) -> Result<()> {
    let Some(serde_json::Value::Object(fields)) = synthesis.as_mut() else {
        bail!("file dataset synthesis must be an object")
    };
    for (key, value) in [
        ("speedup_ratio", serde_json::Value::from(1.0)),
        ("prefix_len_multiplier", serde_json::Value::from(1.0)),
        ("prefix_root_multiplier", serde_json::Value::from(1_u64)),
        ("prompt_len_multiplier", serde_json::Value::from(1.0)),
        ("output_len_multiplier", serde_json::Value::from(1.0)),
        ("trajectory_start_min_ratio", serde_json::Value::from(0.0)),
        ("trajectory_start_max_ratio", serde_json::Value::from(0.0)),
        ("t_star_random_seed", serde_json::Value::from(0_u64)),
    ] {
        fields.entry(key.to_owned()).or_insert(value);
    }
    Ok(())
}

fn resolve_dataset_selector(selector: &DatasetSelector, len: usize) -> Result<usize> {
    match selector {
        DatasetSelector::Only if len == 1 => Ok(0),
        DatasetSelector::Only => {
            bail!("dataset overlay is ambiguous across {len} nodes; select a dataset explicitly")
        }
        #[cfg(test)]
        DatasetSelector::Index(index) if *index < len => Ok(*index),
        #[cfg(test)]
        DatasetSelector::Index(index) => {
            bail!("dataset selector index {index} is out of range for {len} nodes")
        }
    }
}

fn materialize_phases(
    authored: PartialPhases,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
    scenario: Option<&crate::agentx::scenario::ScenarioSpec>,
    provenance: Option<&mut BTreeSet<String>>,
    finite_replay: bool,
) -> Result<Vec<Phase>> {
    let config_authored = authored.config.is_some();
    let mut values = authored.config.unwrap_or_else(|| vec![default_phase()]);
    if finite_replay && !config_authored {
        // A CLI-only finite run has no authored cutoff: clear the implied
        // default request count so the documented `--finite-replay` path
        // works. An explicit `--request-count` overlay is applied below and
        // still fails closed with finite replay at the engine entry.
        for phase in &mut values {
            if phase.common.kind != Some(PhaseRole::Warmup) {
                phase.common.requests = None;
            }
        }
    }
    let cli_overlays = crate::resolve::options::canonical_options::phase::lower_cli_phases(
        &mut values,
        config_authored,
        &authored.cli,
        provenance,
    )?;
    if authored.remove_warmup {
        retire_warmup(&mut values);
    }
    for selected in cli_overlays.into_iter().chain(authored.overlays) {
        let index = resolve_phase_selector(&selected.selector, &values)?;
        let phase = values
            .get_mut(index)
            .ok_or_else(|| anyhow!("phase selector index {index} is out of range"))?;
        match selected.overlay {
            PhaseOverlay::Kind(authored) => apply_detected_field(
                &mut phase.kind,
                authored,
                config_authored,
                DetectionTarget::PhaseKind { index },
                detector,
                evidence,
                |value| match value {
                    DetectedValue::PhaseKind(value) => Some(value),
                    _ => None,
                },
            )?,
            PhaseOverlay::Concurrency(concurrency) => match &mut phase.kind {
                PhaseKind::Concurrency { concurrency: value } => *value = concurrency,
                PhaseKind::Poisson {
                    concurrency: value, ..
                }
                | PhaseKind::Gamma {
                    concurrency: value, ..
                }
                | PhaseKind::NeymanScott {
                    concurrency: value, ..
                }
                | PhaseKind::BartlettLewis {
                    concurrency: value, ..
                }
                | PhaseKind::Cox {
                    concurrency: value, ..
                }
                | PhaseKind::Constant {
                    concurrency: value, ..
                }
                | PhaseKind::UserCentric {
                    concurrency: value, ..
                }
                | PhaseKind::FixedSchedule {
                    concurrency: value, ..
                } => *value = Some(concurrency),
                // `source_paced` takes an optional stream-count override; the
                // adapter applies it to the resolved profile's streams load and
                // refuses it for an arrival schedule.
                PhaseKind::SourcePaced { concurrency: value } => *value = Some(concurrency),
            },
            PhaseOverlay::Requests(requests) => phase.common.requests = requests,
            PhaseOverlay::Sessions(sessions) => phase.common.sessions = sessions,
            PhaseOverlay::FullPassSessions => {
                phase.common.requests = None;
                phase.common.sessions = Some(PhaseSessions::All);
            }
            PhaseOverlay::Duration(duration) => phase.common.duration = duration,
            PhaseOverlay::PrefillConcurrency(value) => phase.common.prefill_concurrency = value,
            PhaseOverlay::GracePeriod(grace_period) => phase.common.grace_period = grace_period,
            PhaseOverlay::Cancellation(cancellation) => phase.common.cancellation = cancellation,
            PhaseOverlay::ConcurrencyRamp(ramp) => phase.common.concurrency_ramp = ramp,
            PhaseOverlay::PrefillRamp(ramp) => phase.common.prefill_ramp = ramp,
            PhaseOverlay::RateRamp(ramp) => phase.common.rate_ramp = ramp,
            PhaseOverlay::RateSeries(series) => phase.common.rate_series = series,
            PhaseOverlay::Smoothness(smoothness) => match &mut phase.kind {
                PhaseKind::Gamma {
                    smoothness: value, ..
                } => *value = Some(smoothness),
                _ => bail!("phase[{index}] is not gamma; cannot set smoothness"),
            },
            PhaseOverlay::ArrivalParameters(parameters) => parameters.apply(&mut phase.kind)?,
            PhaseOverlay::Rate(rate) => apply_phase_rate(phase, index, rate)?,
            PhaseOverlay::AdaptiveRate(rate) => {
                ensure!(
                    phase.common.rate_series.is_none(),
                    "phase[{index}] defines rate_series; cannot apply a sampled scalar rate"
                );
                apply_phase_rate(phase, index, rate)?;
            }
            PhaseOverlay::UserCount(users) => match &mut phase.kind {
                PhaseKind::UserCentric { users: value, .. } => *value = users,
                _ => bail!("phase[{index}] is not user_centric; cannot set users"),
            },
            PhaseOverlay::RateScheduling {
                rate,
                pattern,
                concurrency,
                parameters: authored_parameters,
            } => {
                // An authored scalar warmup rate supersedes its configured
                // envelope, just as --request-rate does for profiling.
                phase.common.rate_series = None;
                if pattern.is_none() {
                    ensure!(
                        !matches!(phase.kind, PhaseKind::Concurrency { .. }),
                        "--warmup-request-rate has no effect: the warmup phase is type: concurrency, which has no rate field. Pass --warmup-arrival-pattern too to switch it to a rate-controlled phase, or drop --warmup-request-rate."
                    );
                    match &mut phase.kind {
                        PhaseKind::Poisson {
                            rate: value,
                            concurrency: cap,
                        }
                        | PhaseKind::Constant {
                            rate: value,
                            concurrency: cap,
                        } => {
                            *value = rate;
                            if concurrency.is_some() {
                                *cap = concurrency;
                            }
                            continue;
                        }
                        PhaseKind::Gamma {
                            rate: value,
                            concurrency: cap,
                            ..
                        }
                        | PhaseKind::NeymanScott {
                            rate: value,
                            concurrency: cap,
                            ..
                        }
                        | PhaseKind::BartlettLewis {
                            rate: value,
                            concurrency: cap,
                            ..
                        }
                        | PhaseKind::Cox {
                            rate: value,
                            concurrency: cap,
                            ..
                        } => {
                            *value = rate;
                            if concurrency.is_some() {
                                *cap = concurrency;
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                let inherited_concurrency = match &phase.kind {
                    PhaseKind::Concurrency { concurrency } => Some(*concurrency),
                    PhaseKind::Poisson { concurrency, .. }
                    | PhaseKind::Gamma { concurrency, .. }
                    | PhaseKind::NeymanScott { concurrency, .. }
                    | PhaseKind::BartlettLewis { concurrency, .. }
                    | PhaseKind::Cox { concurrency, .. }
                    | PhaseKind::Constant { concurrency, .. } => *concurrency,
                    PhaseKind::UserCentric { .. }
                    | PhaseKind::FixedSchedule { .. }
                    | PhaseKind::SourcePaced { .. } => {
                        bail!("phase[{index}] cannot be promoted to arrival-pattern scheduling")
                    }
                };
                let concurrency = concurrency.or(inherited_concurrency);
                let smoothness = match &phase.kind {
                    PhaseKind::Gamma { smoothness, .. } => *smoothness,
                    _ => None,
                };
                let pattern = pattern.as_deref().unwrap_or("poisson");
                // RateScheduling is emitted only for configured warmup overlays;
                // unlike profiling transitions it preserves authored shape.
                ensure!(
                    smoothness.is_none() || pattern == "gamma",
                    "phase[{index}] --warmup-arrival-pattern cannot retain configured smoothness outside gamma; use gamma or remove the phase smoothness field"
                );
                use crate::resolve::options::canonical_options::phase::{
                    ArrivalParameters, arrival_kind,
                };
                let parameters = ArrivalParameters::inherited(&phase.kind, pattern, true)
                    .overridden_by(authored_parameters);
                phase.kind = arrival_kind(pattern, rate, concurrency, smoothness, parameters)?;
            }
            PhaseOverlay::ArrivalPattern {
                pattern,
                smoothness,
                parameters: authored_parameters,
            } => {
                let (rate, concurrency) = match &phase.kind {
                    PhaseKind::Poisson { rate, concurrency }
                    | PhaseKind::Gamma {
                        rate, concurrency, ..
                    }
                    | PhaseKind::Constant { rate, concurrency }
                    | PhaseKind::NeymanScott {
                        rate, concurrency, ..
                    }
                    | PhaseKind::BartlettLewis {
                        rate, concurrency, ..
                    }
                    | PhaseKind::Cox {
                        rate, concurrency, ..
                    } => (*rate, *concurrency),
                    PhaseKind::Concurrency { .. }
                    | PhaseKind::UserCentric { .. }
                    | PhaseKind::FixedSchedule { .. }
                    | PhaseKind::SourcePaced { .. } => {
                        bail!("phase[{index}] is not arrival-pattern rate-controlled")
                    }
                };
                // Warmup overlays merge authored fields before validating the
                // discriminator; profiling transitions deliberately prune them.
                let smoothness = smoothness.or(match &phase.kind {
                    PhaseKind::Gamma { smoothness, .. } => *smoothness,
                    _ => None,
                });
                ensure!(
                    phase.common.kind != Some(PhaseRole::Warmup)
                        || smoothness.is_none()
                        || pattern == "gamma",
                    "phase[{index}] --warmup-arrival-pattern cannot retain configured smoothness outside gamma; use gamma or remove the phase smoothness field"
                );
                use crate::resolve::options::canonical_options::phase::{
                    ArrivalParameters, arrival_kind,
                };
                let parameters = ArrivalParameters::inherited(
                    &phase.kind,
                    &pattern,
                    phase.common.kind == Some(PhaseRole::Warmup),
                )
                .overridden_by(authored_parameters);
                phase.kind = arrival_kind(&pattern, rate, concurrency, smoothness, parameters)?;
            }
            PhaseOverlay::FailedRequestThreshold(value) => {
                phase.common.failed_request_threshold = value
            }
            PhaseOverlay::AgenticCacheWarmupDuration(value) => {
                phase.common.agentic_cache_warmup_duration = value
            }
            PhaseOverlay::WarmupRequestsPerLane(value) => {
                phase.common.warmup_requests_per_lane = value
            }
            PhaseOverlay::AgenticWarmupGracePeriod(value) => {
                phase.common.agentic_warmup_grace_period = value
            }
        }
    }
    if let Some(spec) = scenario {
        for phase in &mut values {
            // Oracle parity: the canonical-name match is
            // exact and case-sensitive, so a case-variant name with no kind
            // stays kindless and inherits nothing; the runtime scenario-lock
            // validator then refuses such a phase if it would run as
            // profiling.
            if !matches!(
                infer_phase_role(&phase.common.name, phase.common.kind),
                Some(PhaseRole::Profiling)
            ) {
                continue;
            }
            phase
                .common
                .timing_mode
                .get_or_insert_with(|| spec.timing_mode.clone());
            if let Some(seconds) = spec.default_benchmark_duration_seconds
                && phase.common.duration.is_none()
            {
                phase.common.duration = Some(seconds as f64);
                phase.common.grace_period.get_or_insert(30.0);
            }
        }
    }
    Ok(values)
}

fn apply_phase_rate(phase: &mut Phase, index: usize, rate: f64) -> Result<()> {
    match &mut phase.kind {
        PhaseKind::Poisson { rate: value, .. }
        | PhaseKind::Gamma { rate: value, .. }
        | PhaseKind::NeymanScott { rate: value, .. }
        | PhaseKind::BartlettLewis { rate: value, .. }
        | PhaseKind::Cox { rate: value, .. }
        | PhaseKind::Constant { rate: value, .. }
        | PhaseKind::UserCentric { rate: value, .. } => *value = rate,
        PhaseKind::Concurrency { .. }
        | PhaseKind::FixedSchedule { .. }
        | PhaseKind::SourcePaced { .. } => {
            bail!("phase[{index}] is not rate-controlled; cannot set request rate")
        }
    }
    Ok(())
}

fn resolve_phase_selector(selector: &PhaseSelector, phases: &[Phase]) -> Result<usize> {
    let matches: Vec<_> = phases
        .iter()
        .enumerate()
        .filter_map(|(index, phase)| match selector {
            #[cfg(test)]
            PhaseSelector::Name(name) => (phase.common.name == *name).then_some(index),
            PhaseSelector::Role(role) => {
                (phase.common.kind.as_ref() == Some(role)).then_some(index)
            }
        })
        .collect();
    match matches.as_slice() {
        [index] => Ok(*index),
        [] => bail!("phase selector {selector:?} matched no phase"),
        _ => bail!(
            "phase selector {selector:?} is ambiguous across {} nodes",
            matches.len()
        ),
    }
}

/// Mint a fresh run identity in the oracle's format (`uuid4().hex[:12]`): 12
/// lowercase hex digits, here six bytes read straight from the OS CSPRNG. It
/// is written verbatim to `profile_export_aiperf.json` and the server-metrics
/// exports, so its shape is an artifact contract.
///
/// This is the run's per-invocation incarnation, fresh by design rather than
/// derived: the MLflow run-reuse guard, the cache-bust markers, the
/// disposition-ledger binding and the identities derived from it (such as the
/// generated-agent execution nonce and the local sweep live id) all depend on
/// two invocations of one configuration never sharing it. It is minted during
/// resolution, before any effect, and an unavailable OS CSPRNG fails the
/// resolution instead of falling back to a weaker source.
fn generate_benchmark_id() -> Result<String> {
    aiperf_core::rng::os_entropy::hex::<6>().context("mint the run's per-invocation benchmark_id")
}

/// Merge populated CLI profiler members over their YAML counterparts without
/// clearing unauthored paths or timeouts. Whole lists and objects, including an
/// explicit empty start object, replace rather than merge their contents.
fn merge_profiler(endpoint: &mut Endpoint, profiler: ServerProfilerConfig) {
    let target = endpoint
        .server_profiler
        .get_or_insert_with(Default::default);
    if profiler.urls.is_some() {
        target.urls = profiler.urls;
    }
    if profiler.start_body.is_some() {
        target.start_body = profiler.start_body;
    }
    if profiler.timeout_seconds.is_some() {
        target.timeout_seconds = profiler.timeout_seconds;
    }
    if profiler.start_path.is_some() {
        target.start_path = profiler.start_path;
    }
    if profiler.stop_path.is_some() {
        target.stop_path = profiler.stop_path;
    }
}

fn resolve_non_auto<T>(
    authored: AuthoredValue<T>,
    default: impl FnOnce() -> T,
    field: &'static str,
) -> Result<T> {
    try_resolve_non_auto(authored, || Ok(default()), field)
}

/// [`resolve_non_auto`] for a default that can fail.
fn try_resolve_non_auto<T>(
    authored: AuthoredValue<T>,
    default: impl FnOnce() -> Result<T>,
    field: &'static str,
) -> Result<T> {
    match authored {
        AuthoredValue::Explicit(value) => Ok(value),
        AuthoredValue::Absent => default(),
        AuthoredValue::Auto => bail!("{field} does not support automatic detection"),
    }
}

fn apply_non_auto<T>(
    field: &mut T,
    authored: AuthoredValue<T>,
    _base_explicit: bool,
    path: &'static str,
) -> Result<()> {
    match authored {
        AuthoredValue::Explicit(value) => *field = value,
        AuthoredValue::Absent => {}
        AuthoredValue::Auto => bail!("{path} does not support automatic detection"),
    }
    Ok(())
}

/// Apply one auto-capable operation: `Explicit` replaces, `Auto` detects
/// unless the field is already explicit (an earlier layer, or a base the
/// owner treats as explicit, authored it), and `Absent` keeps the field.
fn apply_detected_field<T>(
    field: &mut T,
    authored: AuthoredValue<T>,
    already_explicit: bool,
    target: DetectionTarget,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
    extract: impl FnOnce(DetectedValue) -> Option<T>,
) -> Result<()> {
    match authored {
        AuthoredValue::Absent => {}
        AuthoredValue::Explicit(value) => *field = value,
        AuthoredValue::Auto if already_explicit => {}
        AuthoredValue::Auto => *field = detect_value(target, detector, evidence, extract)?,
    }
    Ok(())
}

fn detect_value<T>(
    target: DetectionTarget,
    detector: &mut impl CanonicalDetector,
    evidence: &mut Vec<DetectionEvidence>,
    extract: impl FnOnce(DetectedValue) -> Option<T>,
) -> Result<T> {
    let result = detector
        .detect(&target)
        .with_context(|| format!("detect {target:?}"))?;
    let value = extract(result.value)
        .ok_or_else(|| anyhow!("detector returned the wrong value type for {target:?}"))?;
    evidence.push(DetectionEvidence {
        target,
        detail: result.detail,
    });
    Ok(value)
}

pub(crate) fn default_models() -> Models {
    Models {
        strategy: ModelStrategy::default(),
        items: vec![ModelItem {
            name: "mock-model".to_owned(),
            weight: None,
            ..Default::default()
        }],
    }
}

pub fn default_endpoint() -> Endpoint {
    Endpoint {
        urls: vec!["http://127.0.0.1:8000".to_owned()],
        url_strategy: crate::resolve::options::canonical_options::endpoint::default_url_strategy(),
        endpoint_type: EndpointType("chat".to_owned()),
        streaming: crate::resolve::options::canonical_options::endpoint::default_streaming(),
        allow_empty_content: crate::resolve::options::canonical_options::endpoint::default_allow_empty_content(),
        use_legacy_max_tokens: crate::resolve::options::canonical_options::endpoint::default_use_legacy_max_tokens(),
        use_server_token_count: crate::resolve::options::canonical_options::endpoint::default_use_server_token_count(
        ),
        per_chunk_usage: crate::resolve::options::canonical_options::endpoint::default_per_chunk_usage(),
        timeout_seconds: crate::resolve::options::canonical_options::endpoint::default_timeout_seconds(),
        read_idle_timeout: crate::resolve::options::canonical_options::endpoint::default_read_idle_timeout(),
        connection_reuse: crate::resolve::options::canonical_options::endpoint::default_connection_reuse(),
        ssl_verify: crate::resolve::options::canonical_options::endpoint::default_ssl_verify(),
        ssl_ca_bundle_path: crate::resolve::options::canonical_options::endpoint::default_ssl_ca_bundle_path(),
        ssl_client_cert_path: crate::resolve::options::canonical_options::endpoint::default_ssl_client_cert_path(),
        ssl_client_key_path: crate::resolve::options::canonical_options::endpoint::default_ssl_client_key_path(),
        uds_path: crate::resolve::options::canonical_options::endpoint::default_uds_path(),
        connection_limit: crate::resolve::options::canonical_options::endpoint::default_connection_limit(),
        keepalive_timeout: crate::resolve::options::canonical_options::endpoint::default_keepalive_timeout(),
        http_environment_defaults: None,
        max_connect_retries: crate::resolve::options::canonical_options::endpoint::default_max_connect_retries(),
        connect_retry_backoff_seconds:
            crate::resolve::options::canonical_options::endpoint::default_connect_retry_backoff_seconds(),
        max_response_body_bytes:
            crate::resolve::options::canonical_options::endpoint::default_max_response_body_bytes(),
        download_video_content: crate::resolve::options::canonical_options::endpoint::default_download_video_content(
        ),
        polling_interval_seconds:
            crate::resolve::options::canonical_options::endpoint::default_polling_interval_seconds(),
        extra: serde_json::Map::new(),
        headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        http2: crate::resolve::options::canonical_options::endpoint::default_http2(),
        wait_for_model_timeout: crate::resolve::options::canonical_options::endpoint::default_wait_for_model_timeout(
        ),
        wait_for_model_interval:
            crate::resolve::options::canonical_options::endpoint::default_wait_for_model_interval(),
        wait_for_model_mode: crate::resolve::options::canonical_options::endpoint::default_wait_for_model_mode(),
        readiness_path: crate::resolve::options::canonical_options::endpoint::default_readiness_path(),
        path: crate::resolve::options::canonical_options::endpoint::default_path(),
        api_key: crate::resolve::options::canonical_options::endpoint::default_api_key(),
        auth_type: crate::resolve::options::canonical_options::endpoint::default_auth_type(),
        aws_region: crate::resolve::options::canonical_options::endpoint::default_aws_region(),
        aws_profile: crate::resolve::options::canonical_options::endpoint::default_aws_profile(),
        aws_service: crate::resolve::options::canonical_options::endpoint::default_aws_service(),
        sagemaker: None,
        session_header: crate::resolve::options::canonical_options::endpoint::default_session_header(),
        uuid_and_strip: crate::resolve::options::canonical_options::endpoint::default_uuid_and_strip(),
        request_content_type: crate::resolve::options::canonical_options::endpoint::default_request_content_type(),
        template: None,
        response_field: None,
        reset_kv_cache: None,
        server_profiler: None,
        proxy: crate::resolve::options::canonical_options::endpoint::default_proxy(),
        proxy_from_env: crate::resolve::options::canonical_options::endpoint::default_proxy_from_env(),
    }
}

/// The canonical default metrics policy: every metrics option's declared
/// canonical default (all absent today, so this equals `Metrics::default()`),
/// composed through the named default functions so an omitted option
/// materializes exactly what its declaration owns — the same pattern
/// [`default_endpoint`] follows.
pub(crate) fn default_metrics() -> Metrics {
    Metrics {
        sketch: crate::resolve::options::canonical_options::metrics::default_sketch(),
        usage_diff_threshold_pct:
            crate::resolve::options::canonical_options::metrics::default_usage_diff_threshold_pct(),
        osl_mismatch_threshold_pct:
            crate::resolve::options::canonical_options::metrics::default_osl_mismatch_threshold_pct(
            ),
        osl_mismatch_max_tokens:
            crate::resolve::options::canonical_options::metrics::default_osl_mismatch_max_tokens(),
        slice_duration_seconds:
            crate::resolve::options::canonical_options::metrics::default_slice_duration_seconds(),
        ..Metrics::default()
    }
}

pub(crate) fn default_tokenizer() -> Tokenizer {
    Tokenizer {
        name: Some("builtin".to_owned()),
        revision: "main".to_owned(),
        trust_remote_code: false,
        apply_chat_template: false,
        server_url: None,
        per_model: Default::default(),
    }
}

/// The canonical default artifacts policy: the artifacts option's declared
/// canonical default (absent → `false`), composed through the named default
/// function so an omitted option materializes exactly what its declaration
/// owns — the same pattern [`default_metrics`] and [`default_endpoint`]
/// follow.
pub fn default_artifacts() -> Artifacts {
    Artifacts {
        trace: false,
        inputs_path: "inputs.json".to_owned(),
        records_path: Some("profile_export.jsonl".to_owned()),
        plot_required: crate::resolve::options::canonical_options::artifacts::default_plot_required(
        ),
        ..Artifacts::default()
    }
}

/// Enabled by default like the oracle (`gpu_telemetry.enabled`): the run
/// probes the default DCGM endpoints, and the console reports when none
/// answered.
pub(crate) fn default_gpu_telemetry() -> GpuTelemetryConfig {
    GpuTelemetryConfig::default()
}

pub fn default_server_metrics() -> ServerMetricsConfig {
    ServerMetricsConfig {
        ..ServerMetricsConfig::default()
    }
}

/// The resolved developer metric-visibility policy: the authored overlays
/// applied over `base`, then Python's `validate_dev_mode` — a developer show
/// flag without developer mode is forced off
/// (developer
/// metric-visibility parity). Returns the forced-off flags that were
/// authored `true`, so the caller warns about exactly those.
///
/// The Config-v2 document has no spelling for any of the three toggles, so
/// `base` is the document's `export.visibility` (always the default) and the
/// result is a pure function of the overlays. `config_env`'s Kubernetes
/// effect test relies on that purity to decide whether a present toggle
/// changes the resolved run at all.
pub(crate) fn resolve_metric_visibility(
    mut visibility: MetricVisibility,
    overlays: impl IntoIterator<Item = MetricVisibilityOverlay>,
) -> (MetricVisibility, Vec<&'static str>) {
    for overlay in overlays {
        match overlay {
            MetricVisibilityOverlay::DevMode(value) => visibility.dev_mode = value,
            MetricVisibilityOverlay::ShowInternal(value) => {
                visibility.show_internal_metrics = value;
            }
            MetricVisibilityOverlay::ShowExperimental(value) => {
                visibility.show_experimental_metrics = value;
            }
        }
    }
    let mut disabled = Vec::new();
    if !visibility.dev_mode {
        for (flag, env_var) in [
            (
                &mut visibility.show_internal_metrics,
                "AIPERF_DEV_SHOW_INTERNAL_METRICS",
            ),
            (
                &mut visibility.show_experimental_metrics,
                "AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS",
            ),
        ] {
            if *flag {
                disabled.push(env_var);
                *flag = false;
            }
        }
    }
    (visibility, disabled)
}

/// Python `ConsoleMetricsExporter._get_title`: the console title names the
/// endpoint's metrics family (`NVIDIA AIPerf | LLM Metrics`). Like the
/// oracle's, it is not authorable (Config v2 has no console-title field), so
/// it is resolved for every run, whatever export sinks were configured.
fn resolve_console_title(run: &mut BenchmarkRun, endpoints: &EndpointRegistry) {
    let Some(export) = run.cfg.export.as_mut() else {
        return;
    };
    let Some(endpoint) = run.cfg.endpoint.as_ref() else {
        return;
    };
    let Ok(id) = aiperf_core::registry::EndpointId::new(&endpoint.endpoint_type.0) else {
        return;
    };
    if let Ok(factory) = endpoints.resolve_factory(&id) {
        export.console_txt.title = format!(
            "{DEFAULT_CONSOLE_TITLE} | {}",
            factory.descriptor().metrics_title
        );
    }
}

pub(crate) fn default_export() -> Export {
    Export {
        visibility: MetricVisibility::default(),
        genai_perf: GenaiPerf {
            enabled: true,
            json: true,
            csv: true,
        },
        console_txt: ConsoleTxt {
            enabled: true,
            width: console_export_width(),
            title: DEFAULT_CONSOLE_TITLE.to_owned(),
            metrics: default_console_metrics(),
            model_names: Vec::new(),
            trace_timing: false,
            gpu_telemetry: false,
            usage_diff_threshold_pct: 10.0,
            osl_mismatch_threshold_pct: 5.0,
            osl_mismatch_max_tokens: 50.0,
        },
        otel: None,
        mlflow: None,
        wandb: None,
        server_metrics: Some(ServerMetricsExport {
            json: true,
            csv: true,
        }),
        parquet: None,
        plugin_exporters: Vec::new(),
    }
}

/// OTLP sink default: the base a `benchmark.otel` section builds on before
/// the canonical apply and the hand-owned keys land, and the
/// materialization base for a field-level overlay landing on an absent sink.
/// Stream domains enabled, no provider or native queue tuning.
pub fn otel_sink_default() -> OtelExport {
    OtelExport {
        enabled: true,
        // `metricsUrl` is required when the section is authored, so the
        // canonical apply always overwrites this placeholder (the capture's
        // presence gate guarantees a value first).
        endpoint: String::new(),
        provider: crate::resolve::options::canonical_options::otel::default_provider(),
        stream_metrics_enabled:
            crate::resolve::options::canonical_options::otel::default_stream_metrics_enabled(),
        stream_timing_enabled:
            crate::resolve::options::canonical_options::otel::default_stream_timing_enabled(),
        resource_attributes: BTreeMap::new(),
        buffer_capacity: crate::resolve::options::canonical_options::otel::default_buffer_capacity(
        ),
        max_batch_records:
            crate::resolve::options::canonical_options::otel::default_max_batch_records(),
        flush_interval_seconds:
            crate::resolve::options::canonical_options::otel::default_flush_interval_seconds(),
    }
}

/// W&B sink default: the base a `benchmark.wandb` section builds on before
/// the canonical apply and the hand-owned keys land, and the
/// materialization base for a field-level overlay landing on an absent sink.
/// Offline export, no tags or sync receiver.
pub fn wandb_sink_default() -> WandbExport {
    WandbExport {
        entity: crate::resolve::options::canonical_options::wandb::default_entity(),
        project: crate::resolve::options::canonical_options::wandb::default_project(),
        run_name: crate::resolve::options::canonical_options::wandb::default_run_name(),
        tags: None,
        sync_url: crate::resolve::options::canonical_options::wandb::default_sync_url(),
        online: crate::resolve::options::canonical_options::wandb::default_online(),
    }
}

/// MLflow sink default: the base a `benchmark.mlflow` section builds on
/// before the canonical apply and the hand-owned keys land, and the
/// materialization base for a field-level overlay landing on an absent sink.
/// No artifact globs, tags, or parameters.
pub fn mlflow_sink_default() -> MlflowExport {
    MlflowExport {
        enabled: true,
        artifact_globs: Vec::new(),
        tracking_uri: crate::resolve::options::canonical_options::mlflow::default_tracking_uri(),
        experiment: crate::resolve::options::canonical_options::mlflow::default_experiment(),
        run_name: crate::resolve::options::canonical_options::mlflow::default_run_name(),
        parent_run_id: crate::resolve::options::canonical_options::mlflow::default_parent_run_id(),
        tags: BTreeMap::new(),
        params: BTreeMap::new(),
    }
}

fn default_console_metrics() -> BTreeMap<String, ConsoleMetricMeta> {
    // The catalog is a compile-time constant, so the default console-metric
    // table is assembled once per process and cloned per call. `default_export`
    // runs for every prepared coordinate, so rebuilding the 186-entry map
    // (three owned strings and a tree insert each) per coordinate would be pure
    // repetition; the memo removes that rebuild, not the per-call clone.
    static DEFAULT_METRICS: std::sync::OnceLock<BTreeMap<String, ConsoleMetricMeta>> =
        std::sync::OnceLock::new();
    DEFAULT_METRICS
        .get_or_init(|| {
            CATALOG
                .iter()
                .map(|spec| {
                    (
                        spec.def.id.to_string(),
                        ConsoleMetricMeta {
                            header: spec.def.header.to_owned(),
                            group: spec.console_group.as_str().to_owned(),
                            display_order: spec.def.display_order,
                            internal: spec.flags.developer_internal(),
                            experimental: spec.flags.contains(MetricFlags::EXPERIMENTAL),
                            error_only: spec.applies.contains(Capabilities::UNSUCCESSFUL),
                            http_trace: spec.applies.contains(Capabilities::HTTP_TRACE),
                        },
                    )
                })
                .collect()
        })
        .clone()
}

pub(crate) fn default_dataset() -> Dataset {
    Dataset::Synthetic(Synthetic {
        system_prompt: None,
        context_mode: None,
        prompts: Prompts {
            batch_size: 1,
            isl: Distribution {
                mean: Some(550.0),
                stddev: Some(0.0),
                ..Distribution::default()
            },
            // No default OSL: the oracle leaves `PromptConfig.osl` unset unless
            // `--osl` is given, and the request then carries no output cap —
            // "When not set, the model determines output length" (pinned ai-dynamo/aiperf @ 62510dc2b).
            osl: None,
            num_prefix_prompts: None,
            prefix_prompt_length: None,
            block_size: None,
            corpus: None,
            sequence_distribution: None,
            random_range_ratio: None,
            random_corpus_style: Default::default(),
            prefix_reuse_fraction: None,
            prefix_reuse_ratio: None,
            cache_bust: None,
        },
        prefix_prompts: None,
        images: None,
        audio: None,
        video: None,
        rankings: None,
        sampling: Sampling("sequential".to_owned()),
        turns: None,
        turn_delay_ratio: 1.0,
        entries: Some(100),
        random_seed: None,
        num_conversations: None,
        turn_delay_ms: None,
        end_conversation_on_truncation: None,
    })
}

pub fn default_phase() -> Phase {
    Phase {
        common: PhaseCommon {
            name: "profiling".to_owned(),
            kind: None,
            exclude_from_results: false,
            seamless: false,
            requests: Some(10),
            sessions: None,
            duration: None,
            prefill_concurrency: None,
            grace_period: None,
            concurrency_ramp: None,
            prefill_ramp: None,
            rate_ramp: None,
            cancellation: None,
            agentic_cache_warmup_duration: None,
            warmup_requests_per_lane: None,
            agentic_warmup_grace_period: None,
            failed_request_threshold: None,
            timing_mode: None,
            adaptive_scale: None,
            rate_series: None,
        },
        kind: PhaseKind::Concurrency { concurrency: 1 },
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::resolve::options::canonical_options::accuracy::AccuracyOp;
    use crate::resolve::options::canonical_options::metrics::MetricsOp;
    use crate::resolve::options::canonical_options::mlflow::MlflowOp;
    use crate::resolve::options::canonical_options::otel::OtelOp;
    use crate::resolve::options::canonical_options::wandb::WandbOp;

    /// Exhaustive on purpose (no wildcard arm): adding a `FileOptionsOverlay`
    /// variant breaks this match until the list in
    /// `generated_agent_flags_write_exactly_the_generated_agent_option_keys`
    /// names it too, so that test always sees every overlay.
    fn every_variant_is_listed(overlay: &FileOptionsOverlay) {
        match overlay {
            FileOptionsOverlay::UuidAndStrip
            | FileOptionsOverlay::TextBatchSize(_)
            | FileOptionsOverlay::ImageBatchSize(_)
            | FileOptionsOverlay::AudioBatchSize(_)
            | FileOptionsOverlay::VideoBatchSize(_)
            | FileOptionsOverlay::TraceSessionSampleRatio(_)
            | FileOptionsOverlay::MaxIdleGapCapSeconds(_)
            | FileOptionsOverlay::ReplaySpeedup(_)
            | FileOptionsOverlay::OpenLoopReplay(_)
            | FileOptionsOverlay::OpenLoopStrict(_)
            | FileOptionsOverlay::OmitKvHints(_)
            | FileOptionsOverlay::ForceMinTokens(_)
            | FileOptionsOverlay::HarnessHeaders(_)
            | FileOptionsOverlay::DynamoSessionFinal(_)
            | FileOptionsOverlay::ArrivalRateScale(_)
            | FileOptionsOverlay::PlanFidelityGate(_)
            | FileOptionsOverlay::Salt(_)
            | FileOptionsOverlay::ExecutionNonce(_) => {}
        }
    }

    /// The flags refused off generated_agent write exactly the keys config
    /// validation refuses there, so the two refusals cannot drift apart.
    #[test]
    fn generated_agent_flags_write_exactly_the_generated_agent_option_keys() {
        // Every variant, checked by `every_variant_is_listed` below: a new
        // overlay fails to compile until it is added here too.
        let overlays = [
            FileOptionsOverlay::UuidAndStrip,
            FileOptionsOverlay::TextBatchSize(1),
            FileOptionsOverlay::ImageBatchSize(1),
            FileOptionsOverlay::AudioBatchSize(1),
            FileOptionsOverlay::VideoBatchSize(1),
            FileOptionsOverlay::TraceSessionSampleRatio(1.0),
            FileOptionsOverlay::MaxIdleGapCapSeconds(1.0),
            FileOptionsOverlay::ReplaySpeedup(1.0),
            FileOptionsOverlay::OpenLoopReplay(true),
            FileOptionsOverlay::OpenLoopStrict(true),
            FileOptionsOverlay::OmitKvHints(true),
            FileOptionsOverlay::ForceMinTokens(true),
            FileOptionsOverlay::HarnessHeaders(String::new()),
            FileOptionsOverlay::DynamoSessionFinal(true),
            FileOptionsOverlay::ArrivalRateScale(1.0),
            FileOptionsOverlay::PlanFidelityGate(true),
            FileOptionsOverlay::Salt(String::new()),
            FileOptionsOverlay::ExecutionNonce(String::new()),
        ];
        let flagged: std::collections::BTreeSet<&str> = overlays
            .iter()
            .inspect(|overlay| every_variant_is_listed(overlay))
            .filter(|overlay| overlay.generated_agent_flag().is_some())
            .map(file_field)
            .collect();
        let owned: std::collections::BTreeSet<&str> =
            aiperf_core::config::validate::GENERATED_AGENT_OPTION_KEYS
                .into_iter()
                .collect();
        assert_eq!(flagged, owned);
    }

    #[test]
    fn default_endpoint_matches_the_models_materialized_constructor() {
        // `default_endpoint()` composes the canonical declarations;
        // `Endpoint::materialized` is the model owner's constructor for
        // producers outside the authoring materializer. They must agree, or
        // non-authoring producers silently diverge from the declared defaults.
        let declared = serde_json::to_value(default_endpoint()).expect("encode declared");
        let materialized = serde_json::to_value(Endpoint::materialized(
            "chat",
            vec!["http://127.0.0.1:8000".to_owned()],
        ))
        .expect("encode materialized");
        assert_eq!(declared, materialized);
    }

    #[test]
    fn dynamic_paths_write_through_the_typed_config_and_refuse_unknown_fields() {
        let config = |phase_name: &str, role: Option<PhaseRole>| {
            let mut phase = default_phase();
            phase.common.name = phase_name.to_owned();
            phase.common.kind = role;
            BenchmarkConfig {
                phases: Some(vec![phase]),
                datasets: Some(vec![default_dataset()]),
                ..BenchmarkConfig::default()
            }
        };

        // A dotted path names the field directly.
        let mut named = config("profiling", None);
        apply_dynamic_path(&mut named, "phases.profiling.requests", &Value::from(7))
            .expect("requests is a declared field");
        apply_dynamic_path(&mut named, "phases.profiling.duration", &Value::from(2.5))
            .expect("duration is a declared field");
        let phase = &named.phases.as_deref().expect("phases")[0];
        assert_eq!(phase.common.requests, Some(7));
        assert_eq!(phase.common.duration, Some(2.5));

        // `phases.profiling.*` also resolves against the unique
        // profiling-kind phase when no phase is literally named
        // `profiling` (the oracle's `_find_phase_or_recipe_alias`).
        let mut aliased = config("default", Some(PhaseRole::Profiling));
        apply_dynamic_path(&mut aliased, "phases.profiling.requests", &Value::from(3))
            .expect("the profiling-kind phase is the alias target");
        assert_eq!(
            aliased.phases.as_deref().expect("phases")[0]
                .common
                .requests,
            Some(3)
        );

        // A path that names no field is refused by the typed decode, like
        // the oracle's `model_validate` after `_set_nested_value`.
        let mut unknown = config("profiling", None);
        let error = apply_dynamic_path(&mut unknown, "phases.profiling.bogus", &Value::from(1))
            .expect_err("an unknown leaf is refused");
        assert!(
            format!("{error:#}").contains("does not resolve to a valid benchmark field"),
            "{error:#}"
        );

        // A list segment that names no entry is refused with the available
        // names, like `_raise_named_list_resolution_error`.
        let mut missing = config("profiling", None);
        let error = apply_dynamic_path(&mut missing, "phases.nope.requests", &Value::from(1))
            .expect_err("an unknown list entry is refused");
        assert!(
            format!("{error:#}").contains("names no list entry \"nope\""),
            "{error:#}"
        );

        // A positional index resolves when the parent is `phases`, as in the
        // oracle's `_find_phase_or_recipe_alias`.
        let mut indexed = config("profiling", None);
        apply_dynamic_path(&mut indexed, "phases.0.requests", &Value::from(5))
            .expect("a positional phase index resolves");
        assert_eq!(
            indexed.phases.as_deref().expect("phases")[0]
                .common
                .requests,
            Some(5)
        );

        // A sampled scalar onto a ramp field becomes its `duration` member
        // with the oracle's default strategy (`_normalize_ramp`).
        let mut ramped = config("profiling", None);
        apply_dynamic_path(&mut ramped, "phases.profiling.rate_ramp", &Value::from(0.5))
            .expect("a ramp takes the scalar shorthand");
        let ramp = ramped.phases.as_deref().expect("phases")[0]
            .common
            .rate_ramp
            .as_ref()
            .expect("rate ramp");
        assert_eq!(ramp.duration, 0.5);
        assert_eq!(ramp.strategy, "linear");

        // An auto-vivified cancellation block takes the oracle's `delay`
        // default instead of failing the decode.
        let mut cancelled = config("profiling", None);
        apply_dynamic_path(
            &mut cancelled,
            "phases.profiling.cancellation.rate",
            &Value::from(2.0),
        )
        .expect("cancellation.rate lowers onto an absent block");
        let cancellation = cancelled.phases.as_deref().expect("phases")[0]
            .common
            .cancellation
            .as_ref()
            .expect("cancellation");
        assert_eq!(cancellation.rate, 2.0);
        assert_eq!(cancellation.delay, 0.0);
    }

    #[test]
    fn dynamic_scalar_rates_reject_fixed_series_for_every_phase_selector() {
        for (name, role, path) in [
            ("profiling", None, "phases.profiling.rate"),
            ("warmup", Some(PhaseRole::Warmup), "phases.warmup.rate"),
            ("named", Some(PhaseRole::Profiling), "phases.named.rate"),
            (
                "default",
                Some(PhaseRole::Profiling),
                "phases.profiling.rate",
            ),
            ("profiling", None, "phases.0.rate"),
        ] {
            let mut phase = default_phase();
            phase.common.name = name.to_owned();
            phase.common.kind = role;
            phase.common.rate_series = Some(
                RateSeries::from_json_str(r#"[{"time_s":0,"qps":1},{"time_s":5,"qps":2}]"#)
                    .expect("valid fixed rate series"),
            );
            let mut cfg = BenchmarkConfig {
                phases: Some(vec![phase]),
                datasets: Some(vec![default_dataset()]),
                ..BenchmarkConfig::default()
            };
            let error = apply_dynamic_path(&mut cfg, path, &Value::from(2.5))
                .expect_err("a sampled scalar rate cannot inherit a fixed schedule");
            let message = format!("{error:#}");
            assert!(
                message.contains(&format!("cannot sample {path}"))
                    && message.contains("defines rate_series"),
                "{path}: {message}"
            );
        }
    }

    #[test]
    fn dynamic_artifact_paths_use_authoring_semantics_and_resolved_stem() {
        let mut cfg = BenchmarkConfig {
            artifacts: Some(Artifacts {
                records_path: Some("profile_export.jsonl".to_owned()),
                records_csv_path: Some("profile_export_records.csv".to_owned()),
                records_parquet_path: Some("profile_export.parquet".to_owned()),
                export_stem: Some("bench".to_owned()),
                ..Artifacts::default()
            }),
            ..BenchmarkConfig::default()
        };
        fn artifacts(cfg: &BenchmarkConfig) -> &Artifacts {
            cfg.artifacts.as_ref().expect("resolved artifacts")
        }

        apply_dynamic_path(&mut cfg, "artifacts.raw", &Value::from(1))
            .expect("numeric raw 1 enables the derived raw and outputs paths");
        assert_eq!(artifacts(&cfg).raw_path.as_deref(), Some("bench_raw.jsonl"));
        assert_eq!(
            artifacts(&cfg).outputs_path.as_deref(),
            Some("bench_outputs.json")
        );

        apply_dynamic_path(&mut cfg, "artifacts.records", &Value::from(false))
            .expect("records false clears every base records format");
        assert!(artifacts(&cfg).records_path.is_none());
        assert!(artifacts(&cfg).records_csv_path.is_none());
        assert!(artifacts(&cfg).records_parquet_path.is_none());
        assert!(artifacts(&cfg).raw_path.is_some());
        assert_eq!(
            artifacts(&cfg).records_path_for_export().as_deref(),
            Some("bench.jsonl"),
            "raw implies metric records without changing the authored records selection"
        );

        apply_dynamic_path(&mut cfg, "artifacts.raw", &Value::from(0))
            .expect("numeric raw 0 disables raw and its implied outputs path");
        assert!(artifacts(&cfg).raw_path.is_none());
        assert!(artifacts(&cfg).outputs_path.is_none());
        assert!(artifacts(&cfg).records_path_for_export().is_none());

        apply_dynamic_path(
            &mut cfg,
            "artifacts.records",
            &Value::Array(vec![Value::String("jsonl".to_owned())]),
        )
        .expect("jsonl records use the resolved export stem");
        assert_eq!(artifacts(&cfg).records_path.as_deref(), Some("bench.jsonl"));

        cfg.input_config_fields =
            Some(BTreeSet::from(["artifacts.export_outputs_json".to_owned()]));
        cfg.artifacts
            .as_mut()
            .expect("resolved artifacts")
            .outputs_path = Some("chosen.json".to_owned());
        apply_dynamic_path(&mut cfg, "artifacts.raw", &Value::from(true))
            .expect("raw true preserves an explicit outputs choice");
        apply_dynamic_path(&mut cfg, "artifacts.raw", &Value::from(false))
            .expect("raw false also preserves an explicit outputs choice");
        assert_eq!(artifacts(&cfg).outputs_path.as_deref(), Some("chosen.json"));
    }

    /// `resolved_model_names_source` must name the surface that actually
    /// supplied the list `resolved_model_names` returns: the highest
    /// precedence `ModelItems` operation, last inserted within its layer.
    #[test]
    fn resolved_model_names_source_reports_the_winning_surface() {
        let items = |names: &[&str]| {
            CanonicalOverlay::ModelItems(
                names
                    .iter()
                    .map(|name| ModelItem {
                        name: (*name).to_owned(),
                        weight: None,
                        ..Default::default()
                    })
                    .collect(),
            )
        };

        // No surface authors a list.
        let plan = PartialCanonicalPlan::from_cli_only(PartialCanonicalRun::default());
        assert_eq!(plan.resolved_model_names_source(), None);
        assert_eq!(plan.resolved_model_names().expect("resolves"), None);

        // A Config-v2 document authors the list: the YAML layer.
        let mut document = PartialCanonicalRun::default();
        document
            .yaml_operations
            .push(("benchmark.models", items(&["auto", "foo"])));
        let mut plan = PartialCanonicalPlan::from_config_v2(document);
        let source = plan
            .resolved_model_names_source()
            .expect("the document authored a list");
        assert_eq!(source.layer, Layer::Yaml);
        assert_eq!(
            plan.resolved_model_names().expect("resolves"),
            Some(vec!["auto".to_owned(), "foo".to_owned()])
        );

        // A CLI flag authors the list, and outranks the document's.
        plan.apply_flag("--model", items(&["auto", "foo"]));
        let source = plan
            .resolved_model_names_source()
            .expect("the flag authored a list");
        assert_eq!(source.layer, Layer::Cli);
        assert!(source.spelling.is_authored());
    }

    #[test]
    fn authored_input_config_replacement_refreshes_only_authored_path() {
        let file = |path: &str| {
            serde_json::from_value::<Dataset>(serde_json::json!({
                "type": "file", "path": path, "format": "single_turn", "sampling": "sequential", "options": {}
            }))
            .unwrap()
        };
        for dynamic in [false, true] {
            let mut plan = PartialCanonicalPlan::from_cli_only(PartialCanonicalRun::default());
            plan.capture_input_path(0, PathBuf::from("original.json"));
            plan.apply_overlay(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::Replace(file("/execution/original.json")),
            }));
            let replacement = CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::Replace(file("replacement.json")),
            });
            if dynamic {
                plan.apply_dynamic_suggestion(replacement);
            } else {
                plan.apply_static_coordinate(replacement);
            }
            let run = plan.apply_operation_stack().expect("the stack replays");
            assert_eq!(
                run.config.input_config_datasets[&0].path.as_deref(),
                Some(std::path::Path::new("replacement.json"))
            );
        }
    }

    /// The section-read replay (`apply_operation_stack_section`) must resolve
    /// the section its caller reads exactly as the full replay does. It only
    /// skips the authoring bookkeeping that no overlay application reads.
    #[test]
    fn section_read_replay_resolves_its_section_like_the_full_replay() {
        let file = |path: &str| {
            serde_json::from_value::<Dataset>(serde_json::json!({
                "type": "file", "path": path, "format": "single_turn", "sampling": "sequential", "options": {}
            }))
            .unwrap()
        };
        let mut plan = PartialCanonicalPlan::from_cli_only(PartialCanonicalRun::default());
        plan.capture_input_path(0, PathBuf::from("original.json"));
        plan.apply_overlay(CanonicalOverlay::ModelItems(vec![ModelItem {
            name: "m".to_owned(),
            weight: None,
            ..Default::default()
        }]));
        plan.apply_overlay(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::Replace(file("/execution/original.json")),
        }));
        plan.apply_static_coordinate(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::Replace(file("replacement.json")),
        }));
        plan.apply_overlay(CanonicalOverlay::Phase(SelectedPhaseOverlay {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            overlay: PhaseOverlay::Concurrency(4),
        }));

        let full = plan
            .clone()
            .apply_operation_stack()
            .expect("the stack replays");
        let section = plan
            .apply_operation_stack_section()
            .expect("the stack replays");

        assert_eq!(
            format!("{:?}", full.config.datasets),
            format!("{:?}", section.config.datasets)
        );
        assert_eq!(
            format!("{:?}", full.config.phases),
            format!("{:?}", section.config.phases)
        );
        assert_eq!(
            format!("{:?}", full.config.models.items),
            format!("{:?}", section.config.models.items)
        );
        // Non-vacuous: the full replay records the authoring provenance the
        // section read skips, so the two runs really do differ outside the
        // sections a section reader consumes.
        assert!(
            full.config.input_config_fields.as_ref().unwrap().len()
                > section.config.input_config_fields.as_ref().unwrap().len(),
            "the full replay must record provenance the section read skips"
        );
        // The static-coordinate dataset replacement refreshes the authored
        // input-config path in the full replay only.
        assert_ne!(
            format!("{:?}", full.config.input_config_datasets),
            format!("{:?}", section.config.input_config_datasets),
            "the full replay must refresh the authored input-config path"
        );
    }

    #[test]
    fn parquet_server_metrics_accepted_when_build_has_an_exporter() {
        let mut authored = testing_config();
        let mut server = default_server_metrics();
        server.enabled = true;
        server.formats = vec!["parquet".to_owned()];
        authored.server_metrics.config = Some(server);
        let cfg = materialize_config(authored, &mut CountingDetector::default(), &mut Vec::new())
            .expect("Parquet collection is consumable in this build");
        assert!(cfg.export.unwrap().parquet.unwrap().enabled);
    }

    #[test]
    fn console_artifact_admission_is_independent_of_server_metrics() {
        for server_enabled in [false, true] {
            for console_enabled in [None, Some(false), Some(true)] {
                let mut authored = testing_config();
                let mut server = default_server_metrics();
                server.enabled = server_enabled;
                authored.server_metrics.config = Some(server);
                if let Some(enabled) = console_enabled {
                    let mut export = default_export();
                    export.console_txt.enabled = enabled;
                    authored.export.config = Some(export);
                }
                let cfg =
                    materialize_config(authored, &mut CountingDetector::default(), &mut Vec::new())
                        .unwrap();
                let console = &cfg.export.unwrap().console_txt;
                assert_eq!(console.enabled, console_enabled.unwrap_or(true));
                assert_eq!(console.model_names, vec!["mock-model"]);
                assert!(!console.trace_timing);
                assert!(console.gpu_telemetry);
            }
        }
    }

    /// `--dry-run` (and an authored `transport.type: dry_run`) clears the two
    /// endpoint-control hooks at the plan seam, exactly as it clears
    /// server-metrics scraping and GPU telemetry. Both consumers key on
    /// section *presence* with no transport check — the single-process
    /// executor POSTs the KV-cache reset (`aiperf/src/execute_mode.rs`
    /// `run_single_process_reset_kv_cache`) and the profiler phase sidecar
    /// starts/stops the server profiler (`engine/runtime`
    /// `attach_server_profiler_hook`) — and the dry-run endpoint is the CLI's
    /// RFC 2606 reserved `http://dry-run.invalid` (a Config-v2 `endpoint.dryRun`
    /// without an authored URL resolves to an empty URL list instead), so
    /// either hook could only fail.
    ///
    /// The `Transport::Http` arm is the non-vacuous control: an authored hook
    /// must survive on a live transport, so the assertion cannot pass by
    /// clearing the section unconditionally.
    #[test]
    fn dry_run_clears_the_endpoint_control_hooks() {
        for dry_run in [false, true] {
            let transport = if dry_run {
                Transport::DryRun(Box::default())
            } else {
                Transport::Http
            };
            for overlay in [
                EndpointOverlay::ResetKvCache(Some(ResetKvCacheConfig::default())),
                EndpointOverlay::ServerProfiler(Some(ServerProfilerConfig::default())),
            ] {
                let label = match &overlay {
                    EndpointOverlay::ResetKvCache(_) => "reset_kv_cache",
                    EndpointOverlay::ServerProfiler(_) => "server_profiler",
                    other => panic!("unexpected overlay {other:?}"),
                };
                let mut authored = testing_config();
                authored.transport = AuthoredValue::Explicit(transport.clone());
                authored.endpoint.overlays = vec![overlay];
                let cfg =
                    materialize_config(authored, &mut CountingDetector::default(), &mut Vec::new())
                        .unwrap();
                let endpoint = cfg.endpoint.expect("materialized endpoint");
                let present = match label {
                    "reset_kv_cache" => endpoint.reset_kv_cache.is_some(),
                    _ => endpoint.server_profiler.is_some(),
                };
                assert_eq!(
                    present, !dry_run,
                    "dry_run={dry_run}: {label} presence must be {}",
                    !dry_run
                );
            }
        }
    }

    #[derive(Default)]
    struct CountingDetector {
        calls: usize,
    }

    impl CanonicalDetector for CountingDetector {
        fn detect(&mut self, target: &DetectionTarget) -> Result<DetectionResult> {
            self.calls += 1;
            match target {
                DetectionTarget::Transport { .. } => Ok(DetectionResult {
                    value: DetectedValue::Transport(Transport::Grpc),
                    detail: "grpc capability".to_owned(),
                }),
                other => bail!("unexpected detection target {other:?}"),
            }
        }

        fn launching_command(&mut self) -> String {
            String::new()
        }
    }

    #[test]
    fn materialize_models_rejects_a_run_with_no_authored_model() {
        let error = materialize_models(PartialModels::default())
            .expect_err("a model-less run must fail fast");
        assert_eq!(
            error.to_string(),
            "missing required option --model: pass --model <name> or --model-names \
             <name>[,<name>...], or set `model` in the config file; there is no default model"
        );
    }

    #[test]
    fn materialize_models_refuses_the_reserved_discovery_spelling() {
        // `aiperf profile` resolves the spelling before this runs; every other
        // surface reaches here with it still authored and must refuse rather
        // than benchmark a model literally named `auto`.
        for items in [
            vec![ModelItem {
                name: "auto".to_owned(),
                weight: None,
                ..Default::default()
            }],
            vec![
                ModelItem {
                    name: "auto".to_owned(),
                    weight: None,
                    ..Default::default()
                },
                ModelItem {
                    name: "gpt-4".to_owned(),
                    weight: None,
                    ..Default::default()
                },
            ],
        ] {
            let error = materialize_models(PartialModels {
                items: AuthoredValue::Explicit(items),
                ..PartialModels::default()
            })
            .expect_err("the reserved spelling must be refused");
            assert!(error.to_string().contains("reserved spelling"), "{error}");
        }
    }

    #[test]
    fn materialize_models_accepts_cli_items_without_config() {
        let models = materialize_models(PartialModels {
            items: AuthoredValue::Explicit(vec![ModelItem {
                name: "gpt-4".to_owned(),
                weight: None,
                ..Default::default()
            }]),
            ..PartialModels::default()
        })
        .expect("a CLI-supplied model materializes");
        assert_eq!(models.items[0].name, "gpt-4");
    }

    #[test]
    fn materialize_models_accepts_config_supplied_models() {
        let models = materialize_models(PartialModels {
            items: AuthoredValue::Explicit(vec![ModelItem {
                name: "from-config".to_owned(),
                weight: None,
                ..Default::default()
            }]),
            ..PartialModels::default()
        })
        .expect("a config-supplied model materializes");
        assert_eq!(models.items[0].name, "from-config");
    }

    /// Detector stub answering only the tokenizer-name target (tests);
    /// any other automatic target is a test bug.
    struct TokenizerDetector;

    impl CanonicalDetector for TokenizerDetector {
        fn detect(&mut self, target: &DetectionTarget) -> Result<DetectionResult> {
            match target {
                DetectionTarget::TokenizerName => Ok(DetectionResult {
                    value: DetectedValue::TokenizerName(Some("org/model".to_owned())),
                    detail: "derived from the primary model".to_owned(),
                }),
                other => bail!("unexpected detection target {other:?}"),
            }
        }

        fn launching_command(&mut self) -> String {
            String::new()
        }
    }

    #[test]
    fn materialize_tokenizer_absent_name_derives_from_the_primary_model() {
        // An absent --tokenizer uses the same primary-model detection as
        // `--tokenizer auto`, matching Python's model-name fallback.
        let mut evidence = Vec::new();
        let tokenizer = materialize_tokenizer(
            PartialTokenizer::default(),
            &mut TokenizerDetector,
            &mut evidence,
            &default_models(),
        )
        .expect("an absent tokenizer derives from the primary model");
        assert_eq!(tokenizer.name.as_deref(), Some("org/model"));
        assert!(
            evidence
                .iter()
                .any(|entry| entry.detail == "derived from the primary model"),
            "the derivation records detection evidence: {evidence:?}"
        );
    }

    #[test]
    fn materialize_tokenizer_explicit_builtin_still_selects_builtin() {
        // There is no silent fallback; an explicit `--tokenizer builtin`
        // keeps selecting the builtin tokenizer without detection.
        let mut evidence = Vec::new();
        let tokenizer = materialize_tokenizer(
            PartialTokenizer {
                name: AuthoredValue::Explicit(Some("builtin".to_owned())),
                ..PartialTokenizer::default()
            },
            &mut RejectAutomaticDetection,
            &mut evidence,
            &default_models(),
        )
        .expect("an explicit builtin tokenizer materializes without detection");
        assert_eq!(tokenizer.name.as_deref(), Some("builtin"));
    }

    #[test]
    fn materialize_tokenizer_config_section_keeps_its_null_name() {
        // A typed Config-v2 tokenizer section without a name (the
        // protocol-v2 typed-run path) stays null on the wire; the engine
        // derives the primary model (`tokenizer_for_run`, runtime
        // execution_input.rs).
        let mut evidence = Vec::new();
        let tokenizer = materialize_tokenizer(
            PartialTokenizer {
                config: Some(Tokenizer {
                    name: None,
                    ..default_tokenizer()
                }),
                ..PartialTokenizer::default()
            },
            &mut RejectAutomaticDetection,
            &mut evidence,
            &default_models(),
        )
        .expect("a config tokenizer section materializes unchanged");
        assert_eq!(tokenizer.name, None);
    }

    #[test]
    fn materialize_tokenizer_explicit_null_name_fires_detection() {
        // Oracle parity: an authored-but-nameless tokenizer
        // (Config-v2 `tokenizer:` without `name`, CLI-absent) is the
        // oracle's "no tokenizer name explicitly set" case
        // and derives from the primary model
        // through detection — placeholder swap included — instead of
        // materializing a wire-null name.
        let mut evidence = Vec::new();
        let tokenizer = materialize_tokenizer(
            PartialTokenizer {
                name: AuthoredValue::Explicit(None),
                revision: AuthoredValue::Explicit("main".to_owned()),
                ..PartialTokenizer::default()
            },
            &mut TokenizerDetector,
            &mut evidence,
            &default_models(),
        )
        .expect("a nameless authored tokenizer derives through detection");
        assert_eq!(tokenizer.name.as_deref(), Some("org/model"));
        assert_eq!(tokenizer.revision, "main");
        assert_eq!(
            evidence.len(),
            1,
            "the derivation records detection evidence: {evidence:?}"
        );
    }

    #[test]
    fn materialize_tokenizer_multi_model_keeps_primary_derivation() {
        // With no tokenizer name authored, a multi-model run
        // derives the run tokenizer from the PRIMARY model exactly as the
        // single-model case does (the wire contract carries one tokenizer;
        // the oracle's per-model `resolved_names` is runtime-only and never
        // serialized). Non-primary placeholder warnings are a tracing side
        // effect asserted by the e2e pin, not here.
        let mut evidence = Vec::new();
        let models = Models {
            strategy: ModelStrategy::RoundRobin,
            items: vec![
                ModelItem {
                    name: "acme/real-primary".to_owned(),
                    weight: None,
                    ..Default::default()
                },
                ModelItem {
                    name: "mock-secondary".to_owned(),
                    weight: None,
                    ..Default::default()
                },
            ],
        };
        let tokenizer = materialize_tokenizer(
            PartialTokenizer::default(),
            &mut TokenizerDetector,
            &mut evidence,
            &models,
        )
        .expect("a multi-model run materializes the tokenizer");
        assert_eq!(tokenizer.name.as_deref(), Some("org/model"));
        assert_eq!(
            tokenizer.per_model,
            std::collections::BTreeMap::from([
                (
                    "acme/real-primary".to_owned(),
                    "acme/real-primary".to_owned()
                ),
                ("mock-secondary".to_owned(), "builtin".to_owned()),
            ]),
            "each model keeps its own tokenizer name, placeholder models on builtin"
        );
        assert_eq!(
            evidence.len(),
            1,
            "exactly one detection fires (the primary's): {evidence:?}"
        );
    }

    #[test]
    fn materialize_tokenizer_single_model_emits_no_per_model_table() {
        // A single-model run resolves its one model to the derived default, so
        // a table would be pure noise in every artifact.
        let mut evidence = Vec::new();
        let tokenizer = materialize_tokenizer(
            PartialTokenizer::default(),
            &mut TokenizerDetector,
            &mut evidence,
            &default_models(),
        )
        .expect("a single-model run materializes the tokenizer");
        assert!(tokenizer.per_model.is_empty(), "{:?}", tokenizer.per_model);
    }

    #[test]
    fn materialize_tokenizer_explicit_name_emits_no_per_model_table() {
        // An authored name wins for every model, matching the oracle's
        // `{model: resolved[name] for model in model_names}`.
        let mut evidence = Vec::new();
        let models = Models {
            strategy: ModelStrategy::RoundRobin,
            items: vec![
                ModelItem {
                    name: "acme/real-primary".to_owned(),
                    weight: None,
                    ..Default::default()
                },
                ModelItem {
                    name: "mock-secondary".to_owned(),
                    weight: None,
                    ..Default::default()
                },
            ],
        };
        let tokenizer = materialize_tokenizer(
            PartialTokenizer {
                name: AuthoredValue::Explicit(Some("acme/shared-tokenizer".to_owned())),
                ..PartialTokenizer::default()
            },
            &mut TokenizerDetector,
            &mut evidence,
            &models,
        )
        .expect("an explicit tokenizer materializes");
        assert_eq!(tokenizer.name.as_deref(), Some("acme/shared-tokenizer"));
        assert!(tokenizer.per_model.is_empty(), "{:?}", tokenizer.per_model);
    }

    #[test]
    fn endpoint_field_overlay_preserves_yaml_siblings() {
        let mut base = testing_run();
        base.yaml_operations = vec![
            (
                "benchmark.endpoint.streaming",
                CanonicalOverlay::Endpoint(EndpointOverlay::Field(
                    crate::resolve::options::canonical_options::endpoint::EndpointOp::Streaming(
                        AuthoredValue::Explicit(true),
                    ),
                )),
            ),
            (
                "benchmark.endpoint.headers",
                CanonicalOverlay::Endpoint(EndpointOverlay::Headers(
                    aiperf_core::model::exchange::headers::HeaderList::from([(
                        "x-source".to_owned(),
                        "yaml".to_owned(),
                    )]),
                )),
            ),
        ];
        let mut plan = PartialCanonicalPlan::from_config_v2(base);
        plan.apply_overlay(CanonicalOverlay::Endpoint(EndpointOverlay::Urls(
            AuthoredValue::Explicit(vec!["http://cli.example".to_owned()]),
        )));

        let request = plan.into_request().expect("field overlay resolves");
        let endpoint = request.run.cfg.endpoint.expect("endpoint");
        assert_eq!(endpoint.urls, ["http://cli.example"]);
        assert!(endpoint.streaming);
        assert_eq!(endpoint.headers["x-source"], "yaml");
    }

    #[test]
    fn accuracy_cli_fields_override_only_their_yaml_siblings() {
        let base = PartialCanonicalRun {
            config: PartialConfig {
                accuracy: RootNode {
                    config: Some(Accuracy {
                        benchmark: "mmlu".to_owned(),
                        tasks: Some(vec!["algebra".to_owned()]),
                        n_shots: Some(3),
                        enable_cot: Some(true),
                        grader: None,
                        grader_engine: None,
                        system_prompt: Some("yaml prompt".to_owned()),
                        verbose: true,
                    }),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let mut plan = PartialCanonicalPlan::from_config_v2(base);
        for op in [
            AccuracyOp::Benchmark("gsm8k".to_owned()),
            AccuracyOp::NShots(Some(0)),
            AccuracyOp::EnableCot(false),
            AccuracyOp::Grader(Some("lighteval_gsm8k".to_owned())),
        ] {
            plan.apply_overlay(CanonicalOverlay::Accuracy(AccuracyOverlay::Field(op)));
        }

        let run = plan.apply_operation_stack().expect("the stack replays");
        let accuracy = run.config.accuracy.resolve_optional().expect("accuracy");
        assert_eq!(accuracy.benchmark, "gsm8k");
        assert_eq!(accuracy.tasks, Some(vec!["algebra".to_owned()]));
        assert_eq!(accuracy.n_shots, Some(0));
        assert_eq!(accuracy.enable_cot, Some(false));
        assert_eq!(accuracy.grader.as_deref(), Some("lighteval_gsm8k"));
        assert_eq!(accuracy.system_prompt.as_deref(), Some("yaml prompt"));
        assert!(accuracy.verbose);
    }

    #[test]
    fn selected_dataset_overlay_preserves_list_topology_and_siblings() {
        let authored = PartialDatasets {
            config: Some(vec![synthetic_dataset(1), synthetic_dataset(2)]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Index(1),
                overlay: DatasetOverlay::Entries(Some(9), None),
            }],
            ..PartialDatasets::default()
        };

        let datasets =
            materialize_datasets(authored, (None, None)).expect("selected node overlay resolves");
        assert_eq!(datasets.len(), 2);
        assert_eq!(synthetic_entries(&datasets[0]), Some(1));
        assert_eq!(synthetic_entries(&datasets[1]), Some(9));
    }

    #[test]
    fn resolved_remote_format_only_fills_the_matching_omitted_field() {
        let source = "https://example.invalid/source.jsonl?Signature=private#sha256=abc";
        let base: Dataset = serde_json::from_value(serde_json::json!({
            "type": "file", "path": source, "system_prompt": "authored prompt",
            "sampling": "sequential", "random_seed": 42, "options": {"block_size": 16},
            "resolved_version": "version", "resolved_sha256": "digest"
        }))
        .expect("authored file fields");
        let derived = SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::ResolvedRemoteFormat {
                source: source.to_owned(),
                format: "weka_trace".to_owned(),
            },
        };
        let mut fields = BTreeSet::from(["datasets.0.path".to_owned()]);
        derived.authored_paths(&mut fields);
        assert_eq!(
            fields,
            BTreeSet::from(["datasets.0.path".to_owned(), "datasets.0.format".to_owned()]),
            "discovery must carry the format without replacing source metadata"
        );
        let mut plan = PartialCanonicalPlan::from_config_v2(testing_run());
        plan.apply_derived(
            "remote manifest file format",
            CanonicalOverlay::Dataset(derived),
        );
        assert_eq!(
            plan.cli_flags().count(),
            0,
            "discovery must not forge a CLI flag"
        );
        for (target, authored_format, expected_format) in [
            (source, None, Some("weka_trace")),
            ("https://example.invalid/other.jsonl", None, None),
            (source, Some("mooncake_trace"), Some("mooncake_trace")),
            ("local.jsonl", None, None),
        ] {
            let mut original = base.clone();
            let Dataset::File(file) = &mut original else {
                panic!("unexpected test case")
            };
            file.path = Some(target.to_owned());
            file.format = authored_format.map(str::to_owned);
            let mut expected = original.clone();
            let Dataset::File(file) = &mut expected else {
                panic!("unexpected test case")
            };
            file.format = expected_format.map(str::to_owned);
            let authored = PartialDatasets {
                config: Some(vec![original]),
                overlays: vec![SelectedDatasetOverlay {
                    selector: DatasetSelector::Only,
                    overlay: DatasetOverlay::ResolvedRemoteFormat {
                        source: source.to_owned(),
                        format: "weka_trace".to_owned(),
                    },
                }],
                ..PartialDatasets::default()
            };
            let actual = materialize_datasets(authored, (None, None)).expect("derived format");
            assert_eq!(
                serde_json::to_value(&actual[0]).unwrap(),
                serde_json::to_value(&expected).unwrap(),
                "format inference must preserve every sibling and never cross sources"
            );
        }
    }

    #[test]
    fn coordinate_context_reads_source_bound_discovery_without_authoring_a_format() {
        use crate::resolve::options::canonical_options::dataset::DatasetCliContext;
        use crate::resolve::options::canonical_options::phase::PhaseCliContext;
        let source = "https://example.invalid/source.jsonl";
        for (target, authored, discovered, trace, random_pool, source_paced) in [
            (source, None, "weka_trace", true, false, false),
            (
                "https://example.invalid/other.jsonl",
                None,
                "weka_trace",
                false,
                false,
                false,
            ),
            (
                source,
                Some("single_turn"),
                "weka_trace",
                false,
                false,
                false,
            ),
            (source, None, "random_pool", false, true, false),
            (source, None, "generated_agent", false, false, true),
        ] {
            let mut file: Dataset = serde_json::from_value(serde_json::json!({
                "type":"file", "path":target, "sampling":"sequential", "options":{}
            }))
            .unwrap();
            let Dataset::File(value) = &mut file else {
                panic!("unexpected test case")
            };
            value.format = authored.map(str::to_owned);
            let mut plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
                config: PartialConfig {
                    datasets: PartialDatasets {
                        config: Some(vec![file]),
                        ..Default::default()
                    },
                    ..testing_config()
                },
                ..testing_run()
            });
            plan.apply_derived(
                "dataset context",
                CanonicalOverlay::DatasetCliContext(DatasetCliContext {
                    document_authored: true,
                    ..Default::default()
                }),
            );
            plan.apply_derived(
                "phase context",
                CanonicalOverlay::PhaseCliContext(PhaseCliContext::default()),
            );
            plan.apply_derived(
                "remote manifest file format",
                CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    selector: DatasetSelector::Only,
                    overlay: DatasetOverlay::ResolvedRemoteFormat {
                        source: source.to_owned(),
                        format: discovered.to_owned(),
                    },
                }),
            );
            assert_eq!(plan.cli_flags().count(), 0);
            let run = plan.apply_operation_stack_section().unwrap();
            let context = run.config.datasets.cli.context.as_ref().unwrap();
            assert_eq!(
                context.selected_trace_synthesis, trace,
                "{target} / {authored:?} / {discovered}"
            );
            assert_eq!(context.selected_sampler_trace, trace);
            assert_eq!(context.config_random_pool, random_pool);
            assert_eq!(
                run.config
                    .phases
                    .cli
                    .context
                    .as_ref()
                    .unwrap()
                    .source_paced_dataset,
                source_paced
            );
            let [Dataset::File(raw)] = run.config.datasets.config.as_deref().unwrap() else {
                panic!("unexpected test case")
            };
            assert_eq!(
                raw.format.as_deref(),
                authored,
                "policy must not rewrite the authored node"
            );
            assert_eq!(raw.path.as_deref(), Some(target));
        }
    }

    #[test]
    fn coordinate_context_does_not_carry_discovery_across_source_replacement() {
        use crate::resolve::options::canonical_options::dataset::DatasetCliContext;
        let source = "https://example.invalid/source.jsonl";
        let file = |path: &str, format: Option<&str>| {
            serde_json::from_value(serde_json::json!({
                "type":"file", "path":path, "format":format, "sampling":"sequential", "options":{}
            }))
            .unwrap()
        };
        for replace_after in [false, true] {
            let mut plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
                config: PartialConfig {
                    datasets: PartialDatasets {
                        config: Some(vec![file(source, None)]),
                        ..Default::default()
                    },
                    ..testing_config()
                },
                ..testing_run()
            });
            plan.apply_derived(
                "dataset context",
                CanonicalOverlay::DatasetCliContext(DatasetCliContext {
                    document_authored: true,
                    ..Default::default()
                }),
            );
            let discovery = DatasetOverlay::ResolvedRemoteFormat {
                source: source.to_owned(),
                format: "weka_trace".to_owned(),
            };
            let replacement = DatasetOverlay::Replace(file(
                "https://example.invalid/other.jsonl",
                Some("single_turn"),
            ));
            let operations = if replace_after {
                [discovery, replacement]
            } else {
                [replacement, discovery]
            };
            for overlay in operations {
                plan.apply_derived(
                    "source-bound policy",
                    CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                        selector: DatasetSelector::Only,
                        overlay,
                    }),
                );
            }
            let run = plan.apply_operation_stack_section().unwrap();
            let context = run.config.datasets.cli.context.as_ref().unwrap();
            assert!(
                !context.selected_trace_synthesis,
                "replacement order {replace_after}"
            );
            assert!(!context.selected_sampler_trace);
        }
    }

    #[test]
    fn coordinate_cli_replay_recomputes_trace_synthesis_seed_policy() {
        let run_with_dataset = |dataset: Dataset| PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![dataset]),
                    ..PartialDatasets::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let base = serde_json::from_value(serde_json::json!({
            "type": "file",
            "format": "single_turn",
            "records": [{"turns": [{"raw_token_ids": [1]}]}],
            "sampling": "sequential",
            "options": {}
        }))
        .expect("valid base dataset");
        let trace = serde_json::from_value(serde_json::json!({
            "type": "file",
            "format": "mooncake_trace",
            "records": [{"turns": [{"raw_token_ids": [1]}]}],
            "sampling": "sequential",
            "options": {},
            "synthesis": {}
        }))
        .expect("valid trace coordinate");
        let mut base_plan = PartialCanonicalPlan::from_config_v2(run_with_dataset(base));
        base_plan.apply_derived(
            "dataset CLI context",
            CanonicalOverlay::DatasetCliContext(
                crate::resolve::options::canonical_options::dataset::DatasetCliContext {
                    document_authored: true,
                    random_seed: Some(Some(42)),
                    selected_file: true,
                    ..Default::default()
                },
            ),
        );
        base_plan.apply_derived(
            "phase CLI context",
            CanonicalOverlay::PhaseCliContext(
                crate::resolve::options::canonical_options::phase::PhaseCliContext::default(),
            ),
        );

        let request = base_plan
            .reapply_cli_overlays_to(run_with_dataset(trace))
            .into_request()
            .expect("the trace coordinate inherits the CLI seed policy");
        let Dataset::File(dataset) = &request.run.cfg.datasets.as_ref().expect("dataset")[0] else {
            panic!("expected the trace file dataset")
        };
        assert_eq!(
            dataset
                .synthesis
                .as_ref()
                .and_then(|synthesis| synthesis.get("t_star_random_seed"))
                .and_then(Value::as_u64),
            Some(42)
        );
    }

    #[test]
    fn output_length_overlay_applies_to_the_selected_file_dataset() {
        let file = serde_json::from_value(serde_json::json!({
            "type": "file",
            "records": [{"turns": [{"raw_token_ids": [1]}]}],
            "sampling": "sequential",
            "options": {}
        }))
        .expect("valid file dataset");
        let authored = PartialDatasets {
            config: Some(vec![file]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::OutputLength(Some(Distribution {
                    mean: Some(2.0),
                    stddev: Some(0.0),
                    ..Distribution::default()
                })),
            }],
            ..PartialDatasets::default()
        };

        let datasets =
            materialize_datasets(authored, (None, None)).expect("file output length resolves");
        let Dataset::File(file) = &datasets[0] else {
            panic!("expected file dataset")
        };
        assert_eq!(file.osl.as_ref().and_then(|osl| osl.mean), Some(2.0));
    }

    #[test]
    fn block_size_overlay_reaches_the_authored_dataset_kind() {
        // A hash-id file trace carries the block granularity on the loader
        // option bag (where the CLI-only fill writes it).
        let file = serde_json::from_value(serde_json::json!({
            "type": "file",
            "format": "mooncake_trace",
            "records": [{"turns": [{"raw_token_ids": [1]}]}],
            "sampling": "sequential",
            "options": {}
        }))
        .expect("valid file dataset");
        let authored = PartialDatasets {
            config: Some(vec![file]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::PromptBlockSize(64),
            }],
            ..PartialDatasets::default()
        };
        let datasets =
            materialize_datasets(authored, (None, None)).expect("file block size resolves");
        let Dataset::File(file) = &datasets[0] else {
            panic!("expected file dataset")
        };
        assert_eq!(file.options.get("block_size"), Some(&serde_json::json!(64)));

        // A synthetic item carries it on `prompts.block_size`.
        let authored = PartialDatasets {
            config: Some(vec![synthetic_dataset(1)]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::PromptBlockSize(64),
            }],
            ..PartialDatasets::default()
        };
        let datasets =
            materialize_datasets(authored, (None, None)).expect("synthetic block size resolves");
        let Dataset::Synthetic(synthetic) = &datasets[0] else {
            panic!("expected synthetic dataset")
        };
        assert_eq!(synthetic.prompts.block_size, Some(64));
    }

    #[test]
    fn sequence_distribution_overlay_reaches_the_authored_synthetic_dataset() {
        let authored = PartialDatasets {
            config: Some(vec![synthetic_dataset(1)]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::SyntheticSequenceDistribution(
                    "128,64:50;256,32:50".to_owned(),
                ),
            }],
            ..PartialDatasets::default()
        };
        let datasets =
            materialize_datasets(authored, (None, None)).expect("sequence distribution resolves");
        let Dataset::Synthetic(synthetic) = &datasets[0] else {
            panic!("expected synthetic dataset")
        };
        let entries = synthetic
            .prompts
            .sequence_distribution
            .as_ref()
            .expect("sequence distribution authored");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].probability, 50.0);
        assert_eq!(entries[1].probability, 50.0);
    }

    #[test]
    fn sequence_distribution_overlay_refuses_an_authored_file_dataset() {
        let file = serde_json::from_value(serde_json::json!({
            "type": "file",
            "records": [{"turns": [{"raw_token_ids": [1]}]}],
            "sampling": "sequential",
            "options": {}
        }))
        .expect("valid authored file dataset");
        let authored = PartialDatasets {
            config: Some(vec![file]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::SyntheticSequenceDistribution("32,8:100".to_owned()),
            }],
            ..PartialDatasets::default()
        };
        let message = materialize_datasets(authored, (None, None))
            .expect_err("--seq-dist cannot reshape an authored file dataset")
            .to_string();
        assert!(
            message.contains("dataset[0]: --seq-dist is only supported by a synthetic dataset"),
            "{message}"
        );
    }

    #[test]
    fn merge_length_overlay_composes_field_wise() {
        let fixed = |value: f64| Distribution {
            value: Some(value),
            ..Distribution::default()
        };

        // A lone mean flag rewrites the scalar shorthand and materializes the
        // engine-required stddev 0.0.
        let mut target = fixed(512.0);
        merge_length_overlay(
            &mut target,
            Distribution {
                mean: Some(256.0),
                ..Distribution::default()
            },
        );
        assert_eq!(
            target,
            Distribution {
                mean: Some(256.0),
                stddev: Some(0.0),
                ..Distribution::default()
            }
        );

        // A lone stddev flag rewrites the shorthand mean and wins the fill.
        let mut target = fixed(512.0);
        merge_length_overlay(
            &mut target,
            Distribution {
                stddev: Some(25.0),
                ..Distribution::default()
            },
        );
        assert_eq!(
            target,
            Distribution {
                mean: Some(512.0),
                stddev: Some(25.0),
                ..Distribution::default()
            }
        );

        // A mean write onto a parametric target preserves the authored stddev.
        let mut target = Distribution {
            mean: Some(512.0),
            stddev: Some(10.0),
            ..Distribution::default()
        };
        merge_length_overlay(
            &mut target,
            Distribution {
                mean: Some(256.0),
                ..Distribution::default()
            },
        );
        assert_eq!(
            target,
            Distribution {
                mean: Some(256.0),
                stddev: Some(10.0),
                ..Distribution::default()
            }
        );

        // An overlay carrying both fields is equivalent to replacement.
        let mut target = Distribution {
            mean: Some(512.0),
            stddev: Some(10.0),
            ..Distribution::default()
        };
        merge_length_overlay(
            &mut target,
            Distribution {
                mean: Some(256.0),
                stddev: Some(3.0),
                ..Distribution::default()
            },
        );
        assert_eq!(
            target,
            Distribution {
                mean: Some(256.0),
                stddev: Some(3.0),
                ..Distribution::default()
            }
        );
    }

    /// Carried rankings shaped like a decoded plan: a parametric passages
    /// distribution, a parametric passage-token distribution, and a scalar
    /// query-token shorthand.
    fn carried_rankings() -> Rankings {
        Rankings {
            passages: Distribution {
                mean: Some(40.0),
                stddev: Some(5.0),
                ..Distribution::default()
            },
            passage_tokens: Distribution {
                mean: Some(200.0),
                stddev: Some(8.0),
                ..Distribution::default()
            },
            query_tokens: Distribution {
                value: Some(48.0),
                ..Distribution::default()
            },
        }
    }

    fn dataset_with_rankings(rankings: Rankings) -> Dataset {
        let mut dataset = default_dataset();
        let Dataset::Synthetic(value) = &mut dataset else {
            panic!("unexpected test case")
        };
        value.rankings = Some(rankings);
        dataset
    }

    /// A sparse rankings overlay carrying only a passages stddev, the shape a
    /// lone `--rankings-passages-stddev` flag must produce.
    fn lone_passages_stddev_overlay() -> DatasetOverlay {
        DatasetOverlay::SyntheticRankings(Rankings {
            passages: Distribution {
                stddev: Some(2.0),
                ..Distribution::default()
            },
            passage_tokens: Distribution::default(),
            query_tokens: Distribution::default(),
        })
    }

    /// A lone `--rankings-passages-stddev` over carried rankings must widen the
    /// carried passages mean and leave the untouched sub-distributions alone:
    /// the oracle's `_build_rankings` emits a sparse per-field dict that
    /// deep-merges onto the config block (pinned ai-dynamo/aiperf @ 62510dc2b).
    #[test]
    fn rankings_overlay_merges_field_wise_into_carried_rankings() {
        let authored = PartialDatasets {
            config: Some(vec![dataset_with_rankings(carried_rankings())]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: lone_passages_stddev_overlay(),
            }],
            ..PartialDatasets::default()
        };

        let datasets =
            materialize_datasets(authored, (None, None)).expect("rankings overlay resolves");
        let Dataset::Synthetic(value) = &datasets[0] else {
            panic!("expected synthetic dataset")
        };
        let rankings = value.rankings.as_ref().expect("rankings survive");
        assert_eq!(rankings.passages.mean, Some(40.0));
        assert_eq!(rankings.passages.stddev, Some(2.0));
        assert_eq!(rankings.passage_tokens.mean, Some(200.0));
        assert_eq!(rankings.passage_tokens.stddev, Some(8.0));
        assert_eq!(rankings.query_tokens.value, Some(48.0));
    }

    /// The mirror image: a lone `--rankings-passages-mean` must not clobber a
    /// carried passages stddev.
    #[test]
    fn rankings_overlay_mean_preserves_a_carried_stddev() {
        let authored = PartialDatasets {
            config: Some(vec![dataset_with_rankings(carried_rankings())]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::SyntheticRankings(Rankings {
                    passages: Distribution {
                        mean: Some(50.0),
                        ..Distribution::default()
                    },
                    passage_tokens: Distribution::default(),
                    query_tokens: Distribution::default(),
                }),
            }],
            ..PartialDatasets::default()
        };

        let datasets =
            materialize_datasets(authored, (None, None)).expect("rankings overlay resolves");
        let Dataset::Synthetic(value) = &datasets[0] else {
            panic!("expected synthetic dataset")
        };
        let rankings = value.rankings.as_ref().expect("rankings survive");
        assert_eq!(rankings.passages.mean, Some(50.0));
        assert_eq!(rankings.passages.stddev, Some(5.0));
    }

    /// With no carried rankings, a lone flag widens the plan defaults, which
    /// mirror the Python oracle's `RankingsConfig` fixed-form defaults
    /// (62510dc2b) and the engine's
    /// `SyntheticRankingsConfig::default`.
    #[test]
    fn rankings_overlay_over_absent_rankings_widens_the_plan_defaults() {
        let authored = PartialDatasets {
            config: Some(vec![synthetic_dataset(4)]),
            overlays: vec![SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: lone_passages_stddev_overlay(),
            }],
            ..PartialDatasets::default()
        };

        let datasets =
            materialize_datasets(authored, (None, None)).expect("rankings overlay resolves");
        let Dataset::Synthetic(value) = &datasets[0] else {
            panic!("expected synthetic dataset")
        };
        let rankings = value.rankings.as_ref().expect("rankings materialized");
        assert_eq!(rankings.passages.mean, Some(10.0));
        assert_eq!(rankings.passages.stddev, Some(2.0));
        assert!(rankings.passages.value.is_none());
        assert_eq!(rankings.passage_tokens.value, Some(128.0));
        assert_eq!(rankings.query_tokens.value, Some(32.0));
    }

    #[test]
    fn ambiguous_dataset_operation_is_rejected_without_broadcasting() {
        let base = PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![synthetic_dataset(1), synthetic_dataset(2)]),
                    ..PartialDatasets::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let mut plan = PartialCanonicalPlan::from_config_v2(base);
        plan.apply_overlay(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::Entries(Some(9), None),
        }));

        let error = plan.into_request().expect_err("selector is ambiguous");
        assert!(error.to_string().contains("ambiguous across 2 nodes"));
    }

    #[test]
    fn selected_phase_overlay_preserves_other_phase_nodes_and_fields() {
        let mut warmup = phase("warmup", PhaseRole::Warmup, 1);
        warmup.common.exclude_from_results = true;
        let base = PartialCanonicalRun {
            config: PartialConfig {
                phases: PartialPhases {
                    config: Some(vec![warmup, phase("profile-a", PhaseRole::Profiling, 2)]),
                    ..PartialPhases::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let mut plan = PartialCanonicalPlan::from_config_v2(base);
        plan.apply_overlay(CanonicalOverlay::Phase(SelectedPhaseOverlay {
            selector: PhaseSelector::Name("profile-a".to_owned()),
            overlay: PhaseOverlay::Requests(Some(17)),
        }));

        let request = plan.into_request().expect("selected phase resolves");
        let phases = request.run.cfg.phases.expect("phases");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].common.name, "warmup");
        assert!(phases[0].common.exclude_from_results);
        assert_eq!(phases[1].common.requests, Some(17));
        assert!(matches!(
            phases[1].kind,
            PhaseKind::Concurrency { concurrency: 2 }
        ));
    }

    #[test]
    fn configured_clustered_arrival_overlays_preserve_shape_series_and_warmup_isolation() {
        use crate::resolve::options::canonical_options::phase::{
            ArrivalParameters, PartialPhase, PhaseCliContext, PhaseCliLayer, arrival_kind,
        };
        for pattern in ["neyman_scott", "bartlett_lewis", "cox"] {
            for has_series in [false, true] {
                let parameters = if pattern == "cox" {
                    ArrivalParameters {
                        intensity_shape: Some(3.0),
                        intensity_interval: Some(4.0),
                        ..Default::default()
                    }
                } else {
                    ArrivalParameters {
                        cluster_size: Some(3.0),
                        cluster_span: Some(4.0),
                        ..Default::default()
                    }
                };
                let mut profiling = phase("profiling", PhaseRole::Profiling, 2);
                profiling.kind = arrival_kind(pattern, 12.0, Some(2), None, parameters).unwrap();
                if has_series {
                    profiling.common.rate_series = Some(
                        serde_json::from_value(serde_json::json!({
                            "points": [{"time_s": 0, "qps": 12}, {"time_s": 1, "qps": 20}]
                        }))
                        .unwrap(),
                    );
                }
                let mut warmup = profiling.clone();
                warmup.common.name = "warmup".to_owned();
                warmup.common.kind = Some(PhaseRole::Warmup);
                warmup.common.exclude_from_results = true;
                let mut profile_cli = PartialPhase::default();
                let mut warmup_cli = PartialPhase::default();
                if !has_series {
                    profile_cli.rate = AuthoredValue::Explicit(30.0);
                }
                warmup_cli.rate = AuthoredValue::Explicit(6.0);
                if pattern == "cox" {
                    profile_cli.intensity_interval = AuthoredValue::Explicit(0.5);
                    warmup_cli.intensity_shape = AuthoredValue::Explicit(2.0);
                } else {
                    profile_cli.cluster_span = AuthoredValue::Explicit(0.5);
                    warmup_cli.cluster_size = AuthoredValue::Explicit(2.0);
                }
                let values = materialize_phases(
                    PartialPhases {
                        config: Some(vec![warmup, profiling]),
                        cli: PhaseCliLayer {
                            profiling: profile_cli,
                            warmup: warmup_cli,
                            context: Some(PhaseCliContext::default()),
                        },
                        ..Default::default()
                    },
                    &mut CountingDetector::default(),
                    &mut Vec::new(),
                    None,
                    None,
                    true,
                )
                .expect("configured shape overlays materialize");
                let warmup = serde_json::to_value(&values[0]).unwrap();
                let profile = serde_json::to_value(&values[1]).unwrap();
                let (shape, span) = if pattern == "cox" {
                    ("intensity_shape", "intensity_interval")
                } else {
                    ("cluster_size", "cluster_span")
                };
                assert_eq!(profile["type"], pattern);
                assert_eq!(profile[shape], 3.0);
                assert_eq!(profile[span], 0.5);
                assert_eq!(profile["rate"], if has_series { 12.0 } else { 30.0 });
                assert_eq!(values[1].common.rate_series.is_some(), has_series);
                assert_eq!(warmup["type"], pattern);
                assert_eq!(warmup[shape], 2.0);
                assert_eq!(warmup[span], 4.0);
                assert_eq!(warmup["rate"], 6.0);
            }
        }
    }

    /// Oracle `infer_legacy_phase_kind`: scenario
    /// timing-mode/duration defaulting classifies the profiling role through
    /// the same exact, case-sensitive canonical-name inference as the aligned
    /// validators — a case-variant name with no kind stays kindless and
    /// inherits nothing, matching `profile.rs::apply_scenario_timing_mode`
    /// and the runtime scenario-lock validator on the same input.
    #[test]
    fn scenario_defaults_skip_case_variant_kindless_phases() {
        let spec = crate::agentx::scenario::inferencex_agentx_mvp();
        let mut case_variant = default_phase();
        case_variant.common.name = "Profiling".to_owned();
        let exact_canonical = default_phase();
        let typed = phase("main", PhaseRole::Profiling, 1);

        let phases = materialize_phases(
            PartialPhases {
                config: Some(vec![case_variant, exact_canonical, typed]),
                ..PartialPhases::default()
            },
            &mut CountingDetector::default(),
            &mut Vec::new(),
            Some(&spec),
            None,
            false,
        )
        .expect("phases materialize");

        // The kindless case-variant name resolves to no role: the scenario
        // stamps nothing on it.
        assert_eq!(phases[0].common.name, "Profiling");
        assert_eq!(phases[0].common.timing_mode, None);
        assert_eq!(phases[0].common.duration, None);
        assert_eq!(phases[0].common.grace_period, None);
        // The kindless canonical name and the explicitly kind-typed phase
        // resolve to the profiling role and inherit the scenario defaults.
        for phase in &phases[1..] {
            assert_eq!(phase.common.timing_mode.as_deref(), Some("agentic_replay"));
            assert_eq!(phase.common.duration, Some(1800.0));
            assert_eq!(phase.common.grace_period, Some(30.0));
        }
    }

    #[test]
    fn scenario_duration_grace_defaults_preserve_authored_values() {
        let spec = crate::agentx::scenario::inferencex_agentx_mvp();
        for (duration, grace, expected_duration, expected_grace) in [
            (None, None, Some(1800.0), Some(30.0)),
            (None, Some(0.0), Some(1800.0), Some(0.0)),
            (None, Some(12.0), Some(1800.0), Some(12.0)),
            (Some(900.0), None, Some(900.0), None),
            (Some(900.0), Some(12.0), Some(900.0), Some(12.0)),
        ] {
            let mut profiling = default_phase();
            profiling.common.duration = duration;
            profiling.common.grace_period = grace;
            let phases = materialize_phases(
                PartialPhases {
                    config: Some(vec![profiling]),
                    ..PartialPhases::default()
                },
                &mut CountingDetector::default(),
                &mut Vec::new(),
                Some(&spec),
                None,
                false,
            )
            .expect("scenario phase materializes");
            assert_eq!(phases[0].common.duration, expected_duration);
            assert_eq!(phases[0].common.grace_period, expected_grace);
        }
    }

    #[test]
    fn explicit_streams_do_not_materialize_a_default_dataset() {
        let mut run = testing_run();
        run.config.dataset_streams.config = Some(dataset_streams());
        run.config.shadow_replay.config = Some(shadow_replay());

        let request = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect("streaming resource resolves");
        assert!(request.run.cfg.datasets.is_none());
        assert!(request.run.cfg.dataset_streams.is_some());
        assert!(request.run.cfg.shadow_replay.is_some());
    }

    #[test]
    fn sketch_metrics_suppresses_per_record_artifacts_after_all_overlays() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::MetricsField(MetricsOverlay::Field(
            MetricsOp::Sketch(true),
        )));
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));

        let request = plan.into_request().expect("sketch run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.records_path.is_none());
        assert!(artifacts.records_csv_path.is_none());
        assert!(artifacts.records_parquet_path.is_none());
        assert!(artifacts.raw_path.is_none());
        assert!(artifacts.outputs_path.is_none());
        assert!(!artifacts.trace);
    }

    #[test]
    fn raw_export_level_implies_outputs_json_by_default() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));

        let request = plan.into_request().expect("raw run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(
            artifacts.raw_path.as_deref(),
            Some("profile_export_raw.jsonl")
        );
        assert_eq!(artifacts.outputs_path.as_deref(), Some("outputs.json"));
    }

    #[test]
    fn profile_export_prefix_sets_the_export_stem_and_renames_present_paths() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ProfileExportPrefix(
                "bench.jsonl".to_owned(),
                "--profile-export-prefix",
            ),
        ));

        let request = plan.into_request().expect("prefixed run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(artifacts.export_stem.as_deref(), Some("bench"));
        assert_eq!(artifacts.records_path.as_deref(), Some("bench.jsonl"));
    }

    #[test]
    fn empty_export_prefix_follows_oracle_layering_semantics() {
        let base = || PartialCanonicalRun {
            yaml_operations: vec![(
                "benchmark.artifacts.prefix",
                CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ConfigProfileExportPrefix(
                    "bench".to_owned(),
                    "benchmark.artifacts.prefix",
                )),
            )],
            ..testing_run()
        };

        let mut yaml_plan = PartialCanonicalPlan::from_config_v2(base());
        yaml_plan.apply_derived(
            "derived CLI-layer overlay",
            CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ConfigProfileExportPrefix(
                String::new(),
                "benchmark.artifacts.prefix",
            )),
        );
        let artifacts = yaml_plan
            .into_request()
            .expect("an empty Config-v2 prefix restores the default filenames")
            .run
            .cfg
            .artifacts
            .expect("artifacts");
        assert_eq!(artifacts.export_stem, None);
        assert_eq!(
            artifacts.records_path.as_deref(),
            Some("profile_export.jsonl")
        );

        let mut cli_plan = PartialCanonicalPlan::from_config_v2(base());
        cli_plan.apply_flag(
            "--profile-export-prefix",
            CanonicalOverlay::ArtifactsField(ArtifactsOverlay::ProfileExportPrefix(
                String::new(),
                "--profile-export-prefix",
            )),
        );
        let artifacts = cli_plan
            .into_request()
            .expect("an empty CLI Path becomes the literal stem '.'")
            .run
            .cfg
            .artifacts
            .expect("artifacts");
        assert_eq!(artifacts.export_stem.as_deref(), Some("."));
        assert_eq!(artifacts.records_path.as_deref(), Some("..jsonl"));
    }

    #[test]
    fn profile_export_prefix_normalization_accepts_a_space_bearing_stem() {
        // A space is not a path separator, so the authoring boundary accepts it
        // and the runtime writes `my bench.json`. Every reader that resolves
        // the summary by the recorded prefix must therefore accept it too.
        assert_eq!(
            normalize_profile_export_prefix("my bench", "--profile-export-prefix").unwrap(),
            "my bench"
        );
    }

    #[test]
    fn reduce_absolute_export_prefix_keeps_only_the_file_name() {
        // Oracle `build_artifacts` (`_converter_runtime.py`): `p.name if
        // p.is_absolute() else str(p)`. The CLI overlay applies this before
        // the shared fold, so an absolute `--profile-export-prefix` names a
        // file inside the run's artifact directory rather than escaping it.
        let absolute = std::env::temp_dir().join("bench");
        assert!(absolute.is_absolute(), "{absolute:?} must be absolute");
        let authored = absolute.to_str().expect("utf-8 temp path");
        assert_eq!(reduce_absolute_export_prefix(authored), "bench");

        // The suffix-stripping rule then applies to the reduced file name.
        let absolute = std::env::temp_dir().join("bench_raw.jsonl");
        let authored = absolute.to_str().expect("utf-8 temp path");
        assert_eq!(
            normalize_profile_export_prefix(
                &reduce_absolute_export_prefix(authored),
                "--profile-export-prefix"
            )
            .unwrap(),
            "bench"
        );

        // A relative prefix passes through unchanged.
        assert_eq!(reduce_absolute_export_prefix("bench"), "bench");
        assert_eq!(reduce_absolute_export_prefix("sub/bench"), "sub/bench");

        // A root-only prefix has no file name and passes through, so the stem
        // rules still report the empty stem.
        assert_eq!(reduce_absolute_export_prefix("/"), "/");
        assert!(normalize_profile_export_prefix("/", "--profile-export-prefix").is_err());
    }

    #[test]
    fn profile_export_prefix_normalization_still_refuses_a_relative_path() {
        // Only the absolute form reduces, and only on the CLI overlay. A
        // relative path-bearing prefix is still refused by the shared fold, so
        // the stem can never name a file outside the run's artifact directory.
        assert!(normalize_profile_export_prefix("sub/bench", "--profile-export-prefix").is_err());
        assert!(normalize_profile_export_prefix("../bench", "--profile-export-prefix").is_err());
    }

    #[test]
    fn cli_absolute_export_prefix_sets_the_export_stem() {
        // The CLI overlay reduces an absolute prefix to its file name before
        // the shared fold, so the command line the oracle runs resolves here.
        let absolute = std::env::temp_dir().join("bench");
        let authored = absolute.to_str().expect("utf-8 temp path").to_owned();
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ProfileExportPrefix(authored, "--profile-export-prefix"),
        ));

        let request = plan
            .into_request()
            .expect("an absolute CLI-prefixed run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(artifacts.export_stem.as_deref(), Some("bench"));
    }

    #[test]
    fn config_v2_absolute_export_prefix_is_still_rejected() {
        // The oracle's absolute-prefix reduction applies only to CLI
        // conversion, so a Config-v2 `artifacts.prefix` is not reduced. The
        // oracle accepts it and writes outside the artifact directory; native
        // deliberately keeps the shared fold's fail-closed rejection.
        let absolute = std::env::temp_dir().join("bench");
        let authored = absolute.to_str().expect("utf-8 temp path").to_owned();
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ConfigProfileExportPrefix(authored, "artifacts.prefix"),
        ));

        let error = plan
            .into_request()
            .expect_err("a Config-v2 absolute prefix must stay rejected");
        assert!(
            format!("{error:#}").contains("artifacts.prefix must be a relative file stem"),
            "{error:#}"
        );
    }

    #[test]
    fn profile_export_prefix_normalization_trims_a_trailing_dot_or_separator() {
        // The runtime trims trailing `.`/`/`/`\` before validating, so `foo.`
        // and `foo/` both resolve to the stem `foo` and the summary is
        // `foo.json`. A reader that skipped the trim would look for `foo..json`.
        assert_eq!(
            normalize_profile_export_prefix("foo.", "--profile-export-prefix").unwrap(),
            "foo"
        );
        assert_eq!(
            normalize_profile_export_prefix("foo/", "--profile-export-prefix").unwrap(),
            "foo"
        );
        assert_eq!(
            normalize_profile_export_prefix("bench_raw.jsonl", "--profile-export-prefix").unwrap(),
            "bench"
        );
    }

    #[test]
    fn profile_export_prefix_normalization_rejects_path_bearing_and_empty_stems() {
        for rejected in ["", ".", "/", "\\", "..", "a/b", "a\\b", "a..b"] {
            assert!(
                normalize_profile_export_prefix(rejected, "--profile-export-prefix").is_err(),
                "{rejected:?} must be rejected"
            );
        }
        // The authoring rejection also covers control characters (the rule set
        // is the union of what it replaced, matching `Artifacts::validate_outer`
        // and the exporter's `summary_base`), so the boundary wrapper pins it
        // here and not only at the `results-layout` unit level.
        for rejected in ["a\nb", "a\tb", "a\u{7}b", "a\u{0}b", "a\u{7f}b"] {
            let error = normalize_profile_export_prefix(rejected, "--profile-export-prefix")
                .expect_err("a control character must be rejected");
            assert_eq!(
                format!("{error:#}"),
                "--profile-export-prefix must be a relative file stem",
                "{rejected:?} must be rejected naming the authoring knob"
            );
        }
    }

    #[test]
    fn profile_export_prefix_survives_a_later_summary_export_level() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ProfileExportPrefix("bench".to_owned(), "--profile-export-prefix"),
        ));
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("summary".to_owned()),
        ));

        let request = plan.into_request().expect("summary run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.records_path.is_none());
        assert_eq!(
            artifacts.export_stem.as_deref(),
            Some("bench"),
            "the stem must survive the summary level nulling the records paths"
        );
    }

    #[test]
    fn config_authored_prefix_survives_a_later_records_export_level() {
        // Config-v2 `artifacts.prefix` folds as a config-sourced overlay before
        // any CLI overlay, so the CLI `--export-level records` arm runs AFTER
        // the prefix renamed the records path. The level arms assign derived
        // default names and must re-derive them from the authored stem —
        // the oracle keys every export name off `ArtifactsConfig._base()`, so
        // the records file is `<stem>.jsonl`, never the literal default.
        let mut run = testing_run();
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::ConfigProfileExportPrefix(
                "bench".to_owned(),
                "artifacts.prefix",
            ));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("records".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(artifacts.export_stem.as_deref(), Some("bench"));
        assert_eq!(artifacts.records_path.as_deref(), Some("bench.jsonl"));
        assert!(artifacts.raw_path.is_none());
    }

    #[test]
    fn config_authored_prefix_survives_a_later_raw_export_level() {
        let mut run = testing_run();
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::ConfigProfileExportPrefix(
                "bench".to_owned(),
                "artifacts.prefix",
            ));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(artifacts.export_stem.as_deref(), Some("bench"));
        assert_eq!(artifacts.records_path.as_deref(), Some("bench.jsonl"));
        assert_eq!(artifacts.raw_path.as_deref(), Some("bench_raw.jsonl"));
        assert_eq!(
            artifacts.outputs_path.as_deref(),
            Some("bench_outputs.json")
        );
    }

    #[test]
    fn cli_export_level_before_a_cli_prefix_still_unifies_the_family() {
        // CLI-only push order is level first, prefix second (profile.rs), so
        // the prefix arm renames whatever the level arm assigned. This locks
        // that order's behavior byte-for-byte.
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("records".to_owned()),
        ));
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ProfileExportPrefix("bench".to_owned(), "--profile-export-prefix"),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(artifacts.export_stem.as_deref(), Some("bench"));
        assert_eq!(artifacts.records_path.as_deref(), Some("bench.jsonl"));
    }

    #[test]
    fn export_level_without_a_prefix_uses_default_names() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.export_stem.is_none());
        assert_eq!(
            artifacts.records_path.as_deref(),
            Some("profile_export.jsonl")
        );
        assert_eq!(
            artifacts.raw_path.as_deref(),
            Some("profile_export_raw.jsonl")
        );
        assert_eq!(artifacts.outputs_path.as_deref(), Some("outputs.json"));
    }

    #[test]
    fn config_authored_outputs_false_survives_a_later_raw_export_level() {
        let mut run = testing_run();
        run.config.artifacts.config = Some(Artifacts {
            raw_path: Some("profile_export_raw.jsonl".to_owned()),
            ..default_artifacts()
        });
        // The Config-v2 parse pushes this explicitness marker before any CLI
        // overlay; `materialize_artifacts` must then refuse to let the raw
        // implication re-enable outputs.
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::OutputsJson(false));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.outputs_path.is_none());
        assert_eq!(
            artifacts.raw_path.as_deref(),
            Some("profile_export_raw.jsonl")
        );
    }

    /// A config-authored `artifacts.raw: true` implies `outputs.json`
    /// (`_apply_raw_implies_outputs_json`), but a later CLI export level that
    /// downgrades the level also downgrades `raw` to false, so the oracle
    /// withdraws the implied outputs file. The native level arms only null the
    /// raw path, so `materialize_artifacts` recomputes the implication from the
    /// resolved raw path once every overlay has run.
    #[test]
    fn config_authored_raw_implication_withdraws_outputs_on_a_later_summary_level() {
        let mut run = testing_run();
        // `config_artifacts` resolves a config-authored `raw: true` into both
        // the raw path and the implied outputs path.
        run.config.artifacts.config = Some(Artifacts {
            raw_path: Some("profile_export_raw.jsonl".to_owned()),
            outputs_path: Some("outputs.json".to_owned()),
            ..default_artifacts()
        });
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::Raw(true));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("summary".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.raw_path.is_none());
        assert!(
            artifacts.outputs_path.is_none(),
            "a summary level must withdraw the raw-implied outputs.json"
        );
    }

    #[test]
    fn config_authored_raw_implication_withdraws_outputs_on_a_later_records_level() {
        let mut run = testing_run();
        run.config.artifacts.config = Some(Artifacts {
            raw_path: Some("profile_export_raw.jsonl".to_owned()),
            outputs_path: Some("outputs.json".to_owned()),
            ..default_artifacts()
        });
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::Raw(true));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("records".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(
            artifacts.records_path.as_deref(),
            Some("profile_export.jsonl")
        );
        assert!(artifacts.raw_path.is_none());
        assert!(
            artifacts.outputs_path.is_none(),
            "a records level must withdraw the raw-implied outputs.json"
        );
    }

    /// An explicitly authored `exportOutputsJson: true` is not an implication:
    /// the oracle honors it at any level, so it survives a summary downgrade.
    #[test]
    fn explicit_outputs_flag_survives_a_later_summary_level() {
        let mut run = testing_run();
        run.config.artifacts.config = Some(Artifacts {
            raw_path: Some("profile_export_raw.jsonl".to_owned()),
            outputs_path: Some("outputs.json".to_owned()),
            ..default_artifacts()
        });
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::Raw(true));
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::OutputsJson(true));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("summary".to_owned()),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.raw_path.is_none());
        assert_eq!(artifacts.outputs_path.as_deref(), Some("outputs.json"));
    }

    #[test]
    fn cli_outputs_flag_overrides_config_authored_false_under_raw() {
        let mut run = testing_run();
        run.config.artifacts.config = Some(Artifacts {
            raw_path: Some("profile_export_raw.jsonl".to_owned()),
            ..default_artifacts()
        });
        run.config
            .artifacts_overlays
            .push(ArtifactsOverlay::OutputsJson(false));
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::OutputsJson(true),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert_eq!(artifacts.outputs_path.as_deref(), Some("outputs.json"));
    }

    #[test]
    fn cli_no_outputs_flag_wins_over_the_raw_implication() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::ExportLevel("raw".to_owned()),
        ));
        plan.apply_overlay(CanonicalOverlay::ArtifactsField(
            ArtifactsOverlay::OutputsJson(false),
        ));

        let request = plan.into_request().expect("run resolves");
        let artifacts = request.run.cfg.artifacts.expect("artifacts");
        assert!(artifacts.outputs_path.is_none());
        assert_eq!(
            artifacts.raw_path.as_deref(),
            Some("profile_export_raw.jsonl")
        );
    }

    #[test]
    fn authored_read_idle_default_is_refused_on_non_http_transports() {
        for transport in [Transport::Grpc, Transport::Websocket(Default::default())] {
            for bound in [0.0, 1.0, 300.0] {
                let mut plan = PartialCanonicalPlan::cli_only();
                plan.apply_overlay(CanonicalOverlay::Transport(AuthoredValue::Explicit(
                    transport.clone(),
                )));
                plan.apply_overlay(CanonicalOverlay::Endpoint(EndpointOverlay::Field(
                    crate::resolve::options::canonical_options::endpoint::EndpointOp::ReadIdleTimeout(
                        AuthoredValue::Explicit(bound),
                    ),
                )));
                let error = plan.into_request().unwrap_err().to_string();
                assert!(error.contains("readIdleTimeout"), "{error}");
                let alternative = if matches!(transport, Transport::Websocket(_)) {
                    "stream_idle_timeout_seconds"
                } else {
                    "endpoint.timeout"
                };
                assert!(error.contains(alternative), "{error}");
            }
        }
    }

    #[test]
    fn preparation_detects_auto_once_and_retains_nonserialized_evidence() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply_overlay(CanonicalOverlay::Transport(AuthoredValue::Auto));
        let mut detector = CountingDetector::default();

        let prepared = plan
            .prepare(&mut detector, testing_catalog())
            .expect("auto transport resolves");
        assert_eq!(detector.calls, 1);
        assert!(matches!(
            prepared.request().run.cfg.transport,
            Some(Transport::Grpc)
        ));
        assert_eq!(prepared.detection_evidence().len(), 1);
        let wire = serde_json::to_value(prepared.request()).expect("request serializes");
        assert!(wire.get("detection_evidence").is_none());
        assert!(!wire.to_string().contains("grpc capability"));
    }

    #[test]
    fn concrete_operation_stacks_start_from_the_same_stable_base() {
        let base = PartialCanonicalRun {
            config: PartialConfig {
                phases: PartialPhases {
                    config: Some(vec![phase("profile", PhaseRole::Profiling, 2)]),
                    ..PartialPhases::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let plan = PartialCanonicalPlan::from_config_v2(base);

        let mut first = plan.clone();
        first.apply_static_coordinate(CanonicalOverlay::Phase(SelectedPhaseOverlay {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            overlay: PhaseOverlay::Concurrency(3),
        }));
        first.apply_trial_identity(CanonicalOverlay::Trial(7));
        let first = first.into_request().expect("first concrete run");

        let mut second = plan.clone();
        second.apply_static_coordinate(CanonicalOverlay::Phase(SelectedPhaseOverlay {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            overlay: PhaseOverlay::Concurrency(4),
        }));
        second.apply_trial_identity(CanonicalOverlay::Trial(8));
        let second = second.into_request().expect("second concrete run");
        let base = plan.into_request().expect("unchanged stable base");

        assert_eq!(first.run.trial, 7);
        assert_eq!(second.run.trial, 8);
        assert_eq!(base.run.trial, 0);
        assert!(matches!(
            first.run.cfg.phases.as_deref(),
            Some([Phase {
                kind: PhaseKind::Concurrency { concurrency: 3 },
                ..
            }])
        ));
        assert!(matches!(
            second.run.cfg.phases.as_deref(),
            Some([Phase {
                kind: PhaseKind::Concurrency { concurrency: 4 },
                ..
            }])
        ));
        assert!(matches!(
            base.run.cfg.phases.as_deref(),
            Some([Phase {
                kind: PhaseKind::Concurrency { concurrency: 2 },
                ..
            }])
        ));
    }

    #[test]
    fn materialized_run_identity_is_unique_unless_authored() {
        let plan = PartialCanonicalPlan::cli_only();
        let first = plan.clone().into_request().expect("first run");
        let second = plan.into_request().expect("second run");
        assert_ne!(first.run.benchmark_id, second.run.benchmark_id);
        for run in [first.run, second.run] {
            assert_eq!(run.benchmark_id.len(), 12, "{}", run.benchmark_id);
            assert!(
                run.benchmark_id
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
                "{}",
                run.benchmark_id
            );
        }

        let authored = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            benchmark_id: AuthoredValue::Explicit("producer-run-id".to_owned()),
            ..testing_run()
        });
        for plan in [authored.clone(), authored] {
            assert_eq!(
                plan.into_request().expect("authored run").run.benchmark_id,
                "producer-run-id"
            );
        }
    }

    #[test]
    fn materialized_artifact_dir_is_the_absolute_final_trial_path() {
        let mut plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            artifact_dir: AuthoredValue::Explicit(PathBuf::from("authored-base")),
            ..testing_run()
        });
        let relative = PathBuf::from("not-created/profile_runs/run_0002");
        plan.apply_trial_identity(CanonicalOverlay::ArtifactDir(relative.clone()));
        plan.apply_trial_identity(CanonicalOverlay::Trial(1));
        let run = plan.into_request().expect("relative final trial path").run;
        assert_eq!(
            run.artifact_dir,
            std::env::current_dir().unwrap().join(relative)
        );
        assert!(run.artifact_dir.is_absolute());
        assert_eq!(run.trial, 1);
    }

    #[cfg(unix)]
    #[test]
    fn materialized_artifact_dir_does_not_resolve_dangling_symlinks_or_parents() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(directory.path().join("missing-target"), &link)
            .expect("dangling symlink");
        let path = link.join("..").join("not-created");
        let plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            artifact_dir: AuthoredValue::Explicit(path.clone()),
            ..testing_run()
        });
        let run = plan
            .into_request()
            .expect("no filesystem path resolution")
            .run;
        assert_eq!(run.artifact_dir, path);
        assert!(!run.artifact_dir.exists());
    }

    #[test]
    fn explicit_value_suppresses_auto_detection() {
        let mut run = testing_run();
        run.config.transport = AuthoredValue::Explicit(Transport::Http);
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_overlay(CanonicalOverlay::Transport(AuthoredValue::Auto));
        let mut detector = CountingDetector::default();

        let prepared = plan
            .prepare(&mut detector, testing_catalog())
            .expect("explicit value resolves");
        assert_eq!(detector.calls, 0);
        assert!(matches!(
            prepared.request().run.cfg.transport,
            Some(Transport::Http)
        ));
    }

    #[test]
    fn auto_on_a_non_detectable_field_is_rejected_instead_of_defaulted() {
        let run = PartialCanonicalRun {
            benchmark_id: AuthoredValue::Auto,
            ..testing_run()
        };

        let error = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect_err("benchmark id has no automatic detector");
        assert!(
            error
                .to_string()
                .contains("run.benchmark_id does not support automatic detection")
        );
    }

    #[test]
    fn outer_validation_runs_before_request_is_returned() {
        let run = PartialCanonicalRun {
            benchmark_id: AuthoredValue::Explicit(String::new()),
            ..testing_run()
        };
        let error = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect_err("empty benchmark id is invalid");
        assert!(
            error
                .to_string()
                .contains("validate canonical benchmark run")
        );
    }

    #[test]
    fn cross_field_config_validation_runs_before_request_is_returned() {
        let run = PartialCanonicalRun {
            config: PartialConfig {
                phases: PartialPhases {
                    config: Some(vec![
                        phase("duplicate", PhaseRole::Profiling, 1),
                        phase("DUPLICATE", PhaseRole::Profiling, 1),
                    ]),
                    ..PartialPhases::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };

        let error = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect_err("duplicate phase names are invalid before framing");
        assert!(
            error
                .chain()
                .any(|cause| cause.to_string().contains("duplicate phase name")),
            "{error:?}"
        );
    }

    #[test]
    fn named_profile_registry_validation_runs_before_request_is_returned() {
        // The composed registry's option validation sees the resolved run,
        // named non-default profiles included, before a request is returned.
        // What it rejects is the registry's (unsupported streaming is not
        // rejected at all: it takes the endpoint-owned warn-and-disable
        // fallback); here a stand-in validator refuses whatever it is handed.
        struct RefuseNamedProfiles;

        impl RegistryOptionValidation for RefuseNamedProfiles {
            fn validate_registry_options(
                &self,
                run: &BenchmarkRun,
            ) -> std::result::Result<(), aiperf_core::registry::registry_option::RegistryDiagnostic>
            {
                use aiperf_core::registry::registry_option::{
                    CanonicalOptionId, RegistryCategory, RegistryComponentId, RegistryDiagnostic,
                    RegistryRuleId, RegistrySubject,
                };
                assert!(
                    run.cfg.endpoint_profiles.contains_key("secondary"),
                    "the validator sees the named profile"
                );
                Err(RegistryDiagnostic::new(
                    CanonicalOptionId::new("endpoint.streaming").unwrap(),
                    RegistrySubject::new(
                        RegistryCategory::Endpoint,
                        RegistryComponentId::new("embeddings").unwrap(),
                    ),
                    RegistryRuleId::new("endpoint.stand_in.v1").unwrap(),
                    "stand-in refusal",
                ))
            }
        }

        let mut endpoint_profiles = serde_json::Map::new();
        endpoint_profiles.insert(
            "secondary".to_owned(),
            serde_json::json!({
                "type": "embeddings",
                "urls": ["http://127.0.0.1:8001"],
                "streaming": true
            }),
        );
        let run = PartialCanonicalRun {
            config: PartialConfig {
                endpoint_profiles: RootNode {
                    config: Some(endpoint_profiles),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        };

        let catalog = PlanningCatalog {
            registry_options: &RefuseNamedProfiles,
            ..testing_catalog()
        };
        let error = PartialCanonicalPlan::from_config_v2(run)
            .prepare(&mut TestTransportDetector, catalog)
            .expect_err("the named profile refusal must surface before framing");
        assert!(
            error
                .chain()
                .any(|cause| cause.to_string().contains("endpoint.stand_in.v1")),
            "{error:?}"
        );
    }

    #[test]
    fn named_profile_registry_validation_preserves_streaming_fallback() {
        // Canonical normalization, rather than registry admission, owns the
        // oracle's warn-and-disable behavior for a non-streaming endpoint.
        let mut endpoint_profiles = serde_json::Map::new();
        endpoint_profiles.insert(
            "secondary".to_owned(),
            serde_json::json!({
                "type": "embeddings",
                "urls": ["http://127.0.0.1:8001"],
                "streaming": true
            }),
        );
        let run = PartialCanonicalRun {
            config: PartialConfig {
                endpoint_profiles: RootNode {
                    config: Some(endpoint_profiles),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        };

        let request = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect("an unsupported streaming request must not be rejected");
        let profiles = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &request.run,
            &aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap(),
        )
        .expect("the named non-streaming profile validates");
        assert!(!profiles[1].config.streaming);
        assert_eq!(
            request.run.cfg.endpoint_profiles["secondary"]["streaming"], false,
            "the resolved named profile records the fallback"
        );
    }

    #[test]
    fn streaming_fallback_precedes_prefill_validation() {
        let mut run = PartialCanonicalRun {
            config: PartialConfig {
                phases: PartialPhases {
                    config: Some(vec![phase("profile", PhaseRole::Profiling, 2)]),
                    ..PartialPhases::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };
        run.config
            .endpoint
            .overlays
            .push(EndpointOverlay::Type(AuthoredValue::Explicit(
                EndpointType("embeddings".to_owned()),
            )));
        run.config.endpoint.overlays.push(EndpointOverlay::Field(
            crate::resolve::options::canonical_options::endpoint::EndpointOp::Streaming(
                AuthoredValue::Explicit(true),
            ),
        ));
        run.config.phases.overlays.push(SelectedPhaseOverlay {
            selector: PhaseSelector::Role(PhaseRole::Profiling),
            overlay: PhaseOverlay::PrefillConcurrency(Some(1)),
        });
        let error = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect_err("prefill still requires effective streaming after the fallback");
        assert!(
            format!("{error:#}").contains("prefill_concurrency requires endpoint.streaming=true"),
            "{error:#}"
        );
    }

    /// A `live_only` family with no linked descriptor refuses its selection
    /// at planning; a linked family defers an unknown name to its own
    /// diagnostic.
    #[test]
    fn unlinked_live_only_family_refused() {
        let error = refuse_unlinked_live_only(&[], PluginFamily::Accuracy, "accuracy", "mmlu")
            .expect_err("no accuracy descriptor is linked");
        assert_eq!(
            error.to_string(),
            "accuracy 'mmlu' is not available in this build"
        );
        let linked = [PluginDescriptor {
            family: PluginFamily::Accuracy,
            name: "mmlu",
            aliases: &[],
            options: &[],
            live_only: true,
        }];
        refuse_unlinked_live_only(&linked, PluginFamily::Accuracy, "accuracy", "unknown")
            .expect("a linked family leaves the name to its own diagnostic");
        refuse_unlinked_live_only(&linked, PluginFamily::Accuracy, "accuracy", "mmlu")
            .expect("a linked benchmark plans");
    }

    /// This crate links no live engine, so its own planning refuses an
    /// accuracy selection: the binary composes the engine's descriptors.
    #[test]
    fn accuracy_selection_is_refused_without_the_live_engine() {
        let run = PartialCanonicalRun {
            config: PartialConfig {
                accuracy: RootNode {
                    config: Some(Accuracy {
                        benchmark: "mmlu".to_owned(),
                        tasks: None,
                        n_shots: None,
                        enable_cot: None,
                        grader: None,
                        grader_engine: None,
                        system_prompt: None,
                        verbose: false,
                    }),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let error = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect_err("accuracy needs the live engine");
        assert!(
            format!("{error:#}").contains("accuracy 'mmlu' is not available in this build"),
            "{error:#}"
        );
    }

    #[test]
    fn additional_profile_inheritance_reaches_validated_clients() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::additional_profile_inheritance_reaches_validated_clients"
            ),
            &[
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("9")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
            ],
        ) {
            return;
        }
        let mut endpoint_profiles = serde_json::Map::new();
        for (id, profile) in [
            (
                "a_inherits",
                serde_json::json!({"type": "chat", "urls": ["https://inherit.example.test"]}),
            ),
            (
                "b_snake",
                serde_json::json!({
                    "type": "chat", "urls": ["https://snake.example.test"],
                    "connection_limit": 7, "keepalive_timeout": 0.25
                }),
            ),
            (
                "c_camel",
                serde_json::json!({
                    "type": "chat", "urls": ["https://camel.example.test"],
                    "connectionLimit": 8, "keepaliveTimeout": 0.5
                }),
            ),
        ] {
            endpoint_profiles.insert(id.to_owned(), profile);
        }
        let run = PartialCanonicalRun {
            config: PartialConfig {
                endpoint_profiles: RootNode {
                    config: Some(endpoint_profiles),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        };
        let request = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect("additional profiles resolve");
        let profiles = aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(
            &request.run,
            &aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap(),
        )
        .expect("additional profiles validate with their own inheritance");
        assert_eq!(profiles[1].client.max_connections_per_origin, 9);
        assert_eq!(profiles[1].client.keepalive_ns, None);
        assert_eq!(profiles[2].client.max_connections_per_origin, 7);
        assert_eq!(profiles[2].client.keepalive_ns, Some(250_000_000));
        assert_eq!(profiles[3].client.max_connections_per_origin, 8);
        assert_eq!(profiles[3].client.keepalive_ns, Some(500_000_000));
    }

    #[test]
    fn initial_request_static_ownership_is_validated_before_framing() {
        let run = PartialCanonicalRun {
            planned_replay_traces: AuthoredValue::Explicit(BTreeSet::from([PlannedReplayTrace {
                worker_group_id: 0,
                template_trace_id: None,
                trajectory_id: "trajectory".to_owned(),
                trace_id: "trace".to_owned(),
            }])),
            ..testing_run()
        };
        let error = PartialCanonicalPlan::from_config_v2(run)
            .into_request()
            .expect_err("controller-owned fields are invalid on initial requests");
        assert!(
            error
                .to_string()
                .contains("validate canonical initial-run ownership")
        );
    }

    #[test]
    fn scheduling_seed_does_not_validate_or_frame_an_incomplete_base_plan() {
        let run = PartialCanonicalRun {
            benchmark_id: AuthoredValue::Explicit(String::new()),
            random_seed: AuthoredValue::Explicit(Some(73)),
            ..testing_run()
        };

        assert_eq!(
            PartialCanonicalPlan::from_config_v2(run)
                .scheduling_seed()
                .expect("seed-only scheduling resolution"),
            Some(73)
        );
    }

    #[test]
    fn scheduling_concurrency_does_not_validate_or_frame_an_incomplete_coordinate() {
        let run = PartialCanonicalRun {
            benchmark_id: AuthoredValue::Explicit(String::new()),
            config: PartialConfig {
                phases: PartialPhases {
                    config: Some(vec![phase("profile", PhaseRole::Profiling, 7)]),
                    ..PartialPhases::default()
                },
                ..testing_config()
            },
            ..testing_run()
        };

        assert_eq!(
            PartialCanonicalPlan::from_config_v2(run)
                .scheduling_profiling_concurrency(&mut RejectAutomaticDetection)
                .expect("concurrency-only scheduling resolution"),
            7
        );
    }

    #[test]
    fn remove_warmup_phases_clears_new_first_seamless_before_framing() {
        let mut profiling = phase("profiling", PhaseRole::Profiling, 1);
        profiling.common.seamless = true;
        let mut later = phase("later", PhaseRole::Profiling, 1);
        later.common.seamless = true;
        let mut run = testing_run();
        run.config.phases.config = Some(vec![
            phase("warmup", PhaseRole::Warmup, 1),
            profiling,
            later,
        ]);
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_trial_identity(CanonicalOverlay::RemoveWarmupPhases);
        let request = plan
            .into_request()
            .expect("stripped trial must frame successfully");
        let phases = request.run.cfg.phases.expect("authored phases");
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0].common.name, "profiling");
        assert!(!phases[0].common.seamless);
        assert!(phases[1].common.seamless);
    }

    #[test]
    fn finite_replay_rejects_a_non_agentic_dataset() {
        let plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![default_dataset()]),
                    ..PartialDatasets::default()
                },
                finite_replay: RootNode {
                    config: Some(true),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        });
        let error = plan
            .into_request()
            .expect_err("finite replay on a non-agentic dataset must be rejected");
        let message = format!("{error:#}");
        assert!(message.contains("finite_replay"), "{message}");
        assert!(
            message.contains("weka_trace dataset on the trajectory replay engine"),
            "the error must name the requirement and dataset: {message}"
        );
    }

    #[test]
    fn credential_admission_defers_only_pending_remote_finite_replay_format() {
        let remote = std::path::Path::new("https://must-not-contact.invalid/weka.jsonl");
        let plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![trace_file_dataset_auto(remote)]),
                    ..PartialDatasets::default()
                },
                finite_replay: RootNode {
                    config: Some(true),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        });
        let admission = plan
            .clone()
            .project_for_credential_admission(&mut TestTransportDetector, testing_catalog())
            .expect("pending remote format is admission input, not an executable run");
        assert_eq!(admission.run().cfg.finite_replay, Some(true));
        assert!(
            matches!(admission.run().cfg.datasets.as_deref(), Some([Dataset::File(file)]) if file.format.is_none())
        );
        let error = plan
            .prepare(&mut TestTransportDetector, testing_catalog())
            .expect_err("ordinary preparation must still enforce resolved format");
        assert!(format!("{error:#}").contains("format could not be resolved"));

        let mut explicit = admission.run().clone();
        if let Some([Dataset::File(file)]) = explicit.cfg.datasets.as_deref_mut() {
            file.format = Some("single_turn".to_owned());
        }
        // An authored ineligible format is never excused by admission mode.
        let explicit = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: explicit.cfg.datasets,
                    ..PartialDatasets::default()
                },
                finite_replay: RootNode {
                    config: Some(true),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        });
        assert!(
            explicit
                .project_for_credential_admission(&mut TestTransportDetector, testing_catalog())
                .is_err()
        );
    }

    #[test]
    fn finite_replay_rejects_an_untyped_non_graph_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("linear.jsonl");
        std::fs::write(
            &path,
            serde_json::json!({"session_id":"s", "round_index":0}).to_string(),
        )
        .unwrap();
        let plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![trace_file_dataset_auto(&path)]),
                    ..PartialDatasets::default()
                },
                finite_replay: RootNode {
                    config: Some(true),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        });
        let admission_error = match plan
            .clone()
            .project_for_credential_admission(&mut TestTransportDetector, testing_catalog())
        {
            Err(error) => error,
            Ok(_) => panic!("admission must not excuse an unresolved local format"),
        };
        assert!(format!("{admission_error:#}").contains("format could not be resolved"));
        let error = plan
            .into_request()
            .expect_err("an untyped non-graph finite replay must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("format could not be resolved"),
            "{message}"
        );
    }

    #[test]
    fn finite_replay_clears_the_default_for_a_trajectory_weka_dataset() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "id": "s",
                "models": [],
                "block_size": 64,
                "hash_id_scope": "local",
                "requests": [],
            })
            .to_string(),
        )
        .unwrap();
        let plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![trace_file_dataset_auto(&path)]),
                    ..PartialDatasets::default()
                },
                finite_replay: RootNode {
                    config: Some(true),
                    cli: None,
                },
                ..testing_config()
            },
            ..testing_run()
        });
        let request = plan
            .into_request()
            .expect("trajectory WEKA finite replay materializes");
        assert_eq!(request.run.cfg.finite_replay, Some(true));
        let phases = request.run.cfg.phases.expect("materialized phases");
        let profiling = phases
            .iter()
            .find(|phase| phase.common.name == "profiling")
            .expect("profiling phase");
        assert_eq!(
            profiling.common.requests, None,
            "the implied default request count is cleared for the trajectory WEKA path"
        );
    }

    #[test]
    fn finite_replay_clears_the_implied_default_request_count() {
        let finite = materialize_phases(
            PartialPhases::default(),
            &mut CountingDetector::default(),
            &mut Vec::new(),
            None,
            None,
            true,
        )
        .expect("finite default phases materialize");
        assert_eq!(finite[0].common.requests, None);

        let stable = materialize_phases(
            PartialPhases::default(),
            &mut CountingDetector::default(),
            &mut Vec::new(),
            None,
            None,
            false,
        )
        .expect("stable default phases materialize");
        assert_eq!(stable[0].common.requests, Some(10));
    }

    #[test]
    fn retire_warmup_drops_profiling_phase_warmup_work() {
        // One trial-identity policy for local and Kubernetes trials: a
        // warmup-retired trial also drops the agentic cache warmup and the
        // per-lane warmup requests its profiling phases carry.
        let mut profiling = phase("profiling", PhaseRole::Profiling, 1);
        profiling.common.agentic_cache_warmup_duration = Some(5.0);
        profiling.common.warmup_requests_per_lane = Some(2);
        let mut phases = vec![phase("warmup", PhaseRole::Warmup, 1), profiling];
        retire_warmup(&mut phases);
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0].common.agentic_cache_warmup_duration, None);
        assert_eq!(phases[0].common.warmup_requests_per_lane, None);
    }

    #[test]
    fn remove_warmup_phases_handles_absent_empty_and_warmup_only_lists() {
        for phases in [
            None,
            Some(Vec::new()),
            Some(vec![phase("warmup", PhaseRole::Warmup, 1)]),
        ] {
            let mut run = testing_run();
            run.config.phases.config = phases;
            let mut plan = PartialCanonicalPlan::from_config_v2(run);
            plan.apply_trial_identity(CanonicalOverlay::RemoveWarmupPhases);
            let phases = plan
                .apply_operation_stack()
                .expect("the stack replays")
                .config
                .phases;
            assert!(phases.remove_warmup);
            let materialized = materialize_phases(
                phases,
                &mut CountingDetector::default(),
                &mut Vec::new(),
                None,
                None,
                false,
            )
            .expect("removal lowers every list shape");
            assert!(
                materialized
                    .iter()
                    .all(|phase| phase.common.kind != Some(PhaseRole::Warmup))
            );
        }
    }

    fn synthetic_dataset(entries: u32) -> Dataset {
        let mut dataset = default_dataset();
        let Dataset::Synthetic(value) = &mut dataset else {
            panic!("unexpected test case")
        };
        value.entries = Some(entries);
        dataset
    }

    fn phase(name: &str, role: PhaseRole, concurrency: u32) -> Phase {
        let mut value = default_phase();
        value.common.name = name.to_owned();
        value.common.kind = Some(role);
        value.kind = PhaseKind::Concurrency { concurrency };
        value
    }

    fn dataset_streams() -> DatasetStreams {
        serde_json::from_value(serde_json::json!({
            "reliability": {"partition_retry_limit": 3, "endpoint_retry_limit": 0, "export_retry_limit": 3, "retry_backoff_ms": 100, "partition_holes_before_admission_fence": null, "quarantines_before_admission_fence": null, "endpoint_failures_before_admission_fence": null},
                    "items": [{
                "id": "traffic",
                "source": {"id": "local", "config": {"path": "trace.jsonl"}},
                "format": {"id": "jsonl", "config": {}},
                "session_program": {"id": "conversation", "config": {}},
                "limits": {
                    "acquired_partitions": 1,
                    "decoded_fragments": 1,
                    "decoded_bytes": 1024,
                    "state_memory": 1024,
                    "state_disk": 1024,
                    "batch_freeze_interval_ms": 2000
                }
            }],
        }))
        .expect("valid dataset streams fixture")
    }

    fn shadow_replay() -> ShadowReplay {
        serde_json::from_value(serde_json::json!({
            "stream": "traffic",
            "actions": {
                "request": {"id": "scheduled_request", "config": {}}
            },
            "time": {"mode": "relative"},
            "ordering": {"watermark": "source_order", "late": "fail"},
            "overload": {"mode": "backpressure"}
        }))
        .expect("valid shadow replay fixture")
    }

    fn synthetic_entries(dataset: &Dataset) -> Option<u32> {
        match dataset {
            Dataset::Synthetic(value) => value.entries,
            _ => panic!("expected synthetic dataset"),
        }
    }

    fn fixed_schedule_phase() -> Phase {
        let mut value = default_phase();
        value.kind = PhaseKind::FixedSchedule {
            auto_offset: true,
            start_offset: None,
            end_offset: None,
            concurrency: None,
        };
        value
    }

    fn trace_file_dataset(path: &std::path::Path, format: &str) -> Dataset {
        serde_json::from_value(serde_json::json!({
            "type": "file",
            "path": path.to_string_lossy(),
            "format": format,
            "sampling": "sequential",
            "options": {}
        }))
        .expect("trace file dataset fixture")
    }

    #[test]
    fn graph_autodetection_is_normalized_before_plan_validation() {
        let directory = tempfile::tempdir().unwrap();
        for (format, suffix, row) in [
            (
                "dag_jsonl",
                "jsonl",
                serde_json::json!({"session_id":"s", "turns":[{"messages":[]}]}),
            ),
            (
                "weka_trace",
                "json",
                serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]}),
            ),
            (
                "tracelab",
                "jsonl",
                serde_json::json!({"session_id":"s", "round_index":0, "input_tokens_total":1, "prefix_tokens":0, "newly_append_tokens":1, "timing_events":[]}),
            ),
        ] {
            let path = directory.path().join(format!("{format}.{suffix}"));
            std::fs::write(&path, row.to_string()).unwrap();
            let plan = PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
                config: PartialConfig {
                    datasets: PartialDatasets {
                        config: Some(vec![trace_file_dataset_auto(&path)]),
                        ..PartialDatasets::default()
                    },
                    ..testing_config()
                },
                ..testing_run()
            });
            let request = plan.into_request().unwrap();
            let Dataset::File(file) = &request.run.cfg.datasets.as_ref().unwrap()[0] else {
                panic!("file dataset");
            };
            assert_eq!(file.format.as_deref(), Some(format));
            assert_eq!(
                aiperf_core::config::model::workload_kind::workload_kind(&request.run.cfg),
                aiperf_core::config::model::workload_kind::WorkloadKind::Graph
            );
        }
    }

    fn trace_file_dataset_auto(path: &std::path::Path) -> Dataset {
        serde_json::from_value(serde_json::json!({
            "type": "file",
            "path": path.to_string_lossy(),
            "sampling": "sequential",
            "options": {}
        }))
        .expect("trace file dataset fixture")
    }

    fn fixed_schedule_plan(dataset: Dataset) -> PartialCanonicalPlan {
        PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![dataset]),
                    ..PartialDatasets::default()
                },
                phases: PartialPhases {
                    config: Some(vec![fixed_schedule_phase()]),
                    ..PartialPhases::default()
                },
                ..testing_config()
            },
            ..testing_run()
        })
    }

    // The oracle probes a path-backed file dataset's first record at
    // config resolution and
    // rejects a fixed_schedule phase when that record carries no timestamp or
    // delay field. The native plan
    // must fail at the same resolution surface instead of discovering missing
    // timestamps post-load in the engine (`fixed_schedule.rs:89-97`); the
    // engine rejection stays as defense in depth.

    #[test]
    fn fixed_schedule_trace_without_timing_fields_fails_at_plan_time() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("trace.jsonl");
        std::fs::write(&path, "{\"text\":\"hello\"}\n").expect("write trace");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        let error = plan
            .into_request()
            .expect_err("fixed_schedule without timing fields must fail at plan time");
        assert!(
            format!("{error:#}").contains(
                "Phase 'profiling' uses fixed_schedule which requires timestamp or delay fields in the dataset, but dataset 'default' has no timing data in its first record"
            ),
            "unexpected error: {error:#}"
        );
    }

    /// The documented `_format` header record is metadata the loader consumes
    /// before any row,
    /// so a headered trace with a timestamped first row must pass the same
    /// timing gate as the header-less file. Reading the header as the "first
    /// record" refused a corpus the loader replays.
    #[test]
    fn fixed_schedule_headered_trace_passes_plan_time() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("headered-trace.jsonl");
        std::fs::write(
            &path,
            "{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}\n\
             {\"timestamp\":0,\"input_length\":8,\"output_length\":4}\n",
        )
        .expect("write headered trace");
        for dataset in [
            trace_file_dataset(&path, "mooncake_trace"),
            trace_file_dataset_auto(&path),
        ] {
            fixed_schedule_plan(dataset)
                .into_request()
                .expect("the header is metadata, not the first row");
        }

        // A header-only corpus has no data record, so the gate still refuses.
        let header_only = directory.path().join("header-only.jsonl");
        std::fs::write(
            &header_only,
            "{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}\n",
        )
        .expect("write header-only trace");
        let error = fixed_schedule_plan(trace_file_dataset(&header_only, "mooncake_trace"))
            .into_request()
            .expect_err("a header-only corpus has no timing data");
        assert!(
            format!("{error:#}").contains("has no timing data in its first record"),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn fixed_schedule_multiturn_nested_timing_passes_plan_time() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("multi-turn.jsonl");
        for field in ["timestamp", "delay"] {
            let mut record = serde_json::json!({"session_id": "nested", "turns": [{"text": "root"}, {"text": "next", "delay": 1}]});
            record["turns"][0][field] = serde_json::json!(0);
            std::fs::write(&path, format!("{record}\n")).expect("write multi-turn record");
            for dataset in [
                trace_file_dataset(&path, "multi_turn"),
                trace_file_dataset_auto(&path),
            ] {
                fixed_schedule_plan(dataset)
                    .into_request()
                    .expect("nested timing resolves");
            }
        }
    }

    /// Admission allows a `dag_jsonl` fixed schedule only for a corpus whose turns
    /// carry recorded timestamps. A real timestamp-free DAG fixture, and a
    /// delay-only rewrite of the timestamped one, are refused at plan time
    /// with the dag_jsonl first-record diagnostic (which names `timestamp` and
    /// says a `delay` is not replayed), before any engine is spawned; the
    /// timestamped fixture is the control that clears the same probe.
    #[test]
    fn fixed_schedule_dag_jsonl_without_timestamps_fails_at_plan_time() {
        let fixtures =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/dag");
        let untimed = fixtures.join("small.dag.jsonl");
        let error = fixed_schedule_plan(trace_file_dataset(&untimed, "dag_jsonl"))
            .into_request()
            .expect_err("a timestamp-free dag_jsonl cannot replay a fixed schedule");
        let expected = "Phase 'profiling' uses fixed_schedule, which replays a dag_jsonl dataset \
             at its recorded turn timestamps, but dataset 'default' has no timing data in its \
             first record: add a `timestamp` to the first turn of every root conversation (a \
             `delay` is not replayed)";
        assert!(
            format!("{error:#}").contains(expected),
            "unexpected error: {error:#}"
        );
        let timed = fixtures.join("fixed_schedule.dag.jsonl");
        fixed_schedule_plan(trace_file_dataset(&timed, "dag_jsonl"))
            .into_request()
            .expect("a timestamped dag_jsonl clears the plan-time timing probe");

        // The same corpus with each recorded instant authored as a delay
        // instead: a DAG fixed schedule replays timestamps only, so the
        // delay-only first turn is refused just like the untimed one.
        let directory = tempfile::tempdir().expect("tempdir");
        let delayed = directory.path().join("delayed.dag.jsonl");
        std::fs::write(
            &delayed,
            std::fs::read_to_string(&timed)
                .expect("read the timestamped fixture")
                .replace("\"timestamp\"", "\"delay\""),
        )
        .expect("write the delay-only corpus");
        let error = fixed_schedule_plan(trace_file_dataset(&delayed, "dag_jsonl"))
            .into_request()
            .expect_err("a delay-only dag_jsonl cannot replay a fixed schedule");
        assert!(
            format!("{error:#}").contains(expected),
            "unexpected error: {error:#}"
        );
    }

    /// An unflagged `dag_jsonl` corpus is classified by the DAG timing rule,
    /// exactly as the request-cap autofill detects it: an untimed or
    /// delay-only first turn gets the DAG refusal (never the generic message
    /// that offers `delay`) at plan time, and a timestamped one is admitted.
    #[test]
    fn fixed_schedule_detected_dag_jsonl_uses_the_dag_timing_rule() {
        let fixtures =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/dag");
        let untimed = fixtures.join("small.dag.jsonl");
        let timed = fixtures.join("fixed_schedule.dag.jsonl");
        let directory = tempfile::tempdir().expect("tempdir");
        let delayed = directory.path().join("delayed.jsonl");
        std::fs::write(
            &delayed,
            std::fs::read_to_string(&timed)
                .expect("read the timestamped fixture")
                .replace("\"timestamp\"", "\"delay\""),
        )
        .expect("write the delay-only corpus");
        let flat = directory.path().join("flat.jsonl");
        std::fs::write(&flat, "{\"input_length\": 8, \"output_length\": 4}\n")
            .expect("write a flat trace");

        let formats =
            LoaderRegistry::with_builtin_formats().expect("register the stock dataset formats");
        for path in [&untimed, &timed, &delayed] {
            assert_eq!(
                fixed_schedule_timing_probe(&formats, path, None, None).unwrap(),
                FixedScheduleTimingProbe::FirstRecord(Some("dag_jsonl".to_owned())),
                "{}",
                path.display()
            );
        }
        assert_eq!(
            fixed_schedule_timing_probe(&formats, &flat, None, None).unwrap(),
            FixedScheduleTimingProbe::FirstRecord(None),
            "control: a non-DAG record keeps the generic probe"
        );

        let expected = "Phase 'profiling' uses fixed_schedule, which replays a dag_jsonl dataset \
             at its recorded turn timestamps, but dataset 'default' has no timing data in its \
             first record: add a `timestamp` to the first turn of every root conversation (a \
             `delay` is not replayed)";
        for path in [&untimed, &delayed] {
            let error = fixed_schedule_plan(trace_file_dataset_auto(path))
                .into_request()
                .expect_err("a detected dag_jsonl without timestamps is refused at plan time");
            assert!(
                format!("{error:#}").contains(expected),
                "{}: {error:#}",
                path.display()
            );
        }
        fixed_schedule_plan(trace_file_dataset_auto(&timed))
            .into_request()
            .expect("a detected timestamped dag_jsonl clears the plan-time probe");
    }

    #[test]
    fn fixed_schedule_detected_orchestrator_defers_to_lowered_children() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("orchestrator.dag.jsonl");
        std::fs::write(
            &path,
            concat!(
                "{\"session_id\":\"root\",\"orchestrator\":true,\"rounds\":1,\"spawns\":[\"child\"]}\n",
                "{\"session_id\":\"child\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"c0\"}],\"timestamp\":0,\"max_tokens\":4}]}\n",
            ),
        )
        .expect("write request-free orchestrator");
        let formats =
            LoaderRegistry::with_builtin_formats().expect("register the stock dataset formats");
        assert_eq!(
            fixed_schedule_timing_probe(&formats, &path, None, None).unwrap(),
            FixedScheduleTimingProbe::FirstRecord(Some("dag_jsonl".to_owned()))
        );
        fixed_schedule_plan(trace_file_dataset_auto(&path))
            .into_request()
            .expect("the detected orchestrator reaches lowered child timing");
    }

    #[test]
    fn fixed_schedule_multiturn_probe_rejects_timing_outside_first_turn() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("multi-turn.jsonl");
        for record in [
            serde_json::json!({"turns": []}),
            serde_json::json!({"turns": {"timestamp": 0}}),
            serde_json::json!({"turns": [{"timestamp": null}]}),
            serde_json::json!({"turns": [{"text": "root"}, {"timestamp": 1}]}),
            serde_json::json!({"metadata": {"timestamp": 0}, "turns": [{}]}),
        ] {
            std::fs::write(&path, format!("{record}\n{{\"timestamp\":1}}\n"))
                .expect("write records");
            let error = fixed_schedule_plan(trace_file_dataset(&path, "multi_turn"))
                .into_request()
                .expect_err("first nested turn must supply timing");
            assert!(format!("{error:#}").contains("has no timing data in its first record"));
        }
    }

    #[test]
    fn fixed_schedule_trace_with_timestamp_passes_plan_time() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("trace.jsonl");
        std::fs::write(&path, "{\"timestamp\":125.5,\"text\":\"hello\"}\n").expect("write trace");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        plan.into_request()
            .expect("fixed_schedule with first-record timestamp resolves");
    }

    #[test]
    fn fixed_schedule_trace_with_delay_passes_plan_time() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("trace.jsonl");
        std::fs::write(&path, "{\"delay\":25,\"text\":\"hello\"}\n").expect("write trace");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        plan.into_request()
            .expect("fixed_schedule with first-record delay resolves");
    }

    // The oracle raises FileNotFoundError for a missing path before its timing
    // probe. The native plan keeps its single fail-closed surface, but must
    // report the path it could not open rather than the oracle's no-timing
    // message: the file was never read, so there is no first record to
    // classify, and the no-timing text sends the user hunting inside a file
    // that does not exist.
    #[test]
    fn fixed_schedule_missing_trace_names_the_missing_path() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("absent.jsonl");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        let error = plan
            .into_request()
            .expect_err("fixed_schedule with a missing trace must fail at plan time");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(&format!(
                "Phase 'profiling' uses fixed_schedule, but dataset file '{}' does not exist",
                path.display()
            )),
            "the diagnostic must name the phase and the missing path: {rendered}"
        );
        assert!(
            !rendered.contains("has no timing data in its first record"),
            "a file that was never opened has no first record to report: {rendered}"
        );
    }

    // A path whose parent component is a regular file cannot be resolved by the
    // reader's `symlink_metadata` step: it fails with ENOTDIR rather than
    // NotFound, which is the generic `_` arm of the classification. Unlike
    // `PermissionDenied`, this is root-independent, so it proves the
    // `io::Error` -> strict mapping end to end through the real reader.
    #[cfg(unix)]
    #[test]
    fn fixed_schedule_trace_below_a_regular_file_reports_a_read_failure() {
        let directory = tempfile::tempdir().expect("tempdir");
        let parent = directory.path().join("parent.jsonl");
        std::fs::write(&parent, "{\"timestamp\":1}\n").expect("write parent");
        let path = parent.join("child.jsonl");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        let error = plan
            .into_request()
            .expect_err("a trace below a regular file must fail at plan time");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(&format!(
                "Phase 'profiling' uses fixed_schedule, but dataset file '{}' could not be read",
                path.display()
            )),
            "an unresolvable parent is a read failure, not a missing path: {rendered}"
        );
        assert!(
            !rendered.contains("does not exist"),
            "ENOTDIR is not NotFound: {rendered}"
        );
        assert!(
            !rendered.contains("has no timing data in its first record"),
            "a path that produced no record has no first record to report: {rendered}"
        );
    }

    // A corrupt gzip body is a *read* failure, not an absent timing field: the
    // file was opened and its content could not be decoded. The diagnostic must
    // carry the decoder's cause instead of the no-timing message.
    #[test]
    fn fixed_schedule_corrupt_gzip_trace_reports_the_decode_failure() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("corrupt.jsonl.gz");
        // A valid 10-byte gzip header followed by a body that is not a deflate
        // stream.
        let mut bytes = vec![0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 3];
        bytes.extend_from_slice(&[0xff; 16]);
        std::fs::write(&path, &bytes).expect("write corrupt gzip");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        let error = plan
            .into_request()
            .expect_err("a corrupt gzip body must fail at plan time");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(&format!(
                "Phase 'profiling' uses fixed_schedule, but dataset file '{}' could not be read",
                path.display()
            )),
            "a decode failure must name the path and the read failure: {rendered}"
        );
        assert!(
            !rendered.contains("has no timing data in its first record"),
            "a corrupt body is not a timing-free first record: {rendered}"
        );
    }

    // An empty file *was* opened and has no first record, so it keeps the
    // no-timing message; the path diagnostic must not swallow this case.
    #[test]
    fn fixed_schedule_empty_trace_keeps_the_first_record_message() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("empty.jsonl");
        std::fs::write(&path, "").expect("write empty trace");
        let plan = fixed_schedule_plan(trace_file_dataset(&path, "mooncake_trace"));

        let error = plan
            .into_request()
            .expect_err("an empty trace must fail at plan time");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains(
                "Phase 'profiling' uses fixed_schedule which requires timestamp or delay fields in the dataset, but dataset 'default' has no timing data in its first record"
            ),
            "unexpected error: {rendered}"
        );
        assert!(
            !rendered.contains("does not exist"),
            "an existing empty file is not a missing path: {rendered}"
        );
    }

    // A permission failure is an open failure, not a missing record. The
    // container runs as root, where `chmod 000` is still readable, so the
    // classification is pinned at the helper rather than through a real
    // unreadable file; the ENOTDIR case above proves the generic arm end to end.
    #[test]
    fn unreadable_trace_paths_are_classified_by_io_kind() {
        let path = std::path::Path::new("/tmp/does-not-matter.jsonl");
        let denied = anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
        assert_eq!(
            trace_read_io_kind(&denied),
            Some(std::io::ErrorKind::PermissionDenied)
        );
        let rendered = format!(
            "{:#}",
            trace_read_error(
                "profiling",
                path,
                std::io::ErrorKind::PermissionDenied,
                &denied
            )
        );
        assert!(
            rendered.contains("is not readable (permission denied)"),
            "unexpected error: {rendered}"
        );
        assert!(
            rendered.contains(&path.display().to_string()),
            "the diagnostic must name the path: {rendered}"
        );
        assert!(
            rendered.contains("Phase 'profiling' uses fixed_schedule"),
            "the diagnostic must name the phase: {rendered}"
        );

        let other = anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::InvalidData));
        let rendered = format!(
            "{:#}",
            trace_read_error("profiling", path, std::io::ErrorKind::InvalidData, &other)
        );
        assert!(
            rendered.contains("could not be read"),
            "unexpected error: {rendered}"
        );
    }

    // Implicit-timing formats are accepted by type without reading the file
    // (oracle `_implicit_timing_types`), so
    // the plan-time probe must not require their paths to exist; a missing
    // implicit-format file remains the engine's load-time error. `baseten_trace`
    // is Parquet and `tracelab` nests timing under `timing_events[]`, so the
    // JSONL probe cannot see their timing and must not run against them.
    #[test]
    fn fixed_schedule_implicit_timing_format_skips_plan_time_probe() {
        for format in IMPLICIT_TIMING_FORMATS {
            let directory = tempfile::tempdir().expect("tempdir");
            let path = directory.path().join("absent.trace");
            let plan = fixed_schedule_plan(trace_file_dataset(&path, format));

            plan.into_request().unwrap_or_else(|error| {
                panic!("implicit timing format {format} must be accepted by type without probing: {error:#}")
            });
        }
    }

    // The oracle detects an unauthored dataset type during
    // `DatasetResolver` resolution, before `TimingResolver` reads its timing
    // entry (`build_default_resolver_chain`),
    // so a detected implicit-timing format passes by type.
    // The plan-time gate
    // detects through the registry before its first-record probe: a BurstGPT
    // CSV header is not JSON, and a SageMaker capture carries timing under
    // `eventMetadata.inferenceTime`, so neither can pass the JSON probe.
    #[test]
    fn fixed_schedule_auto_detected_implicit_timing_format_passes_by_type() {
        let directory = tempfile::tempdir().expect("tempdir");

        let burst = directory.path().join("burst_gpt.csv");
        std::fs::write(
            &burst,
            "Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n\
             0.0,ChatGPT,472,18,490,Conversation log\n",
        )
        .expect("write burst trace");
        fixed_schedule_plan(trace_file_dataset_auto(&burst))
            .into_request()
            .expect("auto-detected burst_gpt_trace passes the timing gate by type");

        let capture = directory.path().join("capture.jsonl");
        std::fs::write(
            &capture,
            "{\"captureData\":{\"endpointInput\":{\"data\":\"{}\",\"encoding\":\"JSON\"},\
             \"endpointOutput\":{\"data\":\"{}\",\"encoding\":\"JSON\"}},\
             \"eventMetadata\":{\"eventId\":\"e\",\"inferenceTime\":\"2026-04-29T00:00:00Z\"},\
             \"eventVersion\":\"0\"}\n",
        )
        .expect("write sagemaker capture");
        fixed_schedule_plan(trace_file_dataset_auto(&capture))
            .into_request()
            .expect("auto-detected sagemaker_data_capture passes the timing gate by type");
    }

    // A capture directory whose rows carry extra top-level `type`/`text` keys
    // is still a capture. The plan-time directory probe strips `type`, so the
    // single-turn file loader would otherwise match the row shape too and
    // `detect` would report an ambiguous loader, which the timing gate swallows
    // into "has no timing data". The oracle passes `data=None` for a directory,
    // which keeps its file/value-only loaders out of directory detection.
    #[test]
    fn an_annotated_capture_directory_passes_the_timing_gate_by_type() {
        let directory = tempfile::tempdir().expect("tempdir");
        let capture = directory.path().join("capture.jsonl");
        std::fs::write(
            &capture,
            "{\"type\":\"single_turn\",\"text\":\"annotation\",\
             \"captureData\":{\"endpointInput\":{\"data\":\"{}\",\"encoding\":\"JSON\"},\
             \"endpointOutput\":{\"data\":\"{}\",\"encoding\":\"JSON\"}},\
             \"eventMetadata\":{\"eventId\":\"e\",\"inferenceTime\":\"2026-04-29T00:00:00Z\"},\
             \"eventVersion\":\"0\"}\n",
        )
        .expect("write annotated sagemaker capture");
        fixed_schedule_plan(trace_file_dataset_auto(directory.path()))
            .into_request()
            .expect("an annotated capture directory passes the timing gate by type");
    }

    // A directory is detected from the first record of its first regular
    // `.jsonl` child, and the probe carries no path: a path-bearing directory
    // probe would send the registry's `can_load` into unbounded whole-tree
    // reads that follow symlinked children.
    #[test]
    fn bounded_path_probe_reads_a_directory_first_record_without_a_path() {
        let directory = tempfile::tempdir().expect("tempdir");
        let partition = directory.path().join("2026").join("04").join("29");
        std::fs::create_dir_all(&partition).expect("partition directory");
        std::fs::write(
            partition.join("capture.jsonl"),
            "{\"captureData\":{\"endpointInput\":{\"data\":\"{}\",\"encoding\":\"JSON\"}},\
             \"eventMetadata\":{\"eventId\":\"e\",\"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
        )
        .expect("write capture");
        let probe = bounded_path_probe_with(directory.path(), None)
            .expect("directory probe succeeds")
            .expect("a directory yields a probe");
        assert!(
            probe.path.is_none(),
            "a directory probe must not carry a path"
        );
        let value = probe.value.expect("the first child record is read");
        assert!(value.get("captureData").is_some());
        assert!(value.get("eventMetadata").is_some());
    }

    // The directory branch must not follow a symlink: `symlink_metadata`
    // reports the link itself, so a symlink to a directory stays unprobed and
    // the gate keeps its fail-closed fall-through.
    #[cfg(unix)]
    #[test]
    fn bounded_path_probe_does_not_follow_a_symlinked_directory() {
        let directory = tempfile::tempdir().expect("tempdir");
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(directory.path(), &link).expect("directory symlink");
        assert!(
            bounded_path_probe_with(&link, None)
                .expect("symlink probe succeeds")
                .is_none(),
            "a symlinked directory must not be probed"
        );
    }

    // A symlinked child is skipped rather than followed, so a directory whose
    // only `.jsonl` entry is a link to a capture file yields no record and the
    // gate keeps rejecting. This is the plan-time no-follow posture; the
    // oracle follows the link.
    #[cfg(unix)]
    #[test]
    fn bounded_path_probe_does_not_follow_a_symlinked_child() {
        let outside = tempfile::tempdir().expect("tempdir");
        let capture = outside.path().join("capture.jsonl");
        std::fs::write(
            &capture,
            "{\"captureData\":{},\"eventMetadata\":{\"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
        )
        .expect("write capture");
        let directory = tempfile::tempdir().expect("tempdir");
        std::os::unix::fs::symlink(&capture, directory.path().join("capture.jsonl"))
            .expect("child symlink");

        let probe = bounded_path_probe_with(directory.path(), None)
            .expect("directory probe succeeds")
            .expect("a directory yields a probe");
        assert!(probe.value.is_none(), "a symlinked child must not be read");
    }

    // A component replaced between classification and traversal must not
    // redirect the walk or the read: every open resolves against a retained
    // parent handle. The seam fires exactly once, deterministically, at the
    // point a path-based walk would reopen the directory.
    #[cfg(unix)]
    #[test]
    fn bounded_path_probe_does_not_escape_through_a_swapped_ancestor() {
        use std::os::unix::fs::symlink;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let outside = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            outside.path().join("capture.jsonl"),
            "{\"captureData\":{\"marker\":\"outside\"},\
             \"eventMetadata\":{\"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
        )
        .expect("write outside capture");

        let root = tempfile::tempdir().expect("tempdir");
        let inner = root.path().join("a");
        std::fs::create_dir(&inner).expect("inner directory");
        std::fs::write(
            inner.join("capture.jsonl"),
            "{\"captureData\":{\"marker\":\"inside\"},\
             \"eventMetadata\":{\"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
        )
        .expect("write inside capture");

        // Steady state first, so the test proves it really walks the tree.
        let settled = bounded_path_probe_with(root.path(), None)
            .expect("probe succeeds")
            .and_then(|probe| probe.value)
            .and_then(|value| {
                value
                    .pointer("/captureData/marker")
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            });
        assert_eq!(
            settled.as_deref(),
            Some("inside"),
            "the walk reads the tree"
        );

        // Substitute `a` for a symlink to the outside tree at the moment the
        // walk classifies it, which is the window a path-based walk leaves
        // open between queueing the path and reopening it.
        let parked = root.path().join("a.real");
        let target = inner.clone();
        let outside_path = outside.path().to_path_buf();
        let fired = Arc::new(AtomicBool::new(false));
        {
            let fired = Arc::clone(&fired);
            set_directory_classified_hook(Some(Box::new(move |path| {
                if path == target.as_path() && !fired.swap(true, Ordering::SeqCst) {
                    std::fs::rename(&target, &parked).expect("park the real directory");
                    symlink(&outside_path, &target).expect("swap in the symlink");
                }
            })));
        }

        let probe = bounded_path_probe_with(root.path(), None).expect("probe succeeds");
        set_directory_classified_hook(None);

        let marker = probe.and_then(|probe| probe.value).and_then(|value| {
            value
                .pointer("/captureData/marker")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        });
        assert!(
            fired.load(Ordering::SeqCst),
            "the swap must have fired at classification"
        );
        assert_ne!(
            marker.as_deref(),
            Some("outside"),
            "the walk escaped through a swapped ancestor"
        );
    }

    // The plan-time probe reads the first child in sorted order, which is the
    // repository's stable-ordering rule; the oracle's `can_load` takes the
    // first `rglob` result in filesystem order. This pins the deliberate
    // seam: two capture records are distinguished only by which one sorts
    // first.
    #[test]
    fn bounded_path_probe_selects_the_first_sorted_jsonl_child() {
        let directory = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            directory.path().join("a.jsonl"),
            "{\"captureData\":{\"endpointInput\":{\"data\":\"first\",\"encoding\":\"JSON\"}},\
             \"eventMetadata\":{\"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
        )
        .expect("write first capture record");
        std::fs::write(
            directory.path().join("b.jsonl"),
            "{\"captureData\":{\"endpointInput\":{\"data\":\"second\",\"encoding\":\"JSON\"}},\
             \"eventMetadata\":{\"inferenceTime\":\"2026-04-29T00:00:01Z\"}}\n",
        )
        .expect("write second capture record");

        let probe = bounded_path_probe_with(directory.path(), None)
            .expect("directory probe succeeds")
            .expect("a directory yields a probe");
        assert_eq!(
            probe
                .value
                .as_ref()
                .and_then(|value| value.pointer("/captureData/endpointInput/data")),
            Some(&serde_json::json!("first")),
            "the first sorted child is read"
        );
    }

    // A capture record carrying extra top-level fields must still detect as
    // its capture shape: the oracle passes `data=None` for a directory, so its
    // row-level `type` precedence never applies there, and `detect` would
    // otherwise route the record to that format — or, for a `text` field, match
    // `single_turn` too and report ambiguity — and reject the run.
    #[test]
    fn fixed_schedule_capture_directory_ignores_row_level_type() {
        let directory = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            directory.path().join("capture.jsonl"),
            "{\"type\":\"single_turn\",\"text\":\"annotation\",\
             \"captureData\":{\"endpointInput\":{\"data\":\"{}\",\
             \"encoding\":\"JSON\"}},\"eventMetadata\":{\"eventId\":\"e\",\
             \"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
        )
        .expect("write typed capture");

        fixed_schedule_plan(trace_file_dataset_auto(directory.path()))
            .into_request()
            .expect("extra row-level fields must not change directory detection");
    }

    // A capture directory must pass the fixed-schedule gate by type instead of
    // falling through to a first-record probe that cannot read a directory.
    // The plan-time probe reads the directory's first `.jsonl` record, which
    // is what `sagemaker_data_capture`'s `can_load` inspects, so detection
    // reaches the same format the engine and the oracle reach.
    #[test]
    fn fixed_schedule_auto_detected_implicit_timing_directory_passes_by_type() {
        let directory = tempfile::tempdir().expect("tempdir");
        let partition = directory.path().join("2026-04-29");
        std::fs::create_dir(&partition).expect("partition directory");
        std::fs::write(
            partition.join("capture.jsonl"),
            "{\"captureData\":{\"endpointInput\":{\"data\":\"{}\",\"encoding\":\"JSON\"},\
             \"endpointOutput\":{\"data\":\"{}\",\"encoding\":\"JSON\"}},\
             \"eventMetadata\":{\"eventId\":\"e\",\"inferenceTime\":\"2026-04-29T00:00:00Z\"},\
             \"eventVersion\":\"0\"}\n",
        )
        .expect("write sagemaker capture");

        fixed_schedule_plan(trace_file_dataset_auto(directory.path()))
            .into_request()
            .expect("a capture directory passes the timing gate by type");
    }

    // The directory probe must not turn a non-implicit directory into a pass:
    // a `{"text": ...}` record matches no directory-capable loader, so no
    // implicit-timing format is detected, and a directory has no readable
    // first record, so the gate keeps rejecting exactly as the oracle's
    // `_check_timing_data` does for `is_dir`.
    #[test]
    fn fixed_schedule_directory_without_implicit_timing_still_rejects() {
        let directory = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            directory.path().join("prompts.jsonl"),
            "{\"text\":\"hello\"}\n",
        )
        .expect("write pool file");

        let error = fixed_schedule_plan(trace_file_dataset_auto(directory.path()))
            .into_request()
            .expect_err("a non-implicit directory must keep rejecting");
        assert!(
            format!("{error:#}").contains("has no timing data in its first record"),
            "unexpected error: {error:#}"
        );
    }

    // A directory with no `.jsonl` child yields a `(None, None)` probe, which
    // no builtin `can_load` matches, so the gate keeps its fail-closed
    // fall-through. This pins that no future loader starts accepting an empty
    // probe and silently admitting such a directory.
    #[test]
    fn fixed_schedule_empty_directory_still_rejects() {
        let directory = tempfile::tempdir().expect("tempdir");

        let error = fixed_schedule_plan(trace_file_dataset_auto(directory.path()))
            .into_request()
            .expect_err("an empty directory must keep rejecting");
        assert!(
            format!("{error:#}").contains("has no timing data in its first record"),
            "unexpected error: {error:#}"
        );
    }

    // A gzip-bodied `.jsonl` child is read as stored, not decoded: the
    // engine's `directory_starts_with_capture` and the oracle's plain-text
    // open both see the raw bytes, so the plan gate must not accept a
    // directory neither of them can detect. The gate keeps its early
    // rejection instead of passing and failing later at dataset build.
    #[test]
    fn fixed_schedule_gzip_bodied_directory_still_rejects() {
        use std::io::Write as _;

        let directory = tempfile::tempdir().expect("tempdir");
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder
            .write_all(
                b"{\"captureData\":{\"endpointInput\":{\"data\":\"{}\",\"encoding\":\"JSON\"}},\
                  \"eventMetadata\":{\"eventId\":\"e\",\"inferenceTime\":\"2026-04-29T00:00:00Z\"}}\n",
            )
            .expect("write gzip body");
        std::fs::write(
            directory.path().join("capture.jsonl"),
            encoder.finish().expect("finish gzip"),
        )
        .expect("write gzip child");

        let error = fixed_schedule_plan(trace_file_dataset_auto(directory.path()))
            .into_request()
            .expect_err("a gzip-bodied child must keep rejecting");
        assert!(
            format!("{error:#}").contains("has no timing data in its first record"),
            "unexpected error: {error:#}"
        );
    }

    // With no authored format and no implicit-timing detection, the gate
    // falls through to the bounded first-record probe unchanged: a CSV whose
    // header lacks the BurstGPT columns is not detected and is not JSON, and
    // a timing-free JSONL record carries no `timestamp`/`delay`, so both
    // reject with the oracle's no-timing-data message.
    #[test]
    fn fixed_schedule_auto_detect_falls_through_to_first_record_probe() {
        let directory = tempfile::tempdir().expect("tempdir");

        let csv = directory.path().join("partial.csv");
        std::fs::write(&csv, "Timestamp,Request tokens\n0.0,472\n").expect("write csv");
        let error = fixed_schedule_plan(trace_file_dataset_auto(&csv))
            .into_request()
            .expect_err("an undetected CSV must fall through to the first-record probe");
        assert!(
            format!("{error:#}").contains(
                "Phase 'profiling' uses fixed_schedule which requires timestamp or delay fields in the dataset, but dataset 'default' has no timing data in its first record"
            ),
            "unexpected error: {error:#}"
        );

        let jsonl = directory.path().join("trace.jsonl");
        std::fs::write(&jsonl, "{\"text\":\"hello\"}\n").expect("write trace");
        let error = fixed_schedule_plan(trace_file_dataset_auto(&jsonl))
            .into_request()
            .expect_err("a timing-free first record must keep rejecting");
        assert!(
            format!("{error:#}").contains(
                "Phase 'profiling' uses fixed_schedule which requires timestamp or delay fields in the dataset, but dataset 'default' has no timing data in its first record"
            ),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn fixed_schedule_auto_detected_trace_with_timestamp_passes_plan_time() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("trace.jsonl");
        std::fs::write(&path, "{\"timestamp\":125.5,\"text\":\"hello\"}\n").expect("write trace");
        fixed_schedule_plan(trace_file_dataset_auto(&path))
            .into_request()
            .expect("auto-detected trace with first-record timestamp resolves");
    }

    // Every declared export-sink overlay variant must stay executable even
    // while most of them are unconstructed declared-contract surface:
    // construct each one, materialize, and assert the wire
    // field it writes.
    #[test]
    fn otel_field_overlays_materialize_onto_the_export_sink() {
        let mut plan = PartialCanonicalPlan::from_config_v2(testing_run());
        plan.apply_overlay(CanonicalOverlay::OtelField(OtelOverlay::Field(
            OtelOp::Endpoint("http://collector:4317".to_owned()),
        )));
        plan.apply_overlay(CanonicalOverlay::OtelField(OtelOverlay::Field(
            OtelOp::Provider(Some("nvidia".to_owned())),
        )));
        plan.apply_overlay(CanonicalOverlay::OtelField(OtelOverlay::Field(
            OtelOp::BufferCapacity(Some(4096)),
        )));
        plan.apply_overlay(CanonicalOverlay::OtelField(OtelOverlay::Field(
            OtelOp::MaxBatchRecords(Some(512)),
        )));
        plan.apply_overlay(CanonicalOverlay::OtelField(OtelOverlay::Field(
            OtelOp::FlushIntervalSeconds(Some(2.5)),
        )));

        let request = plan.into_request().expect("otel field overlays resolve");
        let otel = request
            .run
            .cfg
            .export
            .expect("export")
            .otel
            .expect("otel sink");
        assert_eq!(otel.endpoint, "http://collector:4317");
        assert_eq!(otel.provider.as_deref(), Some("nvidia"));
        assert_eq!(otel.buffer_capacity, Some(4096));
        assert_eq!(otel.max_batch_records, Some(512));
        assert_eq!(otel.flush_interval_seconds, Some(2.5));
        // The absent-sink default mirrors the CLI wholesale rebuild base.
        assert!(otel.enabled);
        assert!(otel.stream_metrics_enabled);
        assert!(otel.stream_timing_enabled);
        assert!(otel.resource_attributes.is_empty());
    }

    #[test]
    fn wandb_field_overlays_materialize_onto_the_export_sink() {
        let mut plan = PartialCanonicalPlan::from_config_v2(testing_run());
        plan.apply_overlay(CanonicalOverlay::WandbField(WandbOverlay::Field(
            WandbOp::Entity(Some("acme".to_owned())),
        )));
        plan.apply_overlay(CanonicalOverlay::WandbField(WandbOverlay::Field(
            WandbOp::Project(Some("benchmarks".to_owned())),
        )));
        plan.apply_overlay(CanonicalOverlay::WandbField(WandbOverlay::Field(
            WandbOp::RunName(Some("run-1".to_owned())),
        )));

        let request = plan.into_request().expect("wandb field overlays resolve");
        let wandb = request
            .run
            .cfg
            .export
            .expect("export")
            .wandb
            .expect("wandb sink");
        assert_eq!(wandb.entity.as_deref(), Some("acme"));
        assert_eq!(wandb.project.as_deref(), Some("benchmarks"));
        assert_eq!(wandb.run_name.as_deref(), Some("run-1"));
        // The absent-sink default mirrors the CLI wholesale rebuild base.
        assert!(!wandb.online);
        assert!(wandb.tags.is_none());
        assert!(wandb.sync_url.is_none());
    }

    #[test]
    fn mlflow_field_overlays_materialize_onto_the_export_sink() {
        let mut plan = PartialCanonicalPlan::from_config_v2(testing_run());
        plan.apply_overlay(CanonicalOverlay::MlflowField(MlflowOverlay::Field(
            MlflowOp::TrackingUri(Some("http://mlflow:5000".to_owned())),
        )));
        plan.apply_overlay(CanonicalOverlay::MlflowField(MlflowOverlay::Field(
            MlflowOp::Experiment(Some("nightly".to_owned())),
        )));
        plan.apply_overlay(CanonicalOverlay::MlflowField(MlflowOverlay::Field(
            MlflowOp::RunName(Some("run-1".to_owned())),
        )));
        plan.apply_overlay(CanonicalOverlay::MlflowField(MlflowOverlay::Field(
            MlflowOp::ParentRunId(Some("parent-1".to_owned())),
        )));

        let request = plan.into_request().expect("mlflow field overlays resolve");
        let mlflow = request
            .run
            .cfg
            .export
            .expect("export")
            .mlflow
            .expect("mlflow sink");
        assert_eq!(mlflow.tracking_uri.as_deref(), Some("http://mlflow:5000"));
        assert_eq!(mlflow.experiment.as_deref(), Some("nightly"));
        assert_eq!(mlflow.run_name.as_deref(), Some("run-1"));
        assert_eq!(mlflow.parent_run_id.as_deref(), Some("parent-1"));
        // The absent-sink default mirrors the CLI wholesale rebuild base.
        assert!(mlflow.enabled);
        assert!(mlflow.artifact_globs.is_empty());
        assert!(mlflow.tags.is_empty());
        assert!(mlflow.params.is_empty());
    }

    // A CLI flag of one export sink keeps the YAML-authored others and
    // updates a YAML-authored sink field by field (the oracle's deep merge).
    #[test]
    fn cli_sink_operations_merge_over_yaml_sinks() {
        let mut run = testing_run();
        run.yaml_operations = vec![
            (
                "benchmark.otel",
                CanonicalOverlay::OtelField(OtelOverlay::Section),
            ),
            (
                "benchmark.wandb.project",
                CanonicalOverlay::WandbField(WandbOverlay::Field(WandbOp::Project(Some(
                    "yaml-project".to_owned(),
                )))),
            ),
            (
                "benchmark.wandb.entity",
                CanonicalOverlay::WandbField(WandbOverlay::Field(WandbOp::Entity(Some(
                    "yaml-entity".to_owned(),
                )))),
            ),
        ];
        let mut plan = PartialCanonicalPlan::from_config_v2(run);
        plan.apply_flag(
            "--wandb-project",
            CanonicalOverlay::WandbField(WandbOverlay::Field(WandbOp::Project(Some(
                "cli-project".to_owned(),
            )))),
        );

        let export = plan
            .into_request()
            .expect("overlays resolve")
            .run
            .cfg
            .export
            .expect("export");
        assert!(export.otel.is_some(), "the YAML otel sink survives");
        let wandb = export.wandb.expect("wandb sink");
        assert_eq!(wandb.project.as_deref(), Some("cli-project"));
        assert_eq!(wandb.entity.as_deref(), Some("yaml-entity"));
    }

    /// The resolved-plan readers replay the operation stack in layer order.
    /// A record-order read would pick whichever operation was inserted last;
    /// here the YAML-layer live transport is recorded after the CLI dry-run
    /// one, and the resolver still lands on the CLI value.
    #[test]
    fn resolved_transport_reads_layer_order_not_record_order() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply(
            OpSource::flag("--dry-run"),
            CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(Box::default()))),
        );
        plan.apply(
            OpSource::key("benchmark.endpoint"),
            CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::Http)),
        );
        assert!(
            matches!(
                plan.resolved_transport().expect("resolve transport"),
                AuthoredValue::Explicit(Transport::DryRun(_))
            ),
            "the CLI layer outranks the YAML layer regardless of insertion order"
        );
    }

    /// A CLI `--dry-run` switch selects the dry-run transport without
    /// re-authoring the analytic settings, so a Config-v2
    /// `benchmark.endpoint.dryRun` section's authored members must survive
    /// the overlay instead of being reset to the runtime defaults. Before the
    /// merge, the CLI `DryRun` transport (all members `None`) replaced the
    /// YAML one wholesale and the run reported the default 16 ms instead of
    /// the authored 800 ms.
    #[test]
    fn cli_dry_run_switch_preserves_config_authored_dry_run_settings() {
        let mut plan = PartialCanonicalPlan::cli_only();
        plan.apply(
            OpSource::key("benchmark.endpoint.dryRun"),
            CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(Box::new(
                DryRunConfig {
                    ttft_ms: Some(500.0),
                    itl_ms: Some(100.0),
                    clock: Some("sim".to_owned()),
                    ..DryRunConfig::default()
                },
            )))),
        );
        plan.apply(
            OpSource::flag("--dry-run"),
            CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(Box::default()))),
        );
        let AuthoredValue::Explicit(Transport::DryRun(resolved)) =
            plan.resolved_transport().expect("resolve transport")
        else {
            panic!("the dry-run transport must be selected");
        };
        assert_eq!(
            resolved.ttft_ms,
            Some(500.0),
            "the config-authored ttftMs must survive --dry-run"
        );
        assert_eq!(
            resolved.itl_ms,
            Some(100.0),
            "the config-authored itlMs must survive --dry-run"
        );
        assert_eq!(
            resolved.clock.as_deref(),
            Some("sim"),
            "the config-authored clock must survive --dry-run"
        );
    }

    /// The merge is per member: a CLI `--dry-run-*` value flag overrides only
    /// its own member and leaves the config-authored siblings in place.
    #[test]
    fn cli_dry_run_value_flag_overrides_only_its_member() {
        let mut plan = PartialCanonicalPlan::cli_only();
        // Record the CLI first: replay's layer sort, not insertion order, must
        // make its conflicting member win while keeping YAML-only siblings.
        plan.apply(
            OpSource::flag("--dry-run-ttft-ms"),
            CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(Box::new(
                DryRunConfig {
                    ttft_ms: Some(50.0),
                    ..DryRunConfig::default()
                },
            )))),
        );
        plan.apply(
            OpSource::key("benchmark.endpoint.dryRun"),
            CanonicalOverlay::Transport(AuthoredValue::Explicit(Transport::DryRun(Box::new(
                DryRunConfig {
                    ttft_ms: Some(500.0),
                    itl_ms: Some(100.0),
                    ..DryRunConfig::default()
                },
            )))),
        );
        let AuthoredValue::Explicit(Transport::DryRun(resolved)) =
            plan.resolved_transport().expect("resolve transport")
        else {
            panic!("the dry-run transport must be selected");
        };
        assert_eq!(
            resolved.ttft_ms,
            Some(50.0),
            "the CLI ttftMs wins its member"
        );
        assert_eq!(
            resolved.itl_ms,
            Some(100.0),
            "the config-authored itlMs survives the CLI ttftMs override"
        );
    }

    #[test]
    fn network_latency_boolean_overlays_preserve_fixed_fields() {
        for (automatic, expected_mean) in [(false, Some(5.0)), (true, None)] {
            let mut plan = PartialCanonicalPlan::cli_only();
            plan.apply(
                OpSource::key("benchmark.networkLatency.meanMs"),
                CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMsExact(Some(5.0))),
            );
            plan.apply(
                OpSource::key("benchmark.networkLatency.pingInterval"),
                CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::PingInterval(1.5)),
            );
            plan.apply_flag(
                "--network-latency-automatic",
                CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Automatic(automatic)),
            );
            let resolved = plan.materialized_network_latency();
            assert_eq!(resolved.enabled, automatic);
            assert_eq!(resolved.mean_ms, expected_mean);
            assert_eq!(resolved.ping_interval, 1.5);
        }

        let mut fixed = PartialCanonicalPlan::cli_only();
        fixed.apply_flag(
            "--network-latency-automatic",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::Automatic(false)),
        );
        fixed.apply_flag(
            "--network-latency-mean",
            CanonicalOverlay::NetworkLatency(NetworkLatencyOverlay::MeanMs(5.0)),
        );
        let resolved = fixed.materialized_network_latency();
        assert!(resolved.enabled);
        assert_eq!(resolved.mean_ms, Some(5.0));
    }
}

#[cfg(test)]
mod parquet_planning_probe_tests {
    use std::sync::Arc;

    use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use serde_json::json;

    use super::*;

    fn write_parquet(path: &std::path::Path, with_timestamp: bool) {
        let message = if with_timestamp {
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); REQUIRED INT64 timestamp; }"
        } else {
            "message schema { REQUIRED BYTE_ARRAY text (UTF8); }"
        };
        let schema = Arc::new(parse_message_type(message).unwrap());
        let mut bytes = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
            let mut group = writer.next_row_group().unwrap();
            let mut text = group.next_column().unwrap().unwrap();
            text.typed::<ByteArrayType>()
                .write_batch(&[ByteArray::from(b"hello".to_vec())], None, None)
                .unwrap();
            text.close().unwrap();
            if with_timestamp {
                let mut timestamp = group.next_column().unwrap().unwrap();
                timestamp
                    .typed::<Int64Type>()
                    .write_batch(&[1_000], None, None)
                    .unwrap();
                timestamp.close().unwrap();
            }
            group.close().unwrap();
            writer.close().unwrap();
        }
        std::fs::write(path, &bytes).unwrap();
    }

    #[test]
    fn plan_time_probe_reads_a_parquet_first_record() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        let probe = bounded_path_probe_with(&path, None)
            .unwrap()
            .expect("probe");
        assert_eq!(probe.value, Some(json!({"text": "hello"})));
        assert_eq!(probe.path, Some(path));
    }

    #[test]
    fn fixed_schedule_timing_is_detected_from_a_parquet_first_record() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, true);

        assert!(trace_first_record_has_timing_with(&path, None, "profiling", None).unwrap());
    }

    #[test]
    fn fixed_schedule_timing_is_absent_without_a_timing_column() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        assert!(!trace_first_record_has_timing_with(&path, None, "profiling", None).unwrap());
    }

    /// The detection probe's record is reused by the timing probe, so the gate
    /// reads the file once instead of twice. The shared record must give the
    /// same answer as the standalone projected read.
    #[test]
    fn a_precomputed_parquet_record_serves_the_timing_probe() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, true);

        let probe = parquet_file_probe(&path).unwrap();
        assert!(probe.is_some(), "a parquet file is pre-probed");
        assert!(
            trace_first_record_has_timing_with(&path, None, "profiling", probe.as_ref()).unwrap()
        );
        assert!(trace_first_record_has_timing_with(&path, None, "profiling", None).unwrap());
    }

    #[test]
    fn a_precomputed_empty_parquet_record_reports_absent_timing() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        let probe = parquet_file_probe(&path).unwrap();
        assert!(probe.is_some(), "a parquet file is pre-probed");
        assert!(
            !trace_first_record_has_timing_with(&path, None, "profiling", probe.as_ref()).unwrap()
        );
    }

    /// Only a regular Parquet file is pre-probed: a directory keeps its two
    /// separate probe paths, and a non-Parquet file is not probed here at all.
    #[test]
    fn only_a_regular_parquet_file_is_pre_probed() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(&path, b"{\"text\":\"hello\"}\n").unwrap();
        assert_eq!(parquet_file_probe(&path).unwrap(), None);

        write_parquet(&directory.path().join("rows.parquet"), true);
        assert_eq!(parquet_file_probe(directory.path()).unwrap(), None);
    }

    #[test]
    fn a_timestamped_jsonl_directory_keeps_the_oracle_no_timing_result() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("rows.jsonl"),
            b"{\"timestamp\":1000}\n",
        )
        .unwrap();
        assert!(
            !trace_first_record_has_timing_with(
                directory.path(),
                Some("mooncake_trace"),
                "profiling",
                None,
            )
            .unwrap()
        );
    }

    #[test]
    fn a_parquet_shard_directory_uses_its_timing_probe() {
        let directory = tempfile::tempdir().unwrap();
        write_parquet(&directory.path().join("train-00000-of-00001.parquet"), true);
        assert!(
            trace_first_record_has_timing_with(
                directory.path(),
                Some("hf_parquet"),
                "profiling",
                None,
            )
            .unwrap()
        );
    }

    /// A Baseten capture may carry a column the generic reader refuses
    /// (binary, date, decimal). The planning probe must report the record as
    /// absent rather than fail, so the schema-only loader keeps first refusal
    /// from the path and `IMPLICIT_TIMING_FORMATS` accepts the run.
    #[test]
    fn a_baseten_capture_with_an_unsupported_column_still_detects() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("capture.parquet");
        let schema = Arc::new(
            parse_message_type(
                "message schema { REQUIRED INT64 timestamp_start_unix_ms; \
                 REQUIRED BYTE_ARRAY prompt (UTF8); REQUIRED INT64 input_tokens; \
                 REQUIRED INT64 output_tokens; REQUIRED BYTE_ARRAY blob; }",
            )
            .unwrap(),
        );
        let mut bytes = Vec::new();
        {
            let mut writer =
                SerializedFileWriter::new(&mut bytes, schema, Default::default()).unwrap();
            let mut group = writer.next_row_group().unwrap();
            let mut timestamp = group.next_column().unwrap().unwrap();
            timestamp
                .typed::<Int64Type>()
                .write_batch(&[1_000], None, None)
                .unwrap();
            timestamp.close().unwrap();
            let mut prompt = group.next_column().unwrap().unwrap();
            prompt
                .typed::<ByteArrayType>()
                .write_batch(&[ByteArray::from(b"hello".to_vec())], None, None)
                .unwrap();
            prompt.close().unwrap();
            for value in [10_i64, 4] {
                let mut column = group.next_column().unwrap().unwrap();
                column
                    .typed::<Int64Type>()
                    .write_batch(&[value], None, None)
                    .unwrap();
                column.close().unwrap();
            }
            let mut blob = group.next_column().unwrap().unwrap();
            blob.typed::<ByteArrayType>()
                .write_batch(&[ByteArray::from(vec![0u8, 255, 1])], None, None)
                .unwrap();
            blob.close().unwrap();
            group.close().unwrap();
            writer.close().unwrap();
        }
        std::fs::write(&path, &bytes).unwrap();

        let probe = bounded_path_probe_with(&path, None)
            .unwrap()
            .expect("probe");
        assert_eq!(
            probe.value, None,
            "a generically unreadable shard probes as absent, not as an error"
        );
        // The stock registry registers `baseten_trace` (it lives in the
        // baseten format crate, not the core bundle).
        let detected = testing_catalog()
            .dataset_formats
            .detect(&probe, &path.display().to_string())
            .expect("the schema-only loader keeps first refusal");
        assert_eq!(detected.name, "baseten_trace");
    }

    /// A symlinked shard is refused rather than followed, so planning cannot
    /// silently report absent timing for a path ingestion would follow.
    #[cfg(unix)]
    #[test]
    fn a_symlinked_parquet_file_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real.parquet");
        write_parquet(&real, true);
        let link = directory.path().join("link.parquet");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        assert!(trace_first_record_has_timing_with(&link, None, "profiling", None).is_err());
    }

    // The oracle's `reject_parquet_without_reader`
    // (`config/flags/_converter_dataset.py:1510`) runs at CLI conversion, so a
    // declared format that cannot read local Parquet fails in the authoring
    // process instead of worker-side at dataset build.

    fn dataset_plan(dataset: Dataset) -> PartialCanonicalPlan {
        PartialCanonicalPlan::from_config_v2(PartialCanonicalRun {
            config: PartialConfig {
                datasets: PartialDatasets {
                    config: Some(vec![dataset]),
                    ..PartialDatasets::default()
                },
                ..testing_config()
            },
            ..testing_run()
        })
    }

    fn file_dataset(path: &std::path::Path, format: &str) -> Dataset {
        serde_json::from_value(json!({
            "type": "file",
            "path": path.to_string_lossy(),
            "format": format,
            "sampling": "sequential",
            "options": {}
        }))
        .expect("file dataset fixture")
    }

    #[test]
    fn a_declared_parquet_reading_format_passes_the_plan_time_gate() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        dataset_plan(file_dataset(&path, "single_turn"))
            .into_request()
            .expect("single_turn reads local Parquet");
    }

    /// A public-dataset format loads through `load_public_rows`, which reads a
    /// local Parquet file through `jsonl_or_json_rows`. The gate must not
    /// refuse it just because the format is not Parquet-native.
    #[test]
    fn a_public_dataset_format_reads_a_local_parquet_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        dataset_plan(file_dataset(&path, "sharegpt"))
            .into_request()
            .expect("sharegpt loads through the public-dataset reader, which reads Parquet");
    }

    #[test]
    fn a_declared_format_that_cannot_read_parquet_fails_at_plan_time() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        let error = dataset_plan(file_dataset(&path, "mooncake_trace"))
            .into_request()
            .expect_err("mooncake_trace opens its input as JSONL lines");
        assert!(
            format!("{error:#}").contains(
                "Dataset format 'mooncake_trace' does not read parquet files; \
                 convert the data to JSONL or choose a format that reads parquet"
            ),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn a_single_file_parquet_format_refuses_a_shard_directory_at_plan_time() {
        let directory = tempfile::tempdir().unwrap();
        let shards = directory.path().join("shards");
        std::fs::create_dir(&shards).unwrap();
        write_parquet(&shards.join("train-00000-of-00001.parquet"), true);

        let error = dataset_plan(file_dataset(&shards, "baseten_trace"))
            .into_request()
            .expect_err("baseten_trace reads one file, not a shard directory");
        assert!(
            format!("{error:#}").contains(
                "Dataset format 'baseten_trace' reads a single parquet or Arrow file, \
                 not a directory of shards"
            ),
            "unexpected error: {error:#}"
        );
    }

    /// The gate is Parquet-only: a JSONL input keeps its own format's reader
    /// even when that format cannot read Parquet.
    #[test]
    fn a_jsonl_input_is_not_gated_by_the_parquet_format_check() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl");
        std::fs::write(
            &path,
            "{\"timestamp\":1.0,\"input_length\":1,\"output_length\":1,\"hash_ids\":[1]}\n",
        )
        .unwrap();

        dataset_plan(file_dataset(&path, "mooncake_trace"))
            .into_request()
            .expect("a JSONL trace is not Parquet input");
    }

    /// A loader that reads Parquet shard sets keeps accepting a directory, so
    /// the gate refuses only the single-file formats.
    #[test]
    fn a_parquet_reading_format_accepts_a_shard_directory() {
        let directory = tempfile::tempdir().unwrap();
        let shards = directory.path().join("shards");
        std::fs::create_dir(&shards).unwrap();
        write_parquet(&shards.join("train-00000-of-00001.parquet"), false);

        dataset_plan(file_dataset(&shards, "single_turn"))
            .into_request()
            .expect("single_turn reads a directory of Parquet shards");
    }

    /// A built-in graph format has no dataset loader: its input compiler opens
    /// the source as text, so it is refused like any other format without a
    /// Parquet reader. This is the oracle's own
    /// `dag_jsonl`/`tracelab`/`weka_trace` case
    /// (`tests/unit/config/test_parquet_format_guard.py`).
    #[test]
    fn a_graph_format_refuses_parquet_input_at_plan_time() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.parquet");
        write_parquet(&path, false);

        let error = dataset_plan(file_dataset(&path, "dag_jsonl"))
            .into_request()
            .expect_err("dag_jsonl opens its input as JSONL");
        assert!(
            format!("{error:#}").contains(
                "Dataset format 'dag_jsonl' does not read parquet files; \
                 convert the data to JSONL or choose a format that reads parquet"
            ),
            "unexpected error: {error:#}"
        );
    }

    #[test]
    fn all_custom_speed_bench_formats_opt_into_full_passes() {
        for format in [
            "speed_bench",
            "speed_bench_qualitative",
            "speed_bench_throughput_1k",
            "speed_bench_throughput_2k",
            "speed_bench_throughput_8k",
            "speed_bench_throughput_16k",
            "speed_bench_throughput_32k",
            "speed_bench_throughput_100k",
        ] {
            assert!(
                custom_dataset_full_pass_by_default(format).unwrap(),
                "{format} must opt into full passes"
            );
        }
        assert!(!custom_dataset_full_pass_by_default("sharegpt").unwrap());
    }
}
