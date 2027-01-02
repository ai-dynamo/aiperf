// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral dataset policy and direct input adapters.

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use crate::dataset::Dataset;
use crate::dataset::dataset_timing::{LoadContentIdentity, LoadSource};
use crate::dataset::loader::{AcquisitionPolicy, DatasetSource};
use crate::dataset::loaders::compose::TracePromptStoragePolicy;
use crate::dataset::synthesis::generator::SyntheticMediaGeneratorFactory;
use aiperf_core::endpoints::EndpointDescriptor;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::rng::RngRoot;
use anyhow::{Context, Result, anyhow, ensure};
use async_trait::async_trait;
use serde::{Deserialize, Deserializer, de::Error as _};
use serde_json::{Map, Value, value::RawValue};

use aiperf_core::protocol::protocol_dto::ModelsSpec;
use {
    crate::input::dataset_builders::FileDatasetBuildContext,
    crate::input::dataset_builders::SyntheticDatasetBuildContext,
    crate::input::dataset_builders::build_file_dataset_with_format,
    crate::input::dataset_builders::build_public_dataset,
    crate::input::dataset_builders::build_synthetic_dataset,
    crate::input::dataset_builders::distribution,
};

/// Selected public dataset source and loader configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicDatasetSpec {
    /// Exact system prompt applied to every composed conversation.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Authored context mode, outranking the format-, endpoint-, and
    /// shape-derived values. Decoded straight into the dataset enum, whose
    /// serde spellings `aiperf_core::config::model::dataset::ContextMode` mirrors.
    #[serde(default)]
    pub context_mode: Option<crate::dataset::model::ConversationContextMode>,
    /// Output-length fallback for records without an authored limit.
    #[serde(default)]
    pub osl: Option<DistributionSpec>,
    /// Config-v2 public dataset name, retained for diagnostics.
    pub name: String,
    /// Native loader registration name.
    pub format: String,
    /// Corpus-wide interpretation of timestamps nested inside Weka subagent
    /// markers (`auto`, `absolute`, or `relative`); only valid for Weka public
    /// datasets.
    #[serde(default)]
    pub weka_nested_timestamp_basis: Option<String>,
    /// Fully resolved remote source.
    pub source: PublicDatasetSourceSpec,
    /// Conversation sampling strategy.
    #[serde(default = "default_sampling_strategy")]
    pub sampling: String,
    /// Optional row/conversation cap.
    #[serde(default)]
    pub entries: Option<usize>,
    /// Author-intent provenance for `entries` (the oracle's
    /// `_entries_explicit` sentinel): `Some(true)` when the count was named
    /// directly, `Some(false)` when the CLI backfilled it from
    /// `--num-conversations`/`--request-count`, `None` for a programmatically
    /// authored config (a present `entries` is then explicit intent).
    #[serde(default)]
    pub entries_explicit: Option<bool>,
    /// End a multi-turn conversation as soon as one of its turns is truncated
    /// by the output-token cap. `None` resolves to the loader's default.
    #[serde(default)]
    pub end_conversation_on_truncation: Option<bool>,
    /// Dataset-local seed overriding the run seed.
    #[serde(default)]
    pub random_seed: Option<u64>,
    /// Shared prompt-source selection for synthesized prompt content.
    #[serde(default)]
    pub prompts: Option<PromptSelectionSpec>,
    /// Recorded-graph synthesis block (t* trajectory-start window, idle-gap cap,
    /// cache-bust target). Threaded so the public recorded-graph path applies the
    /// same trajectory snapshot the file path does; absent for non-recorded
    /// public datasets (then the path defaults to full replay).
    #[serde(default)]
    pub synthesis: Option<TraceSynthesisSpec>,
    /// Dataset-level cache-bust policy; `synthesis.cache_bust_target` wins.
    #[serde(default)]
    pub cache_bust: Option<DatasetCacheBustSpec>,
    /// Fetch remote `http(s)://` image URLs at dataset generation and inline
    /// them as `data:` URLs, for servers that cannot resolve URLs themselves.
    #[serde(default)]
    pub prefetch_media_urls: bool,
    /// Validated loader/composer options from plugin metadata and Config v2.
    #[serde(default)]
    pub options: Map<String, Value>,
}

/// Network source for a resolved public dataset.
#[derive(Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum PublicDatasetSourceSpec {
    /// Generic pinned or authored URL.
    Url {
        /// JSON/JSONL/CSV/Parquet URL.
        url: String,
    },
    /// Hugging Face Dataset Viewer or revision-pinned repository source.
    HuggingFace {
        /// Namespace/repository identifier.
        dataset: String,
        /// Dataset configuration/subset.
        subset: String,
        /// Dataset split.
        split: String,
        /// Optional immutable or symbolic revision.
        #[serde(default)]
        revision: Option<String>,
    },
    /// Exactly one file of a Hugging Face dataset repository, downloaded into
    /// the shared hub cache and read as a local file of the dataset's format.
    /// Only authored graph formats (`dag_jsonl`, `conditional_graph`) accept it.
    HuggingFaceFile {
        /// Namespace/repository identifier.
        dataset: String,
        /// Repository-relative file path; refused unless it stays inside the
        /// repository.
        path: String,
        /// Optional immutable or symbolic revision; absent means `main`.
        #[serde(default)]
        revision: Option<String>,
    },
}

/// Shared prompt-source selection for non-synthetic dataset kinds.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptSelectionSpec {
    /// Prompt corpus selector when authored.
    #[serde(default)]
    pub corpus: Option<String>,
}

/// Selected file/inline dataset configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileDatasetSpec {
    /// Exact system prompt applied to every composed conversation.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Authored context mode, outranking the format-, endpoint-, and
    /// shape-derived values. Decoded straight into the dataset enum, whose
    /// serde spellings `aiperf_core::config::model::dataset::ContextMode` mirrors.
    #[serde(default)]
    pub context_mode: Option<crate::dataset::model::ConversationContextMode>,
    /// Absolute resolved path, or an authored `s3://` reference that the
    /// dataset build materializes into the local cache before any loader
    /// reads it. Mutually exclusive with records.
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// Exact remote source version pinned during the parent's access stage.
    #[serde(default)]
    pub resolved_version: Option<String>,
    /// Content digest selected during the parent's access stage.
    #[serde(default)]
    pub resolved_sha256: Option<String>,
    /// Inline records in the exact Config-v2 shape, retained as authored
    /// JSON text so recorded identifiers wider than the 64-bit JSON number
    /// domain survive to the adapter's typed decode (which fails closed on
    /// out-of-domain values rather than rounding them through `f64`).
    #[serde(default)]
    pub records: Option<Box<RawValue>>,
    /// Native loader name, or empty for structural auto-detection.
    #[serde(default)]
    pub format: String,
    /// Corpus-wide interpretation of timestamps nested inside Weka subagent
    /// markers (`auto`, `absolute`, or `relative`); only valid for Weka file
    /// formats.
    #[serde(default)]
    pub weka_nested_timestamp_basis: Option<String>,
    /// Conversation sampling strategy.
    #[serde(default = "default_sampling_strategy")]
    pub sampling: String,
    /// Optional row cap applied before composition.
    #[serde(default)]
    pub entries: Option<usize>,
    /// Dataset-local seed overriding the run seed.
    #[serde(default)]
    pub random_seed: Option<u64>,
    /// Output-length fallback for rows without an authored limit.
    #[serde(default)]
    pub osl: Option<DistributionSpec>,
    /// Hash block size used for hash-id trace replay and synthesis.
    #[serde(default)]
    pub block_size: Option<usize>,
    /// End a multi-turn conversation as soon as one of its turns is truncated
    /// by the output-token cap. `None` resolves to the loader's default.
    #[serde(default)]
    pub end_conversation_on_truncation: Option<bool>,
    /// Shared prompt-source selection for synthesized prompt content.
    #[serde(default)]
    pub prompts: Option<PromptSelectionSpec>,
    /// Optional native trace transformation and caps.
    #[serde(default)]
    pub synthesis: Option<TraceSynthesisSpec>,
    /// Recorded-agent replay policy for the `agent_recording` graph adapter.
    #[serde(default)]
    pub graph: Option<aiperf_core::config::model::dataset::RecordedAgentGraphConfig>,
    /// Dataset-level cache-bust policy; `synthesis.cache_bust_target` wins.
    #[serde(default)]
    pub cache_bust: Option<DatasetCacheBustSpec>,
    /// Fetch remote `http(s)://` image URLs at dataset generation and inline
    /// them as `data:` URLs, for servers that cannot resolve URLs themselves.
    /// Default keeps authored URLs unchanged (dispatch sends them as-is).
    #[serde(default)]
    pub prefetch_media_urls: bool,
    /// Loader/composer-specific options after Config-v2 validation.
    #[serde(default)]
    pub options: Map<String, Value>,
}

/// Dataset-level cache-bust policy projected from Config v2 `dataset.cache_bust`.
///
/// The recorded-graph path reads `synthesis.cache_bust_target` first; this block
/// is the equivalent authored spelling when no synthesis block carries it.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetCacheBustSpec {
    /// Marker target name; absent or `"none"` disables marker injection.
    #[serde(default)]
    pub target: Option<String>,
    /// Append the trajectory's RID digest to media UUIDs.
    #[serde(default)]
    pub media_uuids: bool,
}

/// Trace synthesis configuration.
///
/// Decoding is gated by the hand-written [`Deserialize`] impl below; the derived
/// body lives on the private `TraceSynthesisSpecDef` mirror.
#[derive(Clone)]
pub struct TraceSynthesisSpec {
    /// Optional corpus selector used by trajectory replay.
    pub corpus: Option<String>,
    /// Timestamp divisor.
    pub speedup_ratio: f64,
    /// Shared-prefix length multiplier.
    pub prefix_len_multiplier: f64,
    /// Independent prefix-root count.
    pub prefix_root_multiplier: u64,
    /// Unique-prompt length multiplier.
    pub prompt_len_multiplier: f64,
    /// Output-length multiplier.
    pub output_len_multiplier: f64,
    /// Original-row filter and transformed-length cap.
    pub max_isl: Option<u64>,
    /// Final output-length cap. Recorded graph applies this only for
    /// WEKA/TraceLab; Dynamo/AIPerf preserve recorded budgets and disclose non-application.
    pub max_osl: Option<u32>,
    /// Replay recorded client think time instead of the end-to-start gap for
    /// WEKA/TraceLab; when true, Dynamo/AIPerf preserve recorded timing and disclose non-application.
    pub use_think_time_only: bool,
    /// Recorded-graph per-trace peak context filter.
    pub max_context_length: Option<u64>,
    /// Whether outer graph selection may wrap a finite corpus.
    pub allow_dataset_wrap: Option<bool>,
    /// Runtime per-tree profiling idle cap for WEKA; absent means uncapped.
    pub idle_gap_cap_seconds: Option<f64>,
    /// Lower trajectory-start bound as a fraction of the replayable span.
    /// Absent is unauthored: the graph doors read the pair as the `[0.0, 0.0]`
    /// sentinel (full replay, no `t*` windowing).
    pub trajectory_start_min_ratio: Option<f64>,
    /// Upper trajectory-start bound as a fraction of the replayable span.
    /// Absent is unauthored (see [`TraceSynthesisSpec::trajectory_start_min_ratio`]).
    pub trajectory_start_max_ratio: Option<f64>,
    /// Deterministic trajectory-start sampling seed.
    pub t_star_random_seed: u64,
    /// Recorded-graph recycle strategy: `sequential`, `shuffle`, or `random`.
    /// Matched Unicode-case/hyphen-insensitively without trimming, like the
    /// dataset-level sampler registry and the Python oracle's
    /// `_normalize_name`; any other value is refused at graph prepare.
    pub dataset_sampling_strategy: Option<String>,
    /// Cache-bust target; absent or `"none"` disables marker injection.
    pub cache_bust_target: Option<String>,
}

/// Serde image of [`TraceSynthesisSpec`], deliberately private.
///
/// Deriving on the public type -- directly or through `remote = "Self"` -- leaves
/// a validation-free `deserialize` reachable as an inherent method, which wins
/// name resolution over the gated trait method and is indistinguishable at the
/// call site. Field drift is a compile error: the generated body constructs
/// `TraceSynthesisSpec` by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields, remote = "TraceSynthesisSpec")]
struct TraceSynthesisSpecDef {
    #[serde(default)]
    corpus: Option<String>,
    speedup_ratio: f64,
    prefix_len_multiplier: f64,
    prefix_root_multiplier: u64,
    prompt_len_multiplier: f64,
    output_len_multiplier: f64,
    #[serde(default)]
    max_isl: Option<u64>,
    #[serde(default)]
    max_osl: Option<u32>,
    #[serde(default)]
    use_think_time_only: bool,
    #[serde(default)]
    max_context_length: Option<u64>,
    #[serde(default)]
    allow_dataset_wrap: Option<bool>,
    #[serde(default)]
    idle_gap_cap_seconds: Option<f64>,
    #[serde(default)]
    trajectory_start_min_ratio: Option<f64>,
    #[serde(default)]
    trajectory_start_max_ratio: Option<f64>,
    #[serde(default)]
    t_star_random_seed: u64,
    #[serde(default)]
    dataset_sampling_strategy: Option<String>,
    #[serde(default)]
    cache_bust_target: Option<String>,
}

impl TraceSynthesisSpec {
    /// Apply [`aiperf_core::protocol::validate_trajectory_start_window`] at this decode.
    ///
    /// Direct `--execute-v2` requests carry canonical configs that never enter
    /// this direct-run boundary, so this is the other door onto
    /// `WindowTStarSampler`.
    /// Omitting both keys is the `[0.0, 0.0]` sentinel (full replay). A `max`
    /// alone is a live `[0.0, max]` window, and so is `min: 0.0` alone; only a
    /// positive `min` without a `max` is refused here, because it would silently
    /// invert into `(min, 0.0)` — and the message names the omission rather
    /// than the `0.0` it lowers to.
    fn validate_trajectory_window(&self) -> Result<(), String> {
        let (min_ratio, max_ratio) = (
            self.trajectory_start_min_ratio,
            self.trajectory_start_max_ratio,
        );
        aiperf_core::protocol::validate_trajectory_start_window(
            ("trajectory_start_min_ratio", min_ratio),
            ("trajectory_start_max_ratio", max_ratio),
        )?;
        match (min_ratio, max_ratio) {
            (Some(min_ratio), None) if min_ratio > 0.0 => Err(format!(
                "trajectory_start_min_ratio ({min_ratio}) was authored without \
                 trajectory_start_max_ratio, which is absent and lowers to 0.0; \
                 author both bounds or neither"
            )),
            _ => Ok(()),
        }
    }
}

impl<'de> Deserialize<'de> for TraceSynthesisSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let spec = TraceSynthesisSpecDef::deserialize(deserializer)?;
        spec.validate_trajectory_window()
            .map_err(D::Error::custom)?;
        Ok(spec)
    }
}

fn default_sampling_strategy() -> String {
    "sequential".into()
}

/// Native synthetic dataset configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticDatasetSpec {
    /// Exact system prompt applied to every generated conversation.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Authored context mode, outranking the format-, endpoint-, and
    /// shape-derived values. Decoded straight into the dataset enum, whose
    /// serde spellings `aiperf_core::config::model::dataset::ContextMode` mirrors.
    #[serde(default)]
    pub context_mode: Option<crate::dataset::model::ConversationContextMode>,
    /// Number of reusable conversations.
    pub entries: usize,
    /// Dataset-local seed overriding the run seed for generation and sampling.
    #[serde(default)]
    pub random_seed: Option<u64>,
    /// Conversation sampling policy.
    #[serde(default = "default_sampling_strategy")]
    pub sampling: String,
    /// Optional text generation configuration.
    #[serde(default)]
    pub prompts: Option<SyntheticPromptsSpec>,
    /// Optional shared-prefix or per-session context configuration.
    #[serde(default)]
    pub prefix_prompts: Option<SyntheticPrefixPromptsSpec>,
    /// Turns per conversation.
    #[serde(default = "one_distribution")]
    pub turns: DistributionSpec,
    /// Inter-turn delay in milliseconds.
    #[serde(default = "zero_distribution")]
    pub turn_delay_ms: DistributionSpec,
    /// Multiplicative delay scale.
    #[serde(default = "one_f64")]
    pub turn_delay_ratio: f64,
    /// Optional synthetic images.
    #[serde(default)]
    pub images: Option<SyntheticImageSpec>,
    /// Optional synthetic audio.
    #[serde(default)]
    pub audio: Option<SyntheticAudioSpec>,
    /// Optional synthetic video.
    #[serde(default)]
    pub video: Option<SyntheticVideoSpec>,
    /// Optional query/passage shape for ranking endpoints.
    #[serde(default)]
    pub rankings: Option<SyntheticRankingsSpec>,
    /// End a multi-turn conversation as soon as one of its turns is truncated
    /// by the output-token cap. `None` resolves to the loader's default.
    #[serde(default)]
    pub end_conversation_on_truncation: Option<bool>,
}

/// Synthetic prompt distributions.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticPromptsSpec {
    /// Input sequence length distribution; absent disables text generation.
    #[serde(default)]
    pub isl: Option<DistributionSpec>,
    /// Output sequence length distribution; absent leaves the server limit unset.
    #[serde(default)]
    pub osl: Option<DistributionSpec>,
    /// Hash block size retained for Config-v2 completeness. Synthetic rows have no hash IDs.
    #[serde(default)]
    pub block_size: Option<usize>,
    /// Prompt corpus selector (`sonnet`, `coding`, or `random` when authored).
    #[serde(default)]
    pub corpus: Option<String>,
    /// Independently generated prompt values per turn.
    #[serde(default = "one_usize")]
    pub batch_size: usize,
    /// Paired ISL/OSL mixture, which takes precedence over independent lengths.
    #[serde(default)]
    pub sequence_distribution: Option<Vec<SequenceDistributionEntrySpec>>,
    /// Uniform random ISL/OSL window ratio.
    #[serde(default)]
    pub random_range_ratio: Option<aiperf_core::config::model::random_range::RandomRangeRatioInput>,
    /// Reference random-corpus behavior (`vllm` or `sglang`).
    #[serde(default)]
    pub random_corpus_style: aiperf_core::config::model::random_range::RandomCorpusStyle,
    /// Fraction of prompts, in `[0, 1]`, that reuse a shared leading token prefix
    /// so a server KV cache observes prefix hits. The default `0.0` keeps every
    /// prompt unique.
    #[serde(default)]
    pub prefix_reuse_fraction: f64,
    /// Fraction of each reusing prompt's input length, in `[0, 1]`, occupied by
    /// the shared prefix.
    #[serde(default = "default_prefix_reuse_ratio")]
    pub prefix_reuse_ratio: f64,
    /// Per-conversation cache-bust marker policy.
    #[serde(default)]
    pub cache_bust: Option<DatasetCacheBustSpec>,
}

/// One paired input/output sequence-length bucket.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceDistributionEntrySpec {
    /// Input distribution; Config v2 reduces non-normal variants to their expected value.
    pub isl: DistributionSpec,
    /// Output distribution; Config v2 reduces non-normal variants to their expected value.
    pub osl: DistributionSpec,
    /// Percentage probability.
    pub probability: f64,
}

/// Synthetic shared-prefix and conversation-context shape.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticPrefixPromptsSpec {
    /// Number of reusable first-turn prefixes.
    #[serde(default)]
    pub pool_size: Option<usize>,
    /// Tokens in each reusable prefix.
    #[serde(default)]
    pub length: Option<usize>,
    /// Tokens in the one shared system prompt.
    #[serde(default)]
    pub shared_system_length: Option<usize>,
    /// Tokens in each per-session user context.
    #[serde(default)]
    pub user_context_length: Option<usize>,
}

/// Synthetic image configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticImageSpec {
    /// Images generated per turn.
    pub batch_size: usize,
    /// Width distribution in pixels.
    pub width: DistributionSpec,
    /// Height distribution in pixels.
    pub height: DistributionSpec,
    /// PNG, JPEG, or per-image random selection.
    pub format: SyntheticImageFormatSpec,
    /// `noise`, `assets` (both case-insensitive), or an absolute local source
    /// directory.
    pub source: String,
    /// Selection policy for finite source pools.
    pub source_sampling: SourceImageSamplingSpec,
}

/// Image encoding accepted on the run wire.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticImageFormatSpec {
    /// PNG.
    Png,
    /// JPEG.
    Jpeg,
    /// Randomly select PNG or JPEG per generated image.
    Random,
}

/// Source-image selection policy.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceImageSamplingSpec {
    /// Independent draws with replacement.
    RandomWithReplacement,
    /// Shuffled cycles without replacement.
    ShuffleCycle,
    /// Sorted cycles.
    SequentialCycle,
}

/// Synthetic audio configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticAudioSpec {
    /// Audio clips generated per turn.
    pub batch_size: usize,
    /// Duration distribution in seconds.
    pub length: DistributionSpec,
    /// WAV or MP3 output.
    pub format: SyntheticAudioFormatSpec,
    /// Candidate sample rates in kHz.
    pub sample_rates: Vec<f64>,
    /// Candidate PCM bit depths.
    pub depths: Vec<u16>,
    /// Mono or stereo.
    pub channels: u16,
}

/// Synthetic audio encoding.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticAudioFormatSpec {
    /// PCM WAV.
    Wav,
    /// MP3.
    Mp3,
}

/// Synthetic video configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticVideoSpec {
    /// Videos generated per turn.
    pub batch_size: usize,
    /// Duration in seconds.
    pub duration: f64,
    /// Frames per second.
    pub fps: u32,
    /// Optional frame width; native defaults apply when absent.
    #[serde(default)]
    pub width: Option<u32>,
    /// Optional frame height; native defaults apply when absent.
    #[serde(default)]
    pub height: Option<u32>,
    /// MP4 or WebM container.
    pub format: SyntheticVideoFormatSpec,
    /// FFmpeg video codec.
    pub codec: String,
    /// Deterministic frame-generation algorithm.
    pub synth_type: SyntheticVideoPatternSpec,
    /// Optional embedded generated audio track.
    pub audio: SyntheticVideoAudioSpec,
}

/// Synthetic video container.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticVideoFormatSpec {
    /// MP4.
    Mp4,
    /// WebM.
    Webm,
}

/// Synthetic video frame pattern.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntheticVideoPatternSpec {
    /// Animated geometric shapes.
    MovingShapes,
    /// Grid and frame clock.
    GridClock,
    /// Random noise frames.
    Noise,
}

/// Embedded video-audio configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticVideoAudioSpec {
    /// Sample rate in kHz.
    pub sample_rate: f64,
    /// Zero disables audio; one and two select mono/stereo.
    pub channels: u16,
    /// Optional FFmpeg audio codec.
    #[serde(default)]
    pub codec: Option<String>,
    /// PCM source bit depth.
    pub depth: u16,
}

/// Synthetic query/passage shape used by ranking endpoints.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SyntheticRankingsSpec {
    /// Passage count distribution.
    pub passages: DistributionSpec,
    /// Tokens per passage.
    pub passage_tokens: DistributionSpec,
    /// Query token distribution.
    pub query_tokens: DistributionSpec,
}

/// Config-v2 sampling distribution after Pydantic normalization.
#[derive(Clone)]
pub enum DistributionSpec {
    /// Deterministic value.
    Fixed(FixedDistributionSpec),
    /// Positive normal distribution.
    Normal(NormalDistributionSpec),
    /// Real-space mean/median log-normal distribution.
    LogNormal(LogNormalDistributionSpec),
    /// Weighted mixture.
    Multimodal(MultimodalDistributionSpec),
    /// Discrete weighted values.
    Empirical(EmpiricalDistributionSpec),
}

impl<'de> Deserialize<'de> for DistributionSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        // `arbitrary_precision` represents buffered numbers as maps, so dispatch
        // through `Value` before decoding the concrete numeric variant.
        let value = Value::deserialize(deserializer)?;
        let (has_peaks, has_points, has_median, has_stddev, has_value) = {
            let object = value
                .as_object()
                .ok_or_else(|| D::Error::custom("distribution must be a JSON object"))?;
            (
                object.contains_key("peaks"),
                object.contains_key("points"),
                object.contains_key("median"),
                object.contains_key("stddev"),
                object.contains_key("value"),
            )
        };
        let decoded = if has_peaks {
            DistributionSpec::Multimodal(from_value_variant(value)?)
        } else if has_points {
            DistributionSpec::Empirical(from_value_variant(value)?)
        } else if has_median {
            DistributionSpec::LogNormal(from_value_variant(value)?)
        } else if has_stddev {
            DistributionSpec::Normal(from_value_variant(value)?)
        } else if has_value {
            DistributionSpec::Fixed(from_value_variant(value)?)
        } else {
            return Err(D::Error::custom(
                "distribution object must contain one of: value, mean+stddev, mean+median, peaks, points",
            ));
        };
        Ok(decoded)
    }
}

/// Decode one concrete distribution variant from a buffered [`Value`], mapping
/// the `serde_json` error into the caller's deserializer error type.
fn from_value_variant<T, E>(value: Value) -> Result<T, E>
where
    T: serde::de::DeserializeOwned,
    E: serde::de::Error,
{
    serde_json::from_value(value).map_err(E::custom)
}

/// Deterministic distribution configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedDistributionSpec {
    /// Constant value.
    pub value: f64,
    /// Optional lower bound.
    #[serde(default)]
    pub min: Option<f64>,
    /// Optional upper bound.
    #[serde(default)]
    pub max: Option<f64>,
}

/// Normal distribution configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormalDistributionSpec {
    /// Mean.
    pub mean: f64,
    /// Standard deviation.
    pub stddev: f64,
    /// Optional lower bound.
    #[serde(default)]
    pub min: Option<f64>,
    /// Optional upper bound.
    #[serde(default)]
    pub max: Option<f64>,
}

/// Log-normal distribution configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogNormalDistributionSpec {
    /// Real-space mean.
    pub mean: f64,
    /// Real-space median.
    pub median: f64,
    /// Optional lower bound.
    #[serde(default)]
    pub min: Option<f64>,
    /// Optional upper bound.
    #[serde(default)]
    pub max: Option<f64>,
}

/// Weighted mixture configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultimodalDistributionSpec {
    /// Weighted component distributions.
    pub peaks: Vec<PeakSpec>,
    /// Optional lower bound.
    #[serde(default)]
    pub min: Option<f64>,
    /// Optional upper bound.
    #[serde(default)]
    pub max: Option<f64>,
}

/// One weighted mixture component.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeakSpec {
    /// Nested distribution.
    pub distribution: DistributionSpec,
    /// Relative non-negative weight.
    pub weight: f64,
}

/// Discrete empirical configuration.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmpiricalDistributionSpec {
    /// Weighted discrete values.
    pub points: Vec<EmpiricalPointSpec>,
    /// Optional lower bound.
    #[serde(default)]
    pub min: Option<f64>,
    /// Optional upper bound.
    #[serde(default)]
    pub max: Option<f64>,
}

/// One discrete value and weight.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmpiricalPointSpec {
    /// Sampled value.
    pub value: f64,
    /// Relative positive weight.
    pub weight: f64,
}

fn one_distribution() -> DistributionSpec {
    DistributionSpec::Fixed(FixedDistributionSpec {
        value: 1.0,
        min: None,
        max: None,
    })
}

fn zero_distribution() -> DistributionSpec {
    DistributionSpec::Fixed(FixedDistributionSpec {
        value: 0.0,
        min: None,
        max: None,
    })
}

const fn one_f64() -> f64 {
    1.0
}

const fn one_usize() -> usize {
    1
}

const fn default_prefix_reuse_ratio() -> f64 {
    0.5
}

/// Coordinator-local endpoint identity used to prepare a resident dataset.
///
/// The table is intentionally retained with the resident dataset rather than
/// reconstructed from profiles at source construction. Worker-local endpoint
/// tables remain independently prepared through the execution factory.
#[derive(Clone)]
pub struct ResidentDatasetEndpointBinding {
    table: std::sync::Arc<aiperf_core::endpoints::PreparedEndpointTable>,
    pub default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
}

impl ResidentDatasetEndpointBinding {
    pub fn new(
        table: std::sync::Arc<aiperf_core::endpoints::PreparedEndpointTable>,
        default: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    ) -> Self {
        Self { table, default }
    }

    pub fn resolver(
        &self,
    ) -> Result<std::rc::Rc<dyn crate::multiturn::PreparedTurnEndpointResolver>> {
        Ok(std::rc::Rc::new(
            crate::multiturn::PreparedEndpointTableResolver::shared(
                self.table.clone(),
                self.default.clone(),
            )?,
        ))
    }
}

/// Python dataset-manager inputs policy, keyed by the detected loader type.
fn skips_inputs_json(format: &str, public_name: Option<&str>) -> bool {
    matches!(
        format,
        "mooncake_trace"
            | "bailian_trace"
            | "burst_gpt_trace"
            | "sagemaker_data_capture"
            | "raw_payload"
            | "inputs_json"
            | "weka_trace"
            | "tracelab"
            | "baseten_trace"
    ) || public_name.is_some_and(|name| {
        name == "weka_hf"
            || name == "mooncake_hf"
            || name.starts_with("semianalysis_cc_traces_weka")
    })
}

/// Canonical result of one dataset-input adapter load.
pub struct PreparedDatasetInput {
    /// Canonical endpoint-bound resident dataset used by every scheduled phase.
    pub dataset: Arc<Dataset>,
    /// Exact coordinator endpoint identity used when the resident dataset was
    /// prepared. Absent until scheduled lowering publishes the immutable dataset.
    pub resident_endpoint_binding: Option<ResidentDatasetEndpointBinding>,
    /// Dataset-local seed overriding the run root.
    pub random_seed: Option<u64>,
    /// Fallback requested output length for rows without one.
    pub default_output_tokens: usize,
    /// Whether the detected dataset type omits the Python-compatible inputs artifact.
    pub skip_inputs_json: bool,
    /// Canonical loader format selected during preparation; absent for synthesis.
    pub detected_input_format: Option<String>,
    /// Resolved ordinary scheduled marker policy, separate from AgentX reset semantics.
    pub cache_bust_target: Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    /// Whether resolved request projections suffix media UUIDs with the RID digest.
    pub cache_bust_media_uuids: bool,
    /// Resolved static marker placement for agentic replay; absent for other inputs.
    /// Execution must not infer this policy from composed message bytes or identities.
    pub agentic_cache_bust_target:
        Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>,
    /// Side-channel subagent join-gate specs for the `agentic_replay` timing
    /// mode (empty for every non-agentic dataset). Carried alongside the
    /// intentionally DAG-free composed dataset and threaded into
    /// `AgenticReplayConfig` at phase-plan build time.
    pub agentic_trees: std::sync::Arc<Vec<crate::scheduling::agentic_tree::TreeSpec>>,
    /// Concurrency-lane plan for trajectory agentic replay (empty otherwise).
    pub agentic_lanes: std::sync::Arc<crate::scheduling::agentic_tree::AgenticLanePlan>,
    /// Type-erased cross-phase accelerated cache-warmup handoff carrier (Python
    /// warmup→profiling `ConversationState` handoff). Empty for every non-agentic
    /// or non-accelerated dataset; `lower_legacy_agentic` installs a live carrier
    /// only when `--agentic-cache-warmup-duration` is set. Threaded into both
    /// agentic `AgenticReplayConfig` instances at phase-plan build time.
    pub warmup_handoff: crate::scheduling::agentic_tree::WarmupHandoffCarrierAny,
    /// Resolved `end_conversation_on_truncation`: end a multi-turn conversation
    /// as soon as one of its turns is truncated at the output-token cap.
    pub end_conversation_on_truncation: bool,
    /// Redacted remote source identity and downloaded-file provenance.
    /// Runtime-only: never serialized into a run request.
    pub remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
}

impl PreparedDatasetInput {
    /// Resolve marker placement without treating an ordinary policy as AgentX reset evidence.
    pub fn marker_target(
        &self,
    ) -> Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget> {
        self.agentic_cache_bust_target.or(self.cache_bust_target)
    }

    /// Select the complete immutable resident dataset in authored insertion order.
    pub fn full_view(&self) -> crate::dataset::ResidentDatasetView {
        crate::dataset::ResidentDatasetView::full(self.dataset.clone())
    }
}

/// Census inputs for one scheduled run's retained-memory publications.
///
/// The scheduled engine publishes exactly two censuses per run — admission and
/// final — through the shared publication sink. Its on-demand cell is never
/// serviced by this engine today: every scheduled call site passes
/// `on_demand: None`, and a `capture_memory_inventory` control command is
/// rejected as unavailable upstream rather than silently dropped.
pub struct ScheduledMemoryCensus {
    /// Publication sink and (currently unwired here) on-demand request cell.
    pub publication: crate::scheduling::memory_inventory::MemoryInventoryPublication,
    /// The admitted resident dataset every scheduled phase reads. `None` only
    /// for agent runs, which admit sessions over a task corpus rather than a
    /// resident dataset (static accuracy runs carry the evaluator's resident
    /// dataset here): the root census then walks nothing and the coverage says
    /// so instead of claiming empty classes. Holding this `Arc` does not
    /// extend the dataset's lifetime — the admitted plans and the run's
    /// dataset plan retain it through the final census regardless.
    pub dataset: Option<Arc<Dataset>>,
}

/// Record the prepared endpoint-bound resident dataset into one root retained
/// census, walked once through the dataset crate's own visitors.
///
/// This is a traversal entry point, not a new leaf visitor: conversation,
/// program, and segment-store accounting stays owned by `crate::dataset`.
pub fn record_scheduled_dataset_root(tracker: &mut MemoryTracker, dataset: &Arc<Dataset>) {
    if tracker.enter_shared(dataset) {
        tracker.inline_value("dataset.root.resident_owner", dataset.as_ref());
        dataset.record_memory(tracker);
    }
}

/// Inputs shared by all backend-neutral dataset source adapters.
pub struct DatasetInputContext<'a> {
    /// Runtime-only interruption while materializing the source.
    pub cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Frozen compile-time dataset-format (loader) registry.
    pub dataset_formats: &'a crate::dataset::loaders::LoaderRegistry,
    /// Authored model selection policy.
    pub models: &'a ModelsSpec,
    /// Run-level deterministic RNG root.
    pub run_rng_root: RngRoot,
    /// Fully prepared tokenizer implementation.
    pub tokenizer: &'a dyn TextTokenizer,
    /// Whether the selected endpoint expects ranking-shaped synthesis.
    pub rankings: bool,
    /// Exact descriptor selected for dataset representation and validation.
    pub endpoint_descriptor: &'static EndpointDescriptor,
    /// Endpoint-level extra request fields visible to format loaders. The map
    /// is borrowed from the resolved run and never serialized or logged here.
    pub endpoint_extra: Option<&'a serde_json::Map<String, serde_json::Value>>,
    /// Trace prompt storage policy selected by the execution backend.
    pub trace_prompt_storage: Arc<dyn TracePromptStoragePolicy>,
    /// Synthetic-media generation/publication policy selected by the backend.
    pub media_generator_factory: Arc<dyn SyntheticMediaGeneratorFactory>,
    /// Request-wrapper overhead deducted from synthetic prompt lengths.
    pub prompt_budget: crate::dataset::synthesis::prompt_budget::PromptBudget,
    /// Trace timestamp window the run's fixed-schedule phases select; trace
    /// loaders drop out-of-window rows before grouping sessions.
    pub trace_window: crate::dataset::TraceWindow,
    /// Fixed-schedule phase name when the execution must verify first-record timing.
    pub fixed_schedule_phase: Option<&'a str>,
    /// Largest request count across the run's profiling phases; bounds
    /// streaming public-dataset loads.
    pub profiling_request_cap: Option<u64>,
    /// Opt-in product-path phase timing; `None` on every measured run.
    pub load_timing: Option<&'a crate::dataset::dataset_timing::DatasetLoadTimingRecorder>,
    /// Caller-owned media policy installed after native prefetch selection.
    ///
    /// The hosted seam sets this so a media reference is refused before any
    /// file or network I/O; a live run leaves it `None` and keeps the native
    /// resolver choice.
    pub media_resolver: Option<Arc<dyn crate::dataset::MediaResolver>>,
}

/// One direct authored dataset-source adapter.
#[async_trait(?Send)]
pub trait DatasetInputAdapter: fmt::Debug + Send + Sync {
    /// Stable Config-v2 source discriminator.
    fn source_type(&self) -> &'static str;

    /// Strictly decode and load the authored source exactly once.
    async fn load(
        &self,
        raw: &RawValue,
        context: &DatasetInputContext<'_>,
    ) -> Result<PreparedDatasetInput>;
}

/// Injected open resolver for dataset-input adapters.
#[async_trait(?Send)]
pub trait DatasetInputAdapterResolver: fmt::Debug + Send + Sync {
    /// Select the adapter from the source discriminator and retain its loaded
    /// canonical dataset as the first shared runtime representation.
    async fn load(
        &self,
        raw: &RawValue,
        context: &DatasetInputContext<'_>,
    ) -> Result<PreparedDatasetInput>;

    /// Acquisition policy shared by paths that resolve a file reference before
    /// invoking a synchronous source loader. Every resolver declares it
    /// explicitly so an offline host cannot silently downgrade to network access.
    fn acquisition(&self) -> AcquisitionPolicy;
}

/// Deterministic built-in dataset-input adapter composition.
pub struct BuiltinRunnerDatasetInputAdapterResolver {
    adapters: BTreeMap<&'static str, Arc<dyn DatasetInputAdapter>>,
    acquisition: AcquisitionPolicy,
}

impl fmt::Debug for BuiltinRunnerDatasetInputAdapterResolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BuiltinRunnerDatasetInputAdapterResolver")
            .field("source_types", &self.adapters.keys().collect::<Vec<_>>())
            .field("acquisition", &self.acquisition)
            .finish_non_exhaustive()
    }
}

impl Default for BuiltinRunnerDatasetInputAdapterResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl BuiltinRunnerDatasetInputAdapterResolver {
    /// Compose all built-in source adapters in deterministic ID order, with
    /// network acquisition.
    pub fn new() -> Self {
        Self::with_acquisition(AcquisitionPolicy::default())
    }

    /// Compose all built-in source adapters under an explicit acquisition
    /// policy.
    ///
    /// [`AcquisitionPolicy::CacheOnly`] serves public Hugging Face sources and
    /// remote file references from verified caches alone and refuses whatever
    /// it cannot prove cached; nothing reaches the network.
    pub fn with_acquisition(acquisition: AcquisitionPolicy) -> Self {
        let adapters: [Arc<dyn DatasetInputAdapter>; 3] = [
            Arc::new(SyntheticDatasetInputAdapter),
            Arc::new(FileDatasetInputAdapter {
                acquisition: acquisition.clone(),
            }),
            Arc::new(PublicDatasetInputAdapter {
                acquisition: acquisition.clone(),
            }),
        ];
        Self {
            adapters: adapters
                .into_iter()
                .map(|adapter| (adapter.source_type(), adapter))
                .collect(),
            acquisition,
        }
    }
}

#[derive(Deserialize)]
// Keeping only the discriminator makes Serde skip unknown fields through
// `IgnoredAny` instead of allocating an adapter-owned `Value` tree.
struct DatasetInputIdentity {
    #[serde(rename = "type")]
    source_type: String,
}

#[async_trait(?Send)]
impl DatasetInputAdapterResolver for BuiltinRunnerDatasetInputAdapterResolver {
    fn acquisition(&self) -> AcquisitionPolicy {
        self.acquisition.clone()
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &DatasetInputContext<'_>,
    ) -> Result<PreparedDatasetInput> {
        // Decode only the discriminator so the selected adapter owns the full load.
        let identity: DatasetInputIdentity = serde_json::from_str(raw.get())
            .context("decoding dataset-input adapter discriminator")?;
        let adapter = self
            .adapters
            .get(identity.source_type.as_str())
            .ok_or_else(|| {
                anyhow!(
                    "no dataset-input adapter is registered for source type {:?}",
                    identity.source_type
                )
            })?;
        tracing::debug!("authored dataset input load");
        adapter.load(raw, context).await
    }
}

#[derive(Debug)]
struct SyntheticDatasetInputAdapter;

#[derive(Debug)]
struct FileDatasetInputAdapter {
    acquisition: AcquisitionPolicy,
}

#[derive(Debug)]
struct PublicDatasetInputAdapter {
    acquisition: AcquisitionPolicy,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum SyntheticDatasetInput {
    Synthetic(SyntheticDatasetSpec),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum FileDatasetInput {
    File(FileDatasetSpec),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum PublicDatasetInput {
    Public(PublicDatasetSpec),
}

/// Decode an authored dataset source through `serde_json::Value`.
///
/// Every adapter source is an internally tagged (`#[serde(tag = "type")]`) enum
/// whose payload nests [`DistributionSpec`] fields with a hand-written
/// key-dispatching deserializer. serde's internally tagged machinery buffers
/// input through `serde::__private::de::Content`, and serde_json's streaming
/// `from_str` populates that buffer in a form those nested float fields fail to
/// match, so a valid `{"value": 4.0}` distribution is rejected. The
/// `serde_json::Value` deserializer buffers the same content correctly, so
/// routing every source decode through a `Value` sidesteps the streaming-only
/// defect while preserving each variant's strict field checking.
fn decode_dataset_source<T>(raw: &RawValue) -> serde_json::Result<T>
where
    T: serde::de::DeserializeOwned,
{
    serde_json::from_value(serde_json::from_str::<Value>(raw.get())?)
}

/// Probe every authored source member as its exact raw text in one pass.
///
/// The internally-tagged `Value` decode below cannot carry `records` (serde
/// `Content` buffering cannot perform the raw-token handshake, and the 64-bit
/// `Value` number domain would round records-wide integer lexemes), so that
/// member is retained as authored text and removed before the typed decode.
/// Collecting the whole member map in the same pass keeps the document scanned
/// once: only the small remaining members are re-read into `Value` for the
/// tagged decode. Last-wins duplicated-member semantics match the `Value` map
/// the typed decode reads.
fn raw_source_members(raw: &RawValue) -> serde_json::Result<BTreeMap<String, Box<RawValue>>> {
    struct MembersProbe(BTreeMap<String, Box<RawValue>>);
    impl<'de> Deserialize<'de> for MembersProbe {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct ProbeVisitor;
            impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
                type Value = MembersProbe;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a dataset source object")
                }
                fn visit_map<A: serde::de::MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> Result<Self::Value, A::Error> {
                    let mut members = BTreeMap::new();
                    while let Some((key, value)) = map.next_entry::<String, Box<RawValue>>()? {
                        members.insert(key, value);
                    }
                    Ok(MembersProbe(members))
                }
            }
            deserializer.deserialize_map(ProbeVisitor)
        }
    }
    serde_json::from_str::<MembersProbe>(raw.get()).map(|probe| probe.0)
}

/// Decode the file dataset source, retaining the exact authored `records`
/// member text. Serde's internally tagged machinery buffers every member
/// through `serde::__private::de::Content`, which cannot perform the
/// `RawValue` newtype handshake (its `deserialize_newtype_struct` forwards to
/// `visit_newtype_struct`, which the raw boxed visitor does not implement), so
/// a non-null `records` member would fail the tagged decode before any
/// re-attachment ran. One probe therefore retains every top-level member as
/// exact raw text (a duplicated member keeps its last occurrence); `records`
/// is taken from that map as-is, and only the remaining members are re-parsed
/// into the `Value` object the tagged decode reads (the `Value` hop described
/// on the source decode above).
fn decode_file_dataset_spec(raw: &RawValue) -> serde_json::Result<FileDatasetSpec> {
    let mut members = raw_source_members(raw)?;
    // An explicit `null` member decodes to `None` on the `Option` field, so it
    // is dropped rather than retained as the literal `null` text. Comparing the
    // text is exact: `RawValue` captures the bare value token without
    // surrounding whitespace, so an authored `null` is always exactly `null`.
    let records = members
        .remove("records")
        .filter(|records| records.get() != "null");
    let value = Value::Object(
        members
            .into_iter()
            .map(|(key, member)| Ok((key, serde_json::from_str::<Value>(member.get())?)))
            .collect::<serde_json::Result<_>>()?,
    );
    let FileDatasetInput::File(mut spec) = serde_json::from_value::<FileDatasetInput>(value)?;
    spec.records = records;
    Ok(spec)
}

/// Refuse a blank verbatim system prompt, or one the endpoint would never send
/// because it has no system role.
pub fn validate_system_prompt_endpoint(
    system_prompt: Option<&str>,
    endpoint: &EndpointDescriptor,
) -> Result<()> {
    let Some(system_prompt) = system_prompt else {
        return Ok(());
    };
    ensure!(
        !system_prompt.trim().is_empty(),
        "system prompt cannot be empty or whitespace-only"
    );
    ensure!(
        endpoint.consumes_system_message(),
        "system prompt is not supported by endpoint type {:?} (no system role), so the text \
         would never reach the wire; supported endpoint types: {}",
        endpoint.id,
        system_message_endpoint_types()
    );
    Ok(())
}

/// The endpoint types that accept a system message, derived from the registry
/// rather than written out here.
///
/// Derive the diagnostic from registry capabilities so it stays aligned with
/// endpoint admission.
fn system_message_endpoint_types() -> String {
    let Ok(registry) = aiperf_core::endpoints::EndpointRegistry::builtin() else {
        // The message still names the endpoint that was refused, so an
        // unavailable registry degrades the explanation rather than the refusal.
        return "unavailable".to_owned();
    };
    let mut ids: Vec<_> = registry
        .canonical_ids()
        .filter_map(|id| {
            let descriptor = registry.resolve_factory(id).ok()?.descriptor();
            descriptor
                .consumes_system_message()
                .then_some(descriptor.id)
        })
        .collect();
    ids.sort_unstable();
    ids.join(", ")
}

fn validate_synthetic_system_prompt(spec: &SyntheticDatasetSpec) -> Result<()> {
    let Some(_system_prompt) = spec.system_prompt.as_deref() else {
        if spec
            .prompts
            .as_ref()
            .and_then(|prompts| prompts.cache_bust.as_ref())
            .and_then(|cache_bust| cache_bust.target.as_deref())
            == Some("warmup_isolation_system")
        {
            let has_generated_system = spec
                .prefix_prompts
                .as_ref()
                .is_some_and(|prefixes| prefixes.shared_system_length.is_some());
            ensure!(
                has_generated_system,
                "cache_bust=warmup_isolation_system requires a shared system prompt, but no \
                 shared_system_length or verbatim system prompt is configured"
            );
        }
        return Ok(());
    };
    if let Some(prefixes) = spec.prefix_prompts.as_ref() {
        ensure!(
            prefixes.shared_system_length.is_none(),
            "system_prompt and prefix_prompts.shared_system_length are mutually exclusive: \
             both fill the system message"
        );
        ensure!(
            !prefixes.pool_size.is_some_and(|value| value > 0)
                && !prefixes.length.is_some_and(|value| value > 0),
            "system_prompt and prefix_prompts.pool_size/length are mutually exclusive: both \
             fill the system-message prefix slot"
        );
    }
    Ok(())
}

pub(crate) fn scheduled_cache_bust_target(
    target: Option<&str>,
) -> Result<Option<aiperf_core::model::exchange::cache_bust::CacheBustTarget>> {
    match target {
        None | Some("none") => Ok(None),
        Some(target) => serde_json::from_value(serde_json::Value::String(target.to_owned()))
            .map(Some)
            .context("invalid scheduled cache-bust target"),
    }
}

#[async_trait(?Send)]
impl DatasetInputAdapter for SyntheticDatasetInputAdapter {
    fn source_type(&self) -> &'static str {
        "synthetic"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &DatasetInputContext<'_>,
    ) -> Result<PreparedDatasetInput> {
        let SyntheticDatasetInput::Synthetic(spec) =
            decode_dataset_source(raw).context("decoding synthetic dataset source")?;
        if let Some(timing) = context.load_timing {
            timing.note_source(LoadSource {
                kind: "synthetic",
                path: None,
                is_remote_ref: false,
                resolved_path: None,
                name: None,
                seed: spec.random_seed.or(context.run_rng_root.seed()),
                content: LoadContentIdentity::unobserved(LoadContentIdentity::SYNTHETIC_NO_BYTES),
            });
        }
        validate_system_prompt_endpoint(
            spec.system_prompt.as_deref(),
            context.endpoint_descriptor,
        )?;
        validate_synthetic_system_prompt(&spec)?;
        let rng_root = spec
            .random_seed
            .map_or(context.run_rng_root, |seed| RngRoot::new(Some(seed)));
        let default_output_tokens = synthetic_default_output_tokens(&spec)?;
        let dataset = {
            let _build = context
                .load_timing
                .map(|timing| timing.span("synthetic_build"));
            build_synthetic_dataset(
                &spec,
                SyntheticDatasetBuildContext {
                    cancellation: context.cancellation.clone(),
                    dataset_formats: context.dataset_formats,
                    models: context.models,
                    rng_root,
                    tokenizer: context.tokenizer,
                    rankings: context.rankings,
                    media_generator_factory: context.media_generator_factory.clone(),
                    prompt_budget: context.prompt_budget.clone(),
                    requires_raw_token_ids: context.endpoint_descriptor.requires_raw_token_ids,
                    token_context_policy: context.endpoint_descriptor.token_context_policy,
                    load_timing: context.load_timing,
                },
            )
            .await?
        };
        {
            let _validate = context
                .load_timing
                .map(|timing| timing.span("validate_endpoint"));
            dataset.validate_for_endpoint(context.endpoint_descriptor)?;
        }
        Ok(PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: None,
            random_seed: spec.random_seed,
            default_output_tokens,
            skip_inputs_json: false,
            remote_provenance: None,
            cache_bust_target: scheduled_cache_bust_target(
                spec.prompts
                    .as_ref()
                    .and_then(|prompts| prompts.cache_bust.as_ref())
                    .and_then(|cache_bust| cache_bust.target.as_deref()),
            )?,
            cache_bust_media_uuids: spec
                .prompts
                .as_ref()
                .and_then(|prompts| prompts.cache_bust.as_ref())
                .is_some_and(|cache_bust| cache_bust.media_uuids),
            agentic_cache_bust_target: None,
            agentic_trees: std::sync::Arc::default(),
            agentic_lanes: std::sync::Arc::default(),
            warmup_handoff: crate::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            end_conversation_on_truncation: resolve_end_conversation_on_truncation(
                spec.end_conversation_on_truncation,
                None,
                None,
            ),
        })
    }
}

/// Marker carried separately from converter-seeded phase field paths.
///
/// CLI lowering inserts `phases.@profiling.requests` for its implicit bound,
/// so that path cannot establish user-authored stop intent. This marker is
/// added only when the CLI or Config-v2 source explicitly supplies a stop.
pub const AUTHORED_PROFILING_STOP_FIELD: &str = "authored.profiling.stop_condition";

/// Whether the authored profiling phase carries an explicit stop condition.
///
/// Resolved phase defaults (including the implicit request floor) and warmup
/// limits do not qualify. Only the explicit compiled provenance marker counts.
pub fn has_authored_profiling_stop(run: &aiperf_core::config::model::BenchmarkRun) -> bool {
    has_authored_profiling_stop_in_config(&run.cfg)
}

/// Config-v2 equivalent of [`has_authored_profiling_stop`].
pub fn has_authored_profiling_stop_in_config(
    cfg: &aiperf_core::config::model::BenchmarkConfig,
) -> bool {
    let fields = cfg.input_config_fields.as_ref();
    if fields.is_some_and(|fields| fields.contains(AUTHORED_PROFILING_STOP_FIELD)) {
        return true;
    }
    // Config-v2 phase indices are source-authored. The canonical
    // `phases.@profiling.requests` selector is deliberately excluded because
    // CLI lowering also writes it for the implicit request bound.
    cfg.phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .enumerate()
        .any(|(index, phase)| {
            if aiperf_core::config::model::phase::infer_phase_role(
                &phase.common.name,
                phase.common.kind,
            ) != Some(aiperf_core::config::model::phase::PhaseRole::Profiling)
            {
                return false;
            }
            if matches!(
                phase.kind,
                aiperf_core::config::model::phase::PhaseKind::FixedSchedule { .. }
            ) {
                return true;
            }
            fields.is_some_and(|fields| {
                ["requests", "sessions", "duration"]
                    .iter()
                    .any(|field| fields.contains(&format!("phases.{index}.{field}")))
            })
        })
}

/// Resolved endpoint dialect used for remote manifest compatibility checks.
///
/// A typed run normally carries its endpoint explicitly. Test and admission
/// projections that omit it use the same canonical default as Config v2.
pub fn canonical_endpoint_type(run: &aiperf_core::config::model::BenchmarkRun) -> String {
    run.cfg
        .endpoint
        .as_ref()
        .map(|endpoint| endpoint.endpoint_type.0.clone())
        .unwrap_or_else(crate::resolve::options::canonical_options::endpoint::default_endpoint_type)
}

/// Optional dataset-authored context bound used for manifest shortfall warnings.
pub fn file_synthesis_max_context_length(
    file: &aiperf_core::config::model::dataset::FileDataset,
) -> Option<u64> {
    file.synthesis.as_ref()?.get("max_context_length")?.as_u64()
}

/// Validate that a resolved remote graph format has a native remote loader.
///
/// The resolver applies this immediately after manifest format reconciliation,
/// before any corpus data request. Execution applies it again as a backstop for
/// prepared archives and other controller-adopted sources.
pub fn validate_remote_graph_family(format: &str) -> Result<()> {
    if aiperf_core::config::model::workload_kind::is_builtin_graph_format(format)
        && !matches!(format, "dag_jsonl" | "weka_trace" | "tracelab")
    {
        anyhow::bail!(
            "remote {format} graph inputs are not supported; supported remote graph formats are \
             dag_jsonl, weka_trace, and tracelab"
        );
    }
    Ok(())
}

/// Validate a resolved remote graph format and its execution stop contract.
///
/// Manifest or sidecar discovery can happen after Kubernetes admission, so the
/// outer host pin and the controller's pod-side adoption both apply this same
/// check instead of trusting an unresolved early-planning decision.
pub fn validate_remote_graph_execution(format: &str, has_stop_condition: bool) -> Result<()> {
    validate_remote_graph_family(format)?;
    if format == "dag_jsonl" {
        anyhow::ensure!(
            has_stop_condition,
            "a remote dag_jsonl dataset requires an explicit stop condition: pass \
             --request-count, --num-conversations, or --benchmark-duration"
        );
    }
    Ok(())
}

/// Verify first-record timing at the execution boundary for fixed schedules.
pub fn validate_fixed_schedule_remote_record(
    path: &std::path::Path,
    format: Option<&str>,
    phase: &str,
) -> Result<()> {
    if format.is_some_and(|format| {
        aiperf_core::config::validate::IMPLICIT_TIMING_FORMATS.contains(&format)
    }) {
        return Ok(());
    }
    let has_timing = if crate::dataset::loader::parquet::is_parquet_input(path)? {
        let Some(record) = crate::dataset::loader::parquet::first_parquet_value_projected(
            path,
            &["timestamp", "delay", "turns"],
        )?
        else {
            anyhow::bail!("Phase '{phase}' has no first record to verify timing against");
        };
        aiperf_core::config::validate::record_has_timing(&record, format)
    } else {
        let record = crate::dataset::loaders::first_data_record_line_bounded(
            path,
            crate::dataset::loader::JsonlFraming::Universal,
            crate::dataset::remote::sniff::MAX_FIRST_LINE_BYTES,
        )
        .map_err(|_| {
            anyhow::anyhow!("Phase '{phase}' has an invalid first record for timing validation")
        })?;
        let Some(record) = record else {
            anyhow::bail!("Phase '{phase}' has no first record to verify timing against");
        };
        let Ok(record) = serde_json::from_slice::<serde_json::Value>(
            crate::dataset::loader::trim_jsonl_line(&record),
        ) else {
            anyhow::bail!("Phase '{phase}' has an invalid first record for timing validation");
        };
        aiperf_core::config::validate::record_has_timing(&record, format)
    };
    anyhow::ensure!(
        has_timing,
        "Phase '{phase}' uses fixed_schedule which requires timestamp or delay fields in the dataset, but the remote first record has no timing data"
    );
    Ok(())
}

#[cfg(test)]
mod fixed_schedule_remote_record_tests {
    #[test]
    fn remote_first_record_validation_is_bounded_and_crlf_aware() {
        let directory = tempfile::tempdir().expect("first-record fixture");
        let path = directory.path().join("trace.jsonl");
        std::fs::write(
            &path,
            b"{\"_format\":{\"id\":\"mooncake_trace\",\"format_version\":1}}\r\n{\"timestamp\":1,\"input\":\"hello\"}\r\n",
        )
        .expect("write header and CRLF trace");
        super::validate_fixed_schedule_remote_record(&path, Some("mooncake_trace"), "profiling")
            .expect("universal CRLF framing accepts the timestamped record");

        let oversized = vec![b' '; crate::dataset::remote::sniff::MAX_FIRST_LINE_BYTES + 1];
        std::fs::write(&path, oversized).expect("write oversized record");
        let error = super::validate_fixed_schedule_remote_record(
            &path,
            Some("mooncake_trace"),
            "profiling",
        )
        .expect_err("an oversized first record must fail within the byte bound");
        assert!(error.to_string().contains("invalid first record"));
    }
}

/// Replace a remote `--input-file` reference with the local path its bytes were
/// materialized to, and adopt the `aiperf.json` manifest's format when the run
/// did not author one.
///
/// The CLI keeps a remote reference exactly as authored (it is not a filesystem
/// path, so canonicalizing it would fail), and this is the one place a file
/// dataset is built for a run. A local path is left untouched.
#[cfg(feature = "remote-datasets")]
async fn materialize_remote_input(
    spec: &mut FileDatasetSpec,
    endpoint_type: &str,
    acquisition: &AcquisitionPolicy,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>> {
    materialize_remote_path(
        &mut spec.path,
        &mut spec.format,
        &mut spec.options,
        RemotePathContext::new(
            Some(endpoint_type),
            spec.resolved_version.as_deref(),
            spec.resolved_sha256.as_deref(),
            acquisition,
        ),
    )
    .await
}

#[cfg(feature = "remote-datasets")]
pub(crate) struct RemotePathContext<'a> {
    pub(crate) endpoint_type: Option<&'a str>,
    pub(crate) authored_profiling_stop: bool,
    pub(crate) resolved_version: Option<&'a str>,
    pub(crate) resolved_sha256: Option<&'a str>,
    pub(crate) offline: bool,
    pub(crate) cache_root: Option<&'a std::path::Path>,
    /// Hub authority captured by the owning acquisition policy.
    pub(crate) hf_endpoint: &'a str,
    /// Whether the download may attach the ambient `.netrc` credential; false
    /// under hosted acquisition (see [`AcquisitionPolicy::permits_ambient_netrc`]).
    pub(crate) ambient_netrc: bool,
}

#[cfg(feature = "remote-datasets")]
impl<'a> RemotePathContext<'a> {
    /// The context a path-typed input with these pins materializes under
    /// `acquisition`.
    pub(crate) fn new(
        endpoint_type: Option<&'a str>,
        resolved_version: Option<&'a str>,
        resolved_sha256: Option<&'a str>,
        acquisition: &'a AcquisitionPolicy,
    ) -> Self {
        Self {
            endpoint_type,
            authored_profiling_stop: false,
            resolved_version,
            resolved_sha256,
            offline: acquisition.is_cache_only(),
            cache_root: acquisition.remote_cache_dir(),
            hf_endpoint: acquisition.hf_endpoint(),
            ambient_netrc: acquisition.permits_ambient_netrc(),
        }
    }
}

/// Materialize a path-typed graph or linear input through the production remote
/// resolver. The caller retains its selected adapter; a manifest may supply an
/// omitted format and defaults, but cannot switch an explicitly selected graph.
#[cfg(feature = "remote-datasets")]
pub(crate) async fn materialize_remote_path(
    path: &mut Option<PathBuf>,
    format: &mut String,
    options: &mut Map<String, Value>,
    context: RemotePathContext<'_>,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>> {
    materialize_remote_path_with_diagnostics(
        path,
        format,
        options,
        context,
        crate::dataset::remote::startup::write_termination_message,
    )
    .await
}

#[cfg(feature = "remote-datasets")]
async fn materialize_remote_path_with_diagnostics<F>(
    path: &mut Option<PathBuf>,
    format: &mut String,
    options: &mut Map<String, Value>,
    context: RemotePathContext<'_>,
    report_error: F,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>>
where
    F: Fn(&str, &dyn std::fmt::Display),
{
    let RemotePathContext {
        endpoint_type,
        authored_profiling_stop,
        resolved_version,
        resolved_sha256,
        offline,
        cache_root,
        hf_endpoint,
        ambient_netrc,
    } = context;
    let Some(authored_path) = path.as_deref() else {
        return Ok(None);
    };
    let reference = authored_path.to_string_lossy().into_owned();
    if !crate::dataset::remote::is_remote_ref(&reference) {
        return Ok(None);
    }
    let authored_format = format.clone();
    let resolved = crate::dataset::remote::resolve_input_file_with_constraints(
        &reference,
        Some(format.as_str()),
        crate::dataset::remote::ResolveConstraints {
            endpoint_type,
            max_context_length: None,
            aiperf_version: env!("CARGO_PKG_VERSION"),
            sniff_first_record_timestamp: false,
            authored_profiling_stop,
            expected_version: resolved_version,
            expected_sha256: resolved_sha256,
            offline,
            cache_root,
            hf_endpoint: Some(hf_endpoint),
            ambient_netrc,
        },
    )
    .await
    .map_err(|error| {
        report_error(&reference, &error);
        anyhow!("{error}")
    })?;
    if format.is_empty() {
        *format = if let Some(resolved_format) = &resolved.format {
            resolved_format.clone()
        } else if resolved
            .manifest
            .as_ref()
            .is_some_and(|manifest| manifest.block_size.is_some())
        {
            let formats = crate::dataset::loaders::LoaderRegistry::with_builtin_formats()?;
            crate::dataset::loaders::format_resolution::detect_dataset_format_from_path(
                &resolved.local_path,
                &formats,
            )
            .inspect_err(|error| {
                report_error(&reference, error);
            })?
            .unwrap_or_default()
        } else {
            String::new()
        };
    }
    if !format.is_empty() {
        validate_remote_graph_execution(format, authored_profiling_stop).map_err(|error| {
            report_error(&reference, &error);
            anyhow!(error)
        })?;
    }
    if let Some(manifest) = &resolved.manifest {
        // Native WEKA requires each trace's own block_size; its strict loader
        // options cannot accept a sidecar default. Other loaders retain authored
        // precedence over the manifest default.
        if let Some(block_size) =
            crate::dataset::loaders::format_resolution::loader_block_size_default(
                Some(format.as_str()),
                manifest.block_size,
            )
            && !options.contains_key("block_size")
        {
            options.insert("block_size".to_owned(), serde_json::Value::from(block_size));
        }
    }
    *path = Some(resolved.local_path.clone());
    Ok(Some(remote_provenance_for_input(
        &reference,
        &resolved,
        &authored_format,
    )))
}

/// Materialize a raw file dataset while preserving every non-path field in its
/// original document. Trajectory replay loaders consume the document after this
/// rewrite, rather than opening the authored remote URL as a local path.
pub async fn materialize_remote_file_value(
    raw: &RawValue,
    acquisition: &AcquisitionPolicy,
    endpoint_type: Option<&str>,
) -> Result<(Value, Option<serde_json::Map<String, serde_json::Value>>)> {
    let mut value: Value = serde_json::from_str(raw.get())?;
    if value.get("type").and_then(Value::as_str) != Some("file") {
        return Ok((value, None));
    }
    let mut spec = decode_file_dataset_spec(raw)?;
    #[cfg(feature = "remote-datasets")]
    let provenance = materialize_remote_path(
        &mut spec.path,
        &mut spec.format,
        &mut spec.options,
        RemotePathContext::new(
            endpoint_type,
            spec.resolved_version.as_deref(),
            spec.resolved_sha256.as_deref(),
            acquisition,
        ),
    )
    .await?;
    #[cfg(not(feature = "remote-datasets"))]
    let provenance =
        materialize_remote_input(&mut spec, endpoint_type.unwrap_or(""), acquisition).await?;
    if let Some(document) = value.as_object_mut() {
        if let Some(path) = spec.path {
            document.insert(
                "path".to_owned(),
                Value::String(path.to_string_lossy().into_owned()),
            );
        }
        document.insert("format".to_owned(), Value::String(spec.format));
        document.insert("options".to_owned(), Value::Object(spec.options));
    }
    Ok((value, provenance))
}

/// Build the redacted source record from an actual resolver result. Archive
/// consumers call the resolver themselves; this projection is not authentication
/// of an arbitrary sender-provided record.
#[cfg(feature = "remote-datasets")]
pub fn remote_provenance_for_input(
    authored_ref: &str,
    resolved: &crate::dataset::remote::ResolvedInput,
    authored_format: &str,
) -> serde_json::Map<String, serde_json::Value> {
    let files = resolved
        .files
        .iter()
        .map(|file| {
            serde_json::json!({
                "path": file.path,
                "sha256": file.sha256,
                "size_bytes": file.size_bytes,
            })
        })
        .collect::<Vec<_>>();
    let mut provenance = serde_json::Map::new();
    provenance.insert("source_type".into(), "remote_file".into());
    provenance.insert(
        "ref".into(),
        aiperf_core::model::exchange::redact::redact_url(authored_ref).into(),
    );
    provenance.insert(
        "resolved_version".into(),
        resolved.resolved_version.clone().into(),
    );
    provenance.insert("pinned_ref".into(), resolved.pinned_ref.clone().into());
    provenance.insert(
        "format".into(),
        if authored_format.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(authored_format.to_owned())
        },
    );
    provenance.insert("files".into(), files.into());
    provenance.insert(
        "manifest_sha256".into(),
        resolved
            .manifest_sha256
            .clone()
            .map(serde_json::Value::String)
            .unwrap_or(serde_json::Value::Null),
    );
    if resolved.manifest.is_none()
        && let Some(layout) = &resolved.layout
    {
        provenance.insert("layout".into(), layout.clone().into());
    }
    provenance
}

#[cfg(all(test, feature = "remote-datasets"))]
mod remote_provenance_tests {
    use super::*;

    #[test]
    fn a_completed_loader_name_does_not_prove_authored_format_policy_equivalence() {
        // FileDatasetInputAdapter captures authored_format before the resolver
        // adopts a manifest format. The completed dataset reports the loader,
        // but retains the policy resolved from that earlier authored value.
        let authored_format: Option<&str> = None;
        let completed_loader = "speed_bench_qualitative";
        assert!(!resolve_end_conversation_on_truncation(
            None,
            None,
            authored_format
        ));
        assert!(resolve_end_conversation_on_truncation(
            None,
            None,
            Some(completed_loader)
        ));
        // An explicit policy can settle this particular difference, but it is
        // not evidence that every format-dependent preparation decision agrees.
        assert!(!resolve_end_conversation_on_truncation(
            Some(false),
            None,
            Some(completed_loader)
        ));
    }

    #[test]
    fn fixed_schedule_is_an_authored_stop_condition() {
        let cfg: aiperf_core::config::model::BenchmarkConfig =
            serde_json::from_value(serde_json::json!({
                "phases": [{"name": "profiling", "type": "fixed_schedule", "auto_offset": true,
                    "exclude_from_results": false, "seamless": false}]
            }))
            .expect("fixed schedule config");
        assert!(has_authored_profiling_stop_in_config(&cfg));
        let linear: aiperf_core::config::model::BenchmarkConfig =
            serde_json::from_value(serde_json::json!({
                "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                    "exclude_from_results": false, "seamless": false}]
            }))
            .expect("linear config without a stop");
        assert!(!has_authored_profiling_stop_in_config(&linear));
    }

    #[test]
    fn materialized_remote_provenance_is_complete_and_redacted() {
        let resolved = crate::dataset::remote::ResolvedInput {
            local_path: std::path::PathBuf::from("cached.jsonl"),
            format: Some("mooncake_trace".to_owned()),
            pinned_ref: "https://example.test/trace.jsonl#sha256=abc".to_owned(),
            manifest: None,
            sha256: "abc".to_owned(),
            data_is_dir: false,
            layout: Some("hf_parquet".to_owned()),
            resolved_version: "etag:v1".to_owned(),
            files: vec![crate::dataset::remote::ResolvedFile {
                path: "trace.jsonl".to_owned(),
                sha256: "abc".to_owned(),
                size_bytes: 42,
            }],
            manifest_sha256: Some("def".to_owned()),
            prefix_first_record_has_timestamp: None,
        };
        let provenance = remote_provenance_for_input(
            "https://user:password@example.test/trace.jsonl?X-Amz-Signature=secret",
            &resolved,
            "mooncake_trace",
        );
        assert_eq!(provenance["source_type"], "remote_file");
        assert_eq!(provenance["resolved_version"], "etag:v1");
        assert_eq!(provenance["format"], "mooncake_trace");
        assert_eq!(provenance["files"][0]["size_bytes"], 42);
        assert_eq!(provenance["manifest_sha256"], "def");
        assert_eq!(provenance["layout"], "hf_parquet");
        let rendered = serde_json::to_string(&provenance).unwrap();
        assert!(!rendered.contains("password"), "{rendered}");
        assert!(!rendered.contains("secret"), "{rendered}");
    }

    #[test]
    fn an_unauthored_format_is_null_in_remote_provenance() {
        let resolved = crate::dataset::remote::ResolvedInput {
            local_path: std::path::PathBuf::from("cached.jsonl"),
            format: Some("mooncake_trace".to_owned()),
            pinned_ref: "https://example.test/trace.jsonl#sha256=abc".to_owned(),
            manifest: None,
            sha256: "abc".to_owned(),
            data_is_dir: false,
            layout: None,
            resolved_version: "etag:v1".to_owned(),
            files: Vec::new(),
            manifest_sha256: None,
            prefix_first_record_has_timestamp: None,
        };
        let provenance = remote_provenance_for_input("https://example.test/t.jsonl", &resolved, "");
        assert!(provenance["format"].is_null());
        assert!(provenance["manifest_sha256"].is_null());
        assert!(!provenance.contains_key("layout"));
    }

    #[tokio::test]
    async fn remote_weka_and_typed_linear_materialization_respects_loader_defaults() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        #[derive(Clone, Copy)]
        enum RecordKind {
            Weka,
            Bailian,
            IncompatibleHint,
        }
        for (authored_format, manifest_format, kind) in [
            ("", true, RecordKind::Weka),
            ("weka_trace", true, RecordKind::Weka),
            ("", false, RecordKind::Weka),
            ("", false, RecordKind::Bailian),
            ("", false, RecordKind::IncompatibleHint),
        ] {
            let is_bailian = matches!(kind, RecordKind::Bailian);
            let is_incompatible = matches!(kind, RecordKind::IncompatibleHint);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let mut path = Some(PathBuf::from(format!(
                "http://{}/trace.json",
                listener.local_addr().unwrap()
            )));
            let server = tokio::spawn(async move {
                loop {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        request.push(socket.read_u8().await.unwrap());
                        assert!(request.len() < 16 * 1024, "bounded fixture headers");
                    }
                    let request = String::from_utf8(request).unwrap();
                    let body = if request.contains(".aiperf.json") {
                        if manifest_format {
                            r#"{"aiperf_manifest_version":1,"format":"weka_trace","block_size":2}"#
                        } else {
                            r#"{"aiperf_manifest_version":1,"block_size":2}"#
                        }
                    } else if is_incompatible {
                        r#"{"type":"mooncake_trace","input":"not a supported Mooncake input mode"}"#
                    } else if is_bailian {
                        r#"{"chat_id":1,"timestamp":0,"input_length":8,"output_length":1,"type":"bailian_trace"}"#
                    } else {
                        r#"{"id":"s","models":[],"block_size":8,"hash_id_scope":"local","requests":[]}"#
                    };
                    let payload = if request.starts_with("HEAD ") {
                        ""
                    } else {
                        body
                    };
                    socket.write_all(format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{payload}",
                        body.len(),
                    ).as_bytes()).await.unwrap();
                }
            });
            let cache = tempfile::tempdir().unwrap();
            let mut format = authored_format.to_owned();
            let mut options = Map::new();
            let diagnostics = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let captured = std::sync::Arc::clone(&diagnostics);
            let result = materialize_remote_path_with_diagnostics(
                &mut path,
                &mut format,
                &mut options,
                RemotePathContext {
                    endpoint_type: Some("chat"),
                    authored_profiling_stop: true,
                    resolved_version: None,
                    resolved_sha256: None,
                    offline: false,
                    cache_root: Some(cache.path()),
                    hf_endpoint: "https://huggingface.co",
                    ambient_netrc: false,
                },
                move |reference, error| {
                    captured.lock().unwrap().push(
                        crate::dataset::remote::startup::termination_message(reference, error),
                    );
                },
            )
            .await;
            server.abort();
            if is_incompatible {
                let error = result.expect_err("invalid recognized hint must fail detection");
                assert!(error.to_string().contains("explicit type field"));
                let messages = diagnostics.lock().unwrap();
                assert_eq!(
                    messages.len(),
                    1,
                    "detection error must use the established callback"
                );
                assert!(messages[0].starts_with(crate::dataset::remote::startup::POD_PREFIX));
                continue;
            }
            assert!(result.unwrap().is_some());
            assert!(diagnostics.lock().unwrap().is_empty());
            let trace: Value =
                serde_json::from_slice(&std::fs::read(path.unwrap()).unwrap()).unwrap();
            if is_bailian {
                assert_eq!(format, "bailian_trace");
                assert_eq!(
                    options["block_size"], 2,
                    "typed linear input retains the sidecar default, not Bailian's built-in 16"
                );
                assert_eq!(trace["input_length"], 8);
            } else {
                assert_eq!(format, "weka_trace");
                assert!(options.is_empty());
                assert_eq!(trace["block_size"], 8);
            }
        }
    }

    #[tokio::test]
    async fn materialized_file_value_preserves_the_tagged_document() {
        let raw = RawValue::from_string(
            serde_json::json!({
                "type": "file",
                "format": "weka_trace",
                "path": "/tmp/local.jsonl",
                "entries": 2,
                "options": {"custom": "kept"}
            })
            .to_string(),
        )
        .unwrap();
        let (value, provenance) =
            materialize_remote_file_value(&raw, &AcquisitionPolicy::default(), None)
                .await
                .unwrap();
        assert!(provenance.is_none());
        assert_eq!(value["type"], "file");
        assert_eq!(value["path"], "/tmp/local.jsonl");
        assert_eq!(value["format"], "weka_trace");
        assert_eq!(value["entries"], 2);
        assert_eq!(value["options"]["custom"], "kept");
    }

    #[tokio::test]
    async fn materialized_public_value_passthrough_preserves_the_document() {
        let raw = RawValue::from_string(
            serde_json::json!({
                "type": "public",
                "format": "weka_trace",
                "name": "example",
                "source": {"type": "hugging_face"}
            })
            .to_string(),
        )
        .unwrap();
        let expected: Value = serde_json::from_str(raw.get()).unwrap();
        let (value, provenance) =
            materialize_remote_file_value(&raw, &AcquisitionPolicy::default(), None)
                .await
                .unwrap();
        assert!(provenance.is_none());
        assert_eq!(value, expected);
    }

    #[tokio::test]
    async fn graph_remote_failures_emit_dataset_termination_for_every_graph_format() {
        let cache = tempfile::tempdir().expect("remote cache");
        let messages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        // dag_jsonl, WEKA graph replay, and TraceLab all lower through this
        // shared materializer before distributed admission.
        for format in ["dag_jsonl", "weka_trace", "tracelab"] {
            let mut path = Some(PathBuf::from(
                "https://example.invalid/data.jsonl?X-Amz-Signature=secret-canary#sha256=bad",
            ));
            let mut options = Map::new();
            let mut authored_format = format.to_owned();
            let captured = std::sync::Arc::clone(&messages);
            let result = materialize_remote_path_with_diagnostics(
                &mut path,
                &mut authored_format,
                &mut options,
                RemotePathContext {
                    endpoint_type: Some("chat_completions"),
                    authored_profiling_stop: false,
                    resolved_version: None,
                    resolved_sha256: None,
                    offline: false,
                    cache_root: Some(cache.path()),
                    hf_endpoint: "https://huggingface.co",
                    ambient_netrc: false,
                },
                move |reference, error| {
                    captured.lock().unwrap().push(
                        crate::dataset::remote::startup::termination_message(reference, error),
                    );
                },
            )
            .await;
            assert!(result.is_err(), "{format} must reject the malformed pin");
        }
        let messages = messages.lock().unwrap();
        assert_eq!(messages.len(), 3);
        for message in messages.iter() {
            assert!(
                message.starts_with(crate::dataset::remote::startup::POD_PREFIX),
                "{message}"
            );
            assert!(!message.contains("secret-canary"), "{message}");
        }
    }
}

#[cfg(not(feature = "remote-datasets"))]
async fn materialize_remote_input(
    spec: &mut FileDatasetSpec,
    _endpoint_type: &str,
    _acquisition: &AcquisitionPolicy,
) -> Result<Option<serde_json::Map<String, serde_json::Value>>> {
    if spec
        .path
        .as_deref()
        .is_some_and(|path| crate::dataset::remote_ref::is_remote_ref(&path.to_string_lossy()))
    {
        // Never echo a URL here: presigned query strings can carry credentials.
        anyhow::bail!(
            "remote file datasets require the `remote-datasets` feature; enable it or provide a local file"
        );
    }
    Ok(None)
}

#[cfg(all(test, not(feature = "remote-datasets")))]
mod remote_feature_tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn remote_file_requires_feature_without_echoing_authored_reference() {
        for reference in [
            "https://example.invalid/data?token=secret-canary",
            "hf://org/data/file.jsonl",
            "s3://bucket/key",
            "custom+dataset://source",
        ] {
            let mut spec = decode_file_dataset_spec(
                RawValue::from_string(
                    serde_json::json!({"type": "file", "path": reference}).to_string(),
                )
                .unwrap()
                .as_ref(),
            )
            .unwrap();
            let error = materialize_remote_input(
                &mut spec,
                "chat_completions",
                &AcquisitionPolicy::default(),
            )
            .await
            .unwrap_err();
            let message = format!("{error:#}");
            assert!(message.contains("remote-datasets"), "{message}");
            assert!(!message.contains(reference), "{message}");
            assert!(!message.contains("secret-canary"), "{message}");
            assert_eq!(spec.path.as_deref(), Some(std::path::Path::new(reference)));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn local_file_does_not_require_remote_feature_or_get_rewritten() {
        let mut spec = decode_file_dataset_spec(
            RawValue::from_string(r#"{"type":"file","path":"local.jsonl"}"#.to_owned())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        materialize_remote_input(&mut spec, "chat_completions", &AcquisitionPolicy::default())
            .await
            .unwrap();
        assert_eq!(
            spec.path.as_deref(),
            Some(std::path::Path::new("local.jsonl"))
        );
    }
}

/// The input identity of a file source, from the authored shape.
///
/// A local path is identified by one metadata read and no content read; inline
/// records by the length of the retained authored JSON text. Either way the
/// record states that no content digest was computed, because computing one
/// here would read the source a second time inside the measured load region.
fn file_source_content_identity(spec: &FileDatasetSpec) -> LoadContentIdentity {
    match spec.path.as_deref() {
        Some(path) => LoadContentIdentity::for_local_file(path),
        None => spec.records.as_ref().map_or_else(
            || LoadContentIdentity::unobserved(LoadContentIdentity::NO_SOURCE_BYTES),
            |records| {
                LoadContentIdentity::for_inline_records(
                    u64::try_from(records.get().len()).unwrap_or(u64::MAX),
                )
            },
        ),
    }
}

fn validate_remote_first_record(
    spec: &mut FileDatasetSpec,
    formats: &crate::dataset::loaders::LoaderRegistry,
) -> Result<()> {
    let path = spec
        .path
        .clone()
        .ok_or_else(|| anyhow!("remote dataset materialization returned no local path"))?;
    let source = DatasetSource::Path(path);
    let label = source.redacted_label();
    let probe = formats.probe(&source).map_err(|error| {
        anyhow!("cannot inspect the first record of remote dataset {label}: {error}")
    })?;
    let selected = if spec.format.is_empty() {
        formats.detect(&probe, &label)?
    } else if aiperf_core::config::model::dataset::is_h_cua_perf_format(&spec.format)
        || matches!(
            spec.format.as_str(),
            "huggingface" | "mooncake_hf" | "exgentic_v2"
        )
    {
        // Oracle `plugins.is_autodetectable`: category variants are name-only
        // selectors, not evidence that a valid explicitly selected file is
        // incompatible. These loaders intentionally return `false` from
        // `can_load` for exactly that reason.
        return Ok(());
    } else {
        formats.get(&spec.format)?
    };
    ensure!(
        selected.loader.can_load(&probe),
        "remote dataset {label} has a first record incompatible with format {:?}",
        selected.name
    );
    if spec.format.is_empty() {
        spec.format = selected.name.to_owned();
    }
    Ok(())
}

#[cfg(test)]
mod remote_first_record_tests {
    use super::*;

    #[test]
    fn explicit_format_rejects_an_incompatible_first_record() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.jsonl");
        std::fs::write(&path, "{\"text\":\"not a mooncake trace\"}\n").unwrap();
        let raw = RawValue::from_string(
            serde_json::json!({"type":"file", "path": path, "format":"mooncake_trace"}).to_string(),
        )
        .unwrap();
        let mut spec = decode_file_dataset_spec(&raw).unwrap();
        let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
        let error = validate_remote_first_record(&mut spec, &formats).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("first record incompatible with format \"mooncake_trace\""),
            "{error:#}"
        );
    }

    #[test]
    fn name_only_remote_formats_skip_first_record_autodetection() {
        for format in ["huggingface", "mooncake_hf", "h_cua_perf", "exgentic_v2"] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("rows.jsonl");
            std::fs::write(&path, "{\"text\":\"valid selected input\"}\n").unwrap();
            let raw = RawValue::from_string(
                serde_json::json!({"type":"file", "path": path, "format": format}).to_string(),
            )
            .unwrap();
            let mut spec = decode_file_dataset_spec(&raw).unwrap();
            let formats = crate::dataset::loaders::LoaderRegistry::with_core_formats().unwrap();
            validate_remote_first_record(&mut spec, &formats).unwrap_or_else(|error| {
                panic!("{format} must bypass structural first-record detection: {error:#}")
            });
            assert_eq!(spec.format, format);
        }
    }
}

#[async_trait(?Send)]
impl DatasetInputAdapter for FileDatasetInputAdapter {
    fn source_type(&self) -> &'static str {
        "file"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &DatasetInputContext<'_>,
    ) -> Result<PreparedDatasetInput> {
        let mut spec = {
            let _decode = context
                .load_timing
                .map(|timing| timing.span("decode_source"));
            decode_file_dataset_spec(raw).context("decoding file dataset source")?
        };
        // Only an explicitly authored format carries loader metadata;
        // auto-detection stays off. Capture it before materialization adopts a
        // manifest format, and capture the path before materialization rewrites
        // it: the record names both the authored path and the local file read.
        let authored_format = (!spec.format.is_empty()).then(|| spec.format.clone());
        let authored_path = spec
            .path
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned());
        let authored_remote_ref = spec
            .path
            .as_deref()
            .is_some_and(|path| crate::dataset::remote_ref::is_remote_ref(&path.to_string_lossy()));
        let source_kind = if authored_path.is_none() && spec.records.is_some() {
            "records"
        } else {
            "file"
        };
        let source_seed = spec.random_seed.or(context.run_rng_root.seed());
        let remote_provenance = {
            let _materialize = context
                .load_timing
                .map(|timing| timing.span("source_materialize"));
            materialize_remote_input(&mut spec, context.endpoint_descriptor.id, &self.acquisition)
                .await?
        };
        if remote_provenance.is_some() {
            if let Some(phase) = context.fixed_schedule_phase {
                let path = spec
                    .path
                    .as_deref()
                    .context("remote fixed-schedule input has no materialized path")?;
                validate_fixed_schedule_remote_record(path, Some(spec.format.as_str()), phase)
                    .map_err(|error| {
                        if let Some(reference) = authored_path.as_deref() {
                            crate::dataset::remote::startup::write_termination_message(
                                reference, &error,
                            );
                        }
                        anyhow!(error)
                    })?;
            }
            validate_remote_first_record(&mut spec, context.dataset_formats).map_err(|error| {
                if let Some(reference) = authored_path.as_deref() {
                    crate::dataset::remote::startup::write_termination_message(reference, &error);
                }
                anyhow!(error)
            })?;
        }
        if let Some(timing) = context.load_timing {
            let resolved_path = spec
                .path
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned())
                .filter(|path| Some(path.as_str()) != authored_path.as_deref());
            timing.note_source(LoadSource {
                kind: source_kind,
                path: authored_path,
                is_remote_ref: authored_remote_ref,
                resolved_path,
                name: None,
                seed: source_seed,
                content: file_source_content_identity(&spec),
            });
        }
        validate_system_prompt_endpoint(
            spec.system_prompt.as_deref(),
            context.endpoint_descriptor,
        )?;
        ensure!(
            spec.format != "dag_jsonl",
            "scheduled workloads cannot consume a direct dag_jsonl graph program"
        );
        let rng_root = spec
            .random_seed
            .map_or(context.run_rng_root, |seed| RngRoot::new(Some(seed)));
        let default_output_tokens = file_default_output_tokens(&spec)?;
        let (dataset, detected_format) = build_file_dataset_with_format(
            &spec,
            FileDatasetBuildContext {
                dataset_formats: context.dataset_formats,
                models: context.models,
                run_rng_root: rng_root,
                tokenizer: context.tokenizer,
                trace_prompt_storage: context.trace_prompt_storage.clone(),
                inline_message_lowerer: aiperf_core::endpoints::ShapeLowerer::for_descriptor_id(
                    context.endpoint_descriptor.id,
                )
                .map(|lowerer| {
                    Arc::new(lowerer) as Arc<dyn aiperf_core::endpoints::TurnMessageLowerer>
                }),
                media_resolver: context.media_resolver.clone(),
                requires_raw_token_ids: context.endpoint_descriptor.requires_raw_token_ids,
                requires_inline_media: context.endpoint_descriptor.requires_inline_media,
                token_context_policy: context.endpoint_descriptor.token_context_policy,
                consumes_system_message: context.endpoint_descriptor.consumes_system_message(),
                endpoint_extra: context.endpoint_extra,
                trace_window: context.trace_window,
                load_timing: context.load_timing,
            },
        )
        .await?;
        {
            let _validate = context
                .load_timing
                .map(|timing| timing.span("validate_endpoint"));
            dataset.validate_for_endpoint(context.endpoint_descriptor)?;
        }
        Ok(PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: Some(detected_format.clone()),
            random_seed: spec.random_seed,
            default_output_tokens,
            skip_inputs_json: skips_inputs_json(&detected_format, None),
            remote_provenance,
            cache_bust_target: scheduled_cache_bust_target(
                spec.synthesis
                    .as_ref()
                    .and_then(|synthesis| synthesis.cache_bust_target.as_deref())
                    .or_else(|| {
                        spec.cache_bust
                            .as_ref()
                            .and_then(|cache_bust| cache_bust.target.as_deref())
                    }),
            )?,
            cache_bust_media_uuids: spec
                .cache_bust
                .as_ref()
                .is_some_and(|cache_bust| cache_bust.media_uuids),
            agentic_cache_bust_target: None,
            agentic_trees: std::sync::Arc::default(),
            agentic_lanes: std::sync::Arc::default(),
            warmup_handoff: crate::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            end_conversation_on_truncation: resolve_end_conversation_on_truncation(
                spec.end_conversation_on_truncation,
                None,
                authored_format.as_deref(),
            ),
        })
    }
}

#[async_trait(?Send)]
impl DatasetInputAdapter for PublicDatasetInputAdapter {
    fn source_type(&self) -> &'static str {
        "public"
    }

    async fn load(
        &self,
        raw: &RawValue,
        context: &DatasetInputContext<'_>,
    ) -> Result<PreparedDatasetInput> {
        let PublicDatasetInput::Public(spec) =
            decode_dataset_source(raw).context("decoding public dataset source")?;
        if let Some(timing) = context.load_timing {
            timing.note_source(LoadSource {
                kind: "public",
                path: None,
                is_remote_ref: false,
                resolved_path: None,
                name: Some(spec.name.clone()),
                seed: spec.random_seed.or(context.run_rng_root.seed()),
                content: LoadContentIdentity::unobserved(LoadContentIdentity::PUBLIC_NOT_OBSERVED),
            });
        }
        validate_system_prompt_endpoint(
            spec.system_prompt.as_deref(),
            context.endpoint_descriptor,
        )?;
        ensure!(
            spec.format != "dag_jsonl",
            "scheduled workloads cannot consume a direct dag_jsonl graph program"
        );
        let rng_root = spec
            .random_seed
            .map_or(context.run_rng_root, |seed| RngRoot::new(Some(seed)));
        let dataset = build_public_dataset(
            context.dataset_formats,
            &spec,
            context.models,
            rng_root,
            context.tokenizer,
            context.endpoint_descriptor.requires_raw_token_ids,
            context.endpoint_descriptor.requires_inline_media,
            context.endpoint_descriptor.token_context_policy,
            context.endpoint_descriptor.consumes_system_message(),
            context.profiling_request_cap,
            context.load_timing,
            context.media_resolver.clone(),
            &self.acquisition,
        )
        .await?;
        {
            let _validate = context
                .load_timing
                .map(|timing| timing.span("validate_endpoint"));
            dataset.validate_for_endpoint(context.endpoint_descriptor)?;
        }
        let format = &context.dataset_formats.get(&spec.format)?.name;
        Ok(PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: Some(format.clone()),
            random_seed: spec.random_seed,
            default_output_tokens: 1,
            skip_inputs_json: skips_inputs_json(format, Some(&spec.name)),
            remote_provenance: None,
            cache_bust_target: scheduled_cache_bust_target(
                spec.synthesis
                    .as_ref()
                    .and_then(|synthesis| synthesis.cache_bust_target.as_deref())
                    .or_else(|| {
                        spec.cache_bust
                            .as_ref()
                            .and_then(|cache_bust| cache_bust.target.as_deref())
                    }),
            )?,
            cache_bust_media_uuids: spec
                .cache_bust
                .as_ref()
                .is_some_and(|cache_bust| cache_bust.media_uuids),
            agentic_cache_bust_target: None,
            agentic_trees: std::sync::Arc::default(),
            agentic_lanes: std::sync::Arc::default(),
            warmup_handoff: crate::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            end_conversation_on_truncation: resolve_end_conversation_on_truncation(
                spec.end_conversation_on_truncation,
                Some(&spec.name),
                None,
            ),
        })
    }
}

/// Resolve `end_conversation_on_truncation`: the explicit setting wins, else
/// the public catalog or authored custom file loader's default, else false.
/// Auto-detected file formats pass `None` and therefore stay off, matching the
/// oracle's `end_conversation_on_truncation_enabled`
/// behavior.
fn resolve_end_conversation_on_truncation(
    explicit: Option<bool>,
    public_name: Option<&str>,
    custom_file_format: Option<&str>,
) -> bool {
    explicit.unwrap_or_else(|| {
        public_name.is_some_and(|name| {
            aiperf_core::config::model::public_catalog::lookup_entry(name)
                .is_some_and(|(_, meta)| meta.end_conversation_on_truncation)
        }) || aiperf_core::config::model::dataset::custom_file_end_conversation_on_truncation_default(
            custom_file_format,
        )
    })
}

fn synthetic_default_output_tokens(spec: &SyntheticDatasetSpec) -> Result<usize> {
    let expected = spec
        .prompts
        .as_ref()
        .and_then(|prompts| prompts.osl.as_ref())
        .map(distribution)
        .transpose()?
        .map(|distribution| distribution.expected_value().ceil())
        .filter(|value| *value > 0.0)
        .unwrap_or(1.0);
    checked_default_output_tokens(expected, "synthetic dataset.osl")
}

fn file_default_output_tokens(spec: &FileDatasetSpec) -> Result<usize> {
    let expected = spec
        .osl
        .as_ref()
        .map(distribution)
        .transpose()?
        .map(|distribution| distribution.expected_value().ceil())
        .unwrap_or(1.0);
    checked_default_output_tokens(expected, "dataset.osl")
}

/// Refuse a `dataset.osl` expected value that no token sequence can represent.
///
/// The **sampled** output-length path already refuses a draw above `u32`
/// (`TurnFinalizer::finalize_turn`'s `sampled output length … exceeds u32` in
/// `crate::dataset::loaders::compose`, and `SyntheticComposer`'s
/// `sampled OSL … exceeds u32`), and `synthesis.max_osl` is an `Option<u32>`.
/// The expected-value fallback that becomes the request's
/// `max_completion_tokens` was bounded only at `usize`, which is 64 bits on
/// every supported target, so a finite config value such as `osl: 1e18`
/// passed the check and became a 4-exabyte `Vec::with_capacity` reservation —
/// `capacity overflow`, naming no field. `u32` is the same ceiling the sampled
/// path and `synthesis.max_osl` already enforce, so this refuses nothing the
/// product could have run, and it does so before the allocation.
///
/// `label` names the authoring surface in the diagnostic, so the linear and
/// graph routes stay distinguishable while sharing one rule.
pub(crate) fn checked_default_output_tokens(expected: f64, label: &str) -> Result<usize> {
    ensure!(
        expected.is_finite() && expected > 0.0 && expected <= f64::from(u32::MAX),
        "{label} expected value {expected} is outside the u32 token range"
    );
    Ok(expected as usize)
}

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
mod tests;
