// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed dataset configuration.
//!
//! Optional fields are absent when unset.

use serde::{Deserialize, Serialize};

use crate::env::hf_route::HfRoute;

/// The origin format of a recorded-agent graph input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordedAgentSourceFormat {
    /// Preserve existing recording detection and sniff a single JSONL input.
    #[default]
    Auto,
    /// Require the Mini-SWE-Agent recording or replay-manifest contract.
    MiniSweAgent,
    /// Require a Codex CLI session export.
    Codex,
    /// Require a Claude Code session export.
    ClaudeCode,
    /// Require a Harbor ATIF v1.7 or v1.8 trajectory.
    HarborAtif,
    /// Require a Hermès v2026.5.16 request-replay source.
    Hermes,
    /// Require an EXO Hermès sanity-check conversion manifest.
    ExoHermesSanityChecks,
    /// Require a native `aiperf.trajectory/1` trial directory (or a tree of
    /// them) recorded by `aiperf eval run`.
    AiperfTrajectory,
    /// Require an eval run directory admitted by `aiperf_eval::runs::replay::`
    /// binding, driven by `aiperf eval replay` with its binding descriptor.
    EvalRun,
}

/// Policy for ATIF trajectory steps whose `llm_call_count` exceeds one.
///
/// ATIF marks a step that aggregates several model inferences with
/// `llm_call_count > 1`; the exact request history of the inner calls is not
/// recorded. The default refuses the whole trajectory; `reconstruct` opts in
/// to a lossy import that lowers each aggregated step to one reconstructed
/// call labeled `aggregated_step`. Lossy imports never count toward the
/// acceptance bar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtifAggregatedStepPolicy {
    /// Refuse any trajectory containing an aggregated step (default).
    #[default]
    Refuse,
    /// Lower each aggregated step to one reconstructed call labeled
    /// `aggregated_step`. The replayed history is knowingly lossy.
    Reconstruct,
}

impl AtifAggregatedStepPolicy {
    /// True when aggregated steps refuse the whole trajectory (the default).
    pub fn is_refuse(&self) -> bool {
        matches!(self, Self::Refuse)
    }
}

/// An invalid ATIF aggregated-step policy spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("ATIF aggregated-step policy must be one of: refuse, reconstruct")]
pub struct AtifAggregatedStepPolicyParseError;

impl std::fmt::Display for AtifAggregatedStepPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Refuse => "refuse",
            Self::Reconstruct => "reconstruct",
        })
    }
}

impl std::str::FromStr for AtifAggregatedStepPolicy {
    type Err = AtifAggregatedStepPolicyParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "refuse" => Ok(Self::Refuse),
            "reconstruct" => Ok(Self::Reconstruct),
            _ => Err(AtifAggregatedStepPolicyParseError),
        }
    }
}

/// An invalid recorded-agent source-format spelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "recorded-agent source format must be one of: auto, mini_swe_agent, \
     mini-swe-agent, codex, claude_code, claude-code, harbor_atif, harbor-atif, hermes, \
     exo_hermes_sanity_checks, aiperf_trajectory, aiperf-trajectory, eval_run, eval-run"
)]
pub struct RecordedAgentSourceFormatParseError;

impl std::fmt::Display for RecordedAgentSourceFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::MiniSweAgent => "mini_swe_agent",
            Self::Codex => "codex",
            Self::ClaudeCode => "claude_code",
            Self::HarborAtif => "harbor_atif",
            Self::Hermes => "hermes",
            Self::ExoHermesSanityChecks => "exo_hermes_sanity_checks",
            Self::AiperfTrajectory => "aiperf_trajectory",
            Self::EvalRun => "eval_run",
        })
    }
}

impl std::str::FromStr for RecordedAgentSourceFormat {
    type Err = RecordedAgentSourceFormatParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "mini_swe_agent" | "mini-swe-agent" => Ok(Self::MiniSweAgent),
            "codex" => Ok(Self::Codex),
            "claude_code" | "claude-code" => Ok(Self::ClaudeCode),
            "harbor_atif" | "harbor-atif" => Ok(Self::HarborAtif),
            "hermes" => Ok(Self::Hermes),
            "exo_hermes_sanity_checks" => Ok(Self::ExoHermesSanityChecks),
            "aiperf_trajectory" | "aiperf-trajectory" => Ok(Self::AiperfTrajectory),
            "eval_run" | "eval-run" => Ok(Self::EvalRun),
            _ => Err(RecordedAgentSourceFormatParseError),
        }
    }
}

/// Dataset sampling order, which is extensible by dataset kind.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Sampling(pub String);

/// Where (and how) to inject a per-conversation cache-bust marker.
///
/// Mirrors the Python `CacheBustTarget` enum. `Prefix` variants diverge at
/// token 0 of the prompt (most aggressive — defeats KV-cache prefix matching
/// for the entire prompt); `Suffix` variants append after existing content
/// (preserves leading-prefix caching). `None` disables the feature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBustTarget {
    /// Cache-busting disabled (default).
    #[default]
    None,
    /// Prepend the marker at token 0 of the system message.
    SystemPrefix,
    /// Append the marker after the system message content.
    SystemSuffix,
    /// Prepend the marker at token 0 of the first turn.
    FirstTurnPrefix,
    /// Append the marker after the first turn content.
    FirstTurnSuffix,
    /// Constant marker during warmup at the system message.
    WarmupIsolationSystem,
    /// Constant marker during warmup at the first user turn.
    WarmupIsolationFirstTurn,
}

impl CacheBustTarget {
    /// The oracle's snake_case target spelling.
    pub const fn as_snake_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SystemPrefix => "system_prefix",
            Self::SystemSuffix => "system_suffix",
            Self::FirstTurnPrefix => "first_turn_prefix",
            Self::FirstTurnSuffix => "first_turn_suffix",
            Self::WarmupIsolationSystem => "warmup_isolation_system",
            Self::WarmupIsolationFirstTurn => "warmup_isolation_first_turn",
        }
    }
}

/// Per-conversation cache-bust marker injection policy.
///
/// Mirrors the Python `CacheBustConfig`: `target` selects where the
/// deterministic marker is injected, and `media_uuids` optionally suffixes
/// media UUIDs with the same trajectory digest. Absent fields keep their prior
/// defaults and are omitted from the wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheBust {
    /// Where (and how) to inject the marker.
    pub target: CacheBustTarget,
    /// Append the trajectory's RID digest to every media UUID.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub media_uuids: bool,
}

/// A scalar or parametric numeric distribution.
///
/// Only present fields serialize.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Distribution {
    /// Scalar value (mutually exclusive with the parametric fields).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Mean of a normal or uniform distribution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    /// Standard deviation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stddev: Option<f64>,
    /// Median (selects a log-normal distribution when paired with `mean`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median: Option<f64>,
    /// Lower bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    /// Upper bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// Multi-peak mixture components.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peaks: Option<Vec<Peak>>,
    /// Empirical weighted discrete values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub points: Option<Vec<EmpiricalPoint>>,
}

/// One weighted peak of a multi-modal distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Peak {
    /// The peak's own distribution.
    pub distribution: Distribution,
    /// Mixture weight.
    pub weight: f64,
}

/// One weighted value of an empirical distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmpiricalPoint {
    /// The discrete sampled value.
    pub value: f64,
    /// Relative weight; the authoring default of 1.0 is materialized before
    /// lowering, so the wire field is required.
    pub weight: f64,
}

/// Synthetic prompt-generation policy.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prompts {
    /// Prompts per request; the materializer applies the producer default of 1.
    pub batch_size: u32,
    /// Input sequence length distribution; the materializer applies the
    /// authoring default when the prompts block omits it.
    pub isl: Distribution,
    /// Output sequence length distribution (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub osl: Option<Distribution>,
    /// Shared-prefix prompt count (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_prefix_prompts: Option<u32>,
    /// Shared-prefix length (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_prompt_length: Option<u32>,
    /// Input-token block size (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_size: Option<u32>,
    /// Prompt corpus selector (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
    /// Mixed ISL/OSL sequence distribution (`--seq-dist`; present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence_distribution: Option<Vec<SeqDistEntry>>,
    /// Uniform random ISL/OSL window ratio.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_range_ratio: Option<crate::config::model::random_range::RandomRangeRatioInput>,
    /// Reference random-corpus behavior.
    pub random_corpus_style: crate::config::model::random_range::RandomCorpusStyle,
    /// Fraction of prompts reusing a shared leading prefix (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_reuse_fraction: Option<f64>,
    /// Shared-prefix fraction of each reusing prompt's length (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_reuse_ratio: Option<f64>,
    /// Per-conversation cache-bust marker policy (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_bust: Option<CacheBust>,
}

/// Shared prompt-source selection for non-synthetic dataset kinds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptSelection {
    /// Prompt corpus selector (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
}

/// One weighted `(isl, osl)` pair of a mixed sequence distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeqDistEntry {
    /// Input sequence length distribution.
    pub isl: Distribution,
    /// Output sequence length distribution.
    pub osl: Distribution,
    /// Mixture probability (percentage, 0–100).
    pub probability: f64,
}

/// Synthetic image-generation policy (`synthetic.images`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageSpec {
    /// Images per request.
    pub batch_size: u32,
    /// Image format (`png`/`jpeg`/…).
    pub format: String,
    /// Height distribution, pixels.
    pub height: Distribution,
    /// Width distribution, pixels.
    pub width: Distribution,
    /// Image source (`noise`/…).
    pub source: String,
    /// Source sampling strategy.
    pub source_sampling: String,
}

/// Synthetic audio-generation policy (`synthetic.audio`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioSpec {
    /// Audio clips per request.
    pub batch_size: u32,
    /// Channel count.
    pub channels: u32,
    /// Bit depths.
    pub depths: Vec<u32>,
    /// Audio format (`wav`/…).
    pub format: String,
    /// Clip length distribution, seconds.
    pub length: Distribution,
    /// Sample rates, kHz (the wire value is Hz/1000).
    pub sample_rates: Vec<f64>,
}

/// The audio track of a synthetic video (`synthetic.video.audio`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoAudio {
    /// Channel count.
    pub channels: u32,
    /// Audio codec (`aac`/`libvorbis`/`libopus`; present only when set + audio enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<String>,
    /// Bit depth.
    pub depth: u32,
    /// Sample rate, kHz.
    pub sample_rate: f64,
}

impl VideoAudio {
    /// Inclusive minimum embedded-audio sample rate, in kHz.
    pub const MIN_SAMPLE_RATE_KHZ: f64 = 8.0;
    /// Inclusive maximum embedded-audio sample rate, in kHz.
    pub const MAX_SAMPLE_RATE_KHZ: f64 = 96.0;

    /// Whether a normalized embedded-audio rate satisfies the external contract.
    pub fn sample_rate_is_valid(rate: f64) -> bool {
        rate.is_finite() && (Self::MIN_SAMPLE_RATE_KHZ..=Self::MAX_SAMPLE_RATE_KHZ).contains(&rate)
    }
}

/// Synthetic video-generation policy (`synthetic.video`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoSpec {
    /// Audio track.
    pub audio: VideoAudio,
    /// Clips per request.
    pub batch_size: u32,
    /// Video codec.
    pub codec: String,
    /// Duration, seconds.
    pub duration: f64,
    /// Container format (`webm`/`mp4`/…).
    pub format: String,
    /// Frames per second.
    pub fps: u32,
    /// Synthesis pattern.
    pub synth_type: String,
    /// Width, pixels (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Height, pixels (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

/// Shared-prefix / prefix-pool policy (`synthetic.prefix_prompts`). Two mutually
/// exclusive modes: shared-system+user-context, or a length+pool_size pool.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefixPrompts {
    /// Shared system prompt length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_system_length: Option<u32>,
    /// Per-user context prompt length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_context_length: Option<u32>,
    /// Pool prefix length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length: Option<u32>,
    /// Prefix pool size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool_size: Option<u32>,
}

/// Rankings query-passage generation policy.
///
/// All fields are always serialized. Default values are 10 passages, 128
/// tokens per passage, and 32 query tokens.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rankings {
    /// Number of passages per ranking request.
    pub passages: Distribution,
    /// Token length per passage.
    pub passage_tokens: Distribution,
    /// Token length of the query.
    pub query_tokens: Distribution,
}

/// How authored turns and live model replies accumulate into a request body.
///
/// Authoring mirror of `aiperf_workloads::dataset::model::ConversationContextMode`. `aiperf-core`
/// does not depend on `aiperf-workloads` and cannot name it, so the serde spellings here
/// are the contract: they must stay byte-identical to that enum's, because the
/// engine decodes this value straight into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextMode {
    /// Turns are deltas; live replies are appended between later turns.
    DeltasWithoutResponses,
    /// Turns are deltas carrying authored replies; live replies are discarded.
    DeltasWithResponses,
    /// Every turn is a self-contained array carrying authored replies.
    MessageArrayWithResponses,
    /// Every turn is a self-contained user-only array; live replies are merged.
    MessageArrayWithoutResponses,
}

/// The typed synthetic dataset body.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Synthetic {
    /// Exact system prompt applied to every generated conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Authored context mode, which outranks every value the format, endpoint,
    /// or row shape would otherwise derive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_mode: Option<ContextMode>,
    /// Prompt-generation policy; the materializer synthesizes the default
    /// block when none is authored.
    pub prompts: Prompts,
    /// Shared-prefix / prefix-pool policy (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_prompts: Option<PrefixPrompts>,
    /// Synthetic image generation (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images: Option<ImageSpec>,
    /// Synthetic audio generation (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioSpec>,
    /// Synthetic video generation (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoSpec>,
    /// Rankings/rerank query-passage generation (present when a rankings flag is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rankings: Option<Rankings>,
    /// Sampling order.
    pub sampling: Sampling,
    /// Turns-per-session distribution (multi-turn; present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turns: Option<Distribution>,
    /// Per-turn delay as a ratio of think time; the materializer applies the
    /// producer default (full think time).
    pub turn_delay_ratio: f64,
    /// Number of dataset entries (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entries: Option<u32>,
    /// Deterministic generation seed (present when set). Without it the synthetic
    /// loader falls back to the run seed, so an authored per-dataset seed that is
    /// not projected here runs unseeded — random session ids and prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_seed: Option<u64>,
    /// Number of conversation sessions (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_conversations: Option<u32>,
    /// Per-turn fixed delay distribution in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_delay_ms: Option<Distribution>,
    /// End a multi-turn conversation as soon as one of its turns is truncated
    /// by the output-token cap (present when authored). `None` resolves to the
    /// loader's default; see [`end_conversation_on_truncation_enabled`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_conversation_on_truncation: Option<bool>,
}

/// Recorded-agent replay configuration attached to an `agent_recording` file dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordedAgentGraphConfig {
    /// Source format used to decode the recorded session.
    pub source_format: RecordedAgentSourceFormat,
    /// Whether Claude Code subagent sessions participate in the replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_subagents: Option<bool>,
    /// Root directory resolving manifest-relative recordings and task assets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_root: Option<std::path::PathBuf>,
    /// Execute recorded tool commands instead of retaining their recorded gaps.
    pub execute_tools: bool,
    /// Fallback image for a low-level tool recipe without an adapter image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_image: Option<String>,
    /// PinchBench environment image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinch_image: Option<String>,
    /// Per-command wall-clock deadline in seconds.
    ///
    /// Absent keeps each environment recipe's own default bound; an authored
    /// `ToolNode.timeout_ns` outranks both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command_timeout_seconds: Option<f64>,
    /// Docker stop/removal deadline in seconds.
    pub container_stop_timeout_seconds: f64,
    /// Session-shell graceful shutdown deadline in seconds.
    pub session_close_grace_seconds: f64,
    /// Declares the per-trace timing warmup for the recorded-agent scenario
    /// lock's provenance. The replay runtime attaches the fail-fast,
    /// timing-only warmup plan to every replay trace unconditionally (the
    /// whole-system replay record's measurement boundary); this flag records
    /// that posture, and the canonical recorded-agent scenario requires it.
    pub emit_warmup: bool,
    /// Timing-warmup passes per replayed trace before the measured clock
    /// starts (`aiperf eval replay --warmup-passes`). Absent means one
    /// pass: the measurement-boundary warmup every replay trace runs. An
    /// authored zero is rejected at preparation — the boundary warmup cannot
    /// be disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_passes: Option<u32>,
    /// Resume an interrupted manifest run.
    pub resume: bool,
    /// Opt-in Playback Bundle v1 output directory; one trial
    /// subdirectory is written per completed replay trace
    /// this invocation actually dispatches. Absent leaves recorded-agent
    /// replay execution behavior and timing unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback_output: Option<std::path::PathBuf>,
    /// Policy for Harbor ATIF steps whose `llm_call_count` exceeds one.
    /// Absent (refuse) keeps the exact-import default; `reconstruct` is an
    /// explicit opt-in to lossy lowering and only applies to
    /// `source_format=harbor_atif`.
    #[serde(default, skip_serializing_if = "AtifAggregatedStepPolicy::is_refuse")]
    pub atif_aggregated_steps: AtifAggregatedStepPolicy,
    /// The bound eval-run replay descriptor written by `aiperf eval replay`'s
    /// source binding. Required for `source_format=eval_run`, rejected for
    /// every other source format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_run: Option<EvalRunReplayBinding>,
    /// The replay's declared inference-cache isolation policy for
    /// non-eval-run sources (an eval-run binding carries its own). `warm`
    /// reuses a source's recorded namespace and is refused when the source
    /// records none rather than silently degrading to `fresh`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_isolation: Option<EvalReplayCacheIsolation>,
    /// Explicit opt-in to executing recorded tool commands on the host without
    /// a Docker sandbox. Recorded commands are untrusted input; absent refuses
    /// the local backend rather than silently selecting it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_host_tools: Option<bool>,
    /// Free-form hardware description recorded verbatim (`unknown` valid):
    /// joins the replay resume identity's topology facts for non-eval-run
    /// sources (an eval-run binding carries its own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware: Option<String>,
}

/// The binding document's schema tag, recorded in replay evidence.
pub const EVAL_REPLAY_BINDING_SCHEMA: &str = "aiperf.eval.replay-binding/1";

/// The `aiperf.eval.replay-binding/1` descriptor: `aiperf eval replay`'s
/// bound source carried into the runtime's recorded-agent preparation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunReplayBinding {
    /// Always `aiperf.eval.replay-binding/1`.
    pub schema: String,
    /// The source run's plan digest at bind time.
    pub plan_digest: String,
    /// Raw SHA-256 of the plan.json bytes at bind time: the runtime re-hashes
    /// the file it actually reads and refuses a post-bind swap (the canonical
    /// plan digest alone cannot detect one).
    pub plan_sha256: String,
    /// Free-form hardware description, recorded verbatim (`unknown` valid).
    pub hardware: String,
    /// The replay's declared inference-cache isolation policy.
    #[serde(default)]
    pub cache_isolation: EvalReplayCacheIsolation,
    /// The run's observed topology facts at bind time (endpoint, daemon,
    /// host, concurrency): they join the replay resume identity, so a resumed
    /// run under different topology never joins silently.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<EvalRunReplayTopology>,
    /// Admitted trials in source order.
    pub trials: Vec<EvalRunReplayTrial>,
}

/// The bind-time observed topology facts carried by an eval run replay
/// binding into the resume identity.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunReplayTopology {
    /// The endpoint authority as invoked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_authority: Option<String>,
    /// The docker daemon locality as observed through the client.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_daemon: Option<String>,
    /// The docker daemon's platform, when it reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_platform: Option<String>,
    /// Logical CPUs on the client host, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_cpus: Option<u64>,
    /// Total memory bytes on the client host, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_memory_bytes: Option<u64>,
    /// Trials replayed simultaneously.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
}

/// Inference-cache isolation policy for eval replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalReplayCacheIsolation {
    /// Each replayed trial runs with a new cache-isolation namespace
    /// (cold-cache-honest endpoint comparisons).
    #[default]
    Fresh,
    /// Reuse the source's recorded namespace; refused when the source
    /// carries none.
    Warm,
    /// No isolation transform.
    Off,
}

impl std::fmt::Display for EvalReplayCacheIsolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Fresh => "fresh",
            Self::Warm => "warm",
            Self::Off => "off",
        })
    }
}

impl std::str::FromStr for EvalReplayCacheIsolation {
    type Err = EvalReplayCacheIsolationParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "fresh" => Ok(Self::Fresh),
            "warm" => Ok(Self::Warm),
            "off" => Ok(Self::Off),
            _ => Err(EvalReplayCacheIsolationParseError),
        }
    }
}

/// The cache-isolation spelling error.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("cache isolation must be one of: fresh, warm, off")]
pub struct EvalReplayCacheIsolationParseError;

/// One admitted eval replay trial with its restored environment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunReplayTrial {
    /// The trial identity (`<profile>/<task>/rep-<n>/trial-<m>`).
    pub trial: String,
    /// Run-relative trial directory.
    pub trial_dir: String,
    /// Sealed lowercase hex SHA-256 of `trajectory.jsonl`.
    pub trajectory_sha256: String,
    /// The trial's persisted image identity.
    pub recorded_image: String,
    /// The image the replay executes (recorded or `--image` retarget).
    pub executed_image: String,
    /// The agent completed but verification never settled.
    #[serde(default, skip_serializing_if = "is_false")]
    pub verify_incomplete: bool,
    /// The restored environment in graph recipe form
    /// (`ResolvedTraceEnvironment` serialization).
    pub environment: serde_json::Value,
    /// Staged workspace source tree for overlay-shaped tasks; absent for
    /// image-native workspaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_source: Option<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl Default for RecordedAgentGraphConfig {
    fn default() -> Self {
        Self {
            source_format: RecordedAgentSourceFormat::default(),
            include_subagents: None,
            replay_root: None,
            execute_tools: false,
            tool_image: None,
            pinch_image: None,
            command_timeout_seconds: None,
            container_stop_timeout_seconds: default_container_stop_timeout_seconds(),
            session_close_grace_seconds: default_session_close_grace_seconds(),
            emit_warmup: false,
            warmup_passes: None,
            resume: false,
            playback_output: None,
            atif_aggregated_steps: AtifAggregatedStepPolicy::default(),
            eval_run: None,
            cache_isolation: None,
            allow_host_tools: None,
            hardware: None,
        }
    }
}

fn default_container_stop_timeout_seconds() -> f64 {
    5.0
}

fn default_session_close_grace_seconds() -> f64 {
    1.0
}

/// A file-backed trace or replay dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileDataset {
    /// Exact system prompt applied to every composed conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Authored context mode, which outranks every value the format, endpoint,
    /// or row shape would otherwise derive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_mode: Option<ContextMode>,
    /// Native file format id, omitted when the runtime should auto-detect it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// Corpus-wide interpretation of timestamps nested inside Weka subagent
    /// markers (`auto`, `absolute`, or `relative`). Unset uses `auto` for Weka
    /// inputs: auto selects `relative` if any child precedes its marker by more
    /// than 1 microsecond, otherwise `absolute`; the heuristic cannot certify
    /// uniform conventions. `absolute` uses root-trace time and `relative` adds
    /// the marker time. Rejected for non-Weka formats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weka_nested_timestamp_basis: Option<String>,
    /// Sampling order.
    pub sampling: Sampling,
    /// Format-specific loader options (open bag).
    pub options: serde_json::Map<String, serde_json::Value>,
    /// Absolute path to the dataset file/directory (present when path-backed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Exact remote source version pinned during the parent's access stage.
    /// Execution must refuse an origin or cached entry that does not match.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_version: Option<String>,
    /// Content digest selected during the parent's access stage, required for
    /// unversioned sources where equal version labels prove nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_sha256: Option<String>,
    /// Number of dataset entries (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entries: Option<u32>,
    /// Deterministic sampling seed (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_seed: Option<u64>,
    /// Output sequence length distribution (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub osl: Option<Distribution>,
    /// Shared prompt-source selection (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts: Option<PromptSelection>,
    /// Inline records, passed through verbatim when `path` is absent. Retained
    /// as exact authored JSON text (rather than a decoded `Value`) so the
    /// recorded-trace pipeline can preserve identifiers wider than 64 bits;
    /// structural readers decode locally via [`Self::records_value`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub records: Option<Box<serde_json::value::RawValue>>,
    /// Recorded-graph synthesis block set by `--synthesis-*` flags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesis: Option<serde_json::Value>,
    /// Recorded-agent replay settings, present only for `agent_recording` inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<RecordedAgentGraphConfig>,
    /// Per-conversation cache-bust marker policy (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_bust: Option<CacheBust>,
    /// Fetch remote image URLs at generation time and inline them as data URLs
    /// (`--prefetch-media-urls`). Omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prefetch_media_urls: bool,
    /// End a multi-turn conversation as soon as one of its turns is truncated
    /// by the output-token cap (present when authored). `None` resolves to the
    /// loader's default; see [`end_conversation_on_truncation_enabled`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_conversation_on_truncation: Option<bool>,
}

impl FileDataset {
    /// The inline records decoded to a plain value for structural checks.
    /// Numbers wider than 64 bits round through `f64` in the decoded view,
    /// which presence/shape checks never read. The retained text is always
    /// structurally valid JSON, but a non-finite number (e.g. `1e999`) still
    /// fails this decode — the caller must fail closed on that error rather
    /// than dropping or panicking.
    pub fn records_value(&self) -> Result<Option<serde_json::Value>, serde_json::Error> {
        self.records
            .as_ref()
            .map(|raw| serde_json::from_str(raw.get()))
            .transpose()
    }
}

/// A named public dataset with explicit source coordinates.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicDataset {
    /// Exact system prompt applied to every composed conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Authored context mode, which outranks every value the format, endpoint,
    /// or row shape would otherwise derive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_mode: Option<ContextMode>,
    /// Output-length distribution used only when a record has no authored limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub osl: Option<Distribution>,
    /// Catalog name (e.g. `sharegpt`).
    pub name: String,
    /// Native loader format id.
    pub format: String,
    /// Source coordinates (HuggingFace or URL; open bag).
    pub source: serde_json::Value,
    /// Loader options (columns/multi_turn/max_conversations).
    pub options: serde_json::Map<String, serde_json::Value>,
    /// Corpus-wide interpretation of timestamps nested inside Weka subagent
    /// markers (`auto`, `absolute`, or `relative`). Unset uses `auto` for Weka
    /// inputs: auto selects `relative` if any child precedes its marker by more
    /// than 1 microsecond, otherwise `absolute`; the heuristic cannot certify
    /// uniform conventions. `absolute` uses root-trace time and `relative` adds
    /// the marker time. Rejected for non-Weka public datasets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weka_nested_timestamp_basis: Option<String>,
    /// Sampling order.
    pub sampling: Sampling,
    /// Number of dataset entries (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entries: Option<u32>,
    /// Author-intent provenance for `entries`: `Some(true)` when the user
    /// named the entry count directly (`--num-dataset-entries` or an authored
    /// `entries`), `Some(false)` when the CLI backfilled `entries` from
    /// `--num-conversations`/`--request-count`. Unset means a
    /// programmatically authored config, where a present `entries` is explicit
    /// intent. Mirrors the oracle's `_entries_explicit` sentinel
    /// (pinned ai-dynamo/aiperf @ 30e1005d6); unlike the oracle's
    /// `exclude=True` field this one crosses
    /// the protocol-v2 boundary, so it serializes whenever pinned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entries_explicit: Option<bool>,
    /// Deterministic sampling seed (present when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random_seed: Option<u64>,
    /// Shared prompt-source selection (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts: Option<PromptSelection>,
    /// Recorded-graph synthesis block set by `--synthesis-*` flags or a scenario
    /// lock (t* window, idle-gap cap, cache-bust target). Threaded through so the
    /// public recorded-graph path applies the same trajectory-start snapshot the
    /// file path does; absent for non-recorded public datasets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesis: Option<serde_json::Value>,
    /// Per-conversation cache-bust marker policy (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_bust: Option<CacheBust>,
    /// Fetch remote image URLs at generation time and inline them as data URLs
    /// (`--prefetch-media-urls`). Omitted when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prefetch_media_urls: bool,
    /// End a multi-turn conversation as soon as one of its turns is truncated
    /// by the output-token cap (present when authored). `None` resolves to the
    /// loader's default; see [`end_conversation_on_truncation_enabled`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_conversation_on_truncation: Option<bool>,
}

/// One typed dataset (discriminated by `type`).
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
// A single run builds exactly one dataset; the size gap between variants is not
// worth a `Box` indirection (which would also complicate the serde tag round-trip).
#[allow(clippy::large_enum_variant)]
pub enum Dataset {
    /// Synthetically generated prompts.
    Synthetic(Synthetic),
    /// File-backed trace/replay dataset.
    File(FileDataset),
    /// Named public dataset.
    Public(PublicDataset),
    /// Live-agent task corpus for a `WorkloadKind::Agent` run.
    AgentTasks(AgentTasksDataset),
}

/// Whether a dataset format token selects the `h_cua_perf` loader.
///
/// The registry selects a loader by the normalized format name
/// ([`crate::registry::registry_id::normalize_ident`]), so an authored
/// `H_CUA_PERF` or `h-cua-perf` selects the same loader and every check keyed
/// on that loader must recognize the same spellings.
pub fn is_h_cua_perf_format(format: &str) -> bool {
    crate::registry::registry_id::normalize_ident(format) == "h_cua_perf"
}

/// Resolve a custom file loader's `end_conversation_on_truncation` metadata.
/// Auto-detection passes `None` and therefore stays off, matching the oracle.
pub fn custom_file_end_conversation_on_truncation_default(format: Option<&str>) -> bool {
    format
        .map(crate::registry::registry_id::normalize_ident)
        .as_deref()
        == Some("speed_bench_qualitative")
}

/// Resolve a dataset's effective `end_conversation_on_truncation`.
///
/// The explicit setting wins; `None` takes the public-dataset catalog's loader
/// default or the custom file loader's metadata, else false. Mirrors the
/// oracle's `end_conversation_on_truncation_enabled`
/// (in its dataset truncation config). The custom
/// `speed_bench_qualitative` file loader is the native loader that opts in.
pub fn end_conversation_on_truncation_enabled(dataset: &Dataset) -> bool {
    match dataset {
        Dataset::Synthetic(synthetic) => synthetic.end_conversation_on_truncation.unwrap_or(false),
        Dataset::File(file) => file.end_conversation_on_truncation.unwrap_or_else(|| {
            custom_file_end_conversation_on_truncation_default(file.format.as_deref())
        }),
        Dataset::Public(public) => public.end_conversation_on_truncation.unwrap_or_else(|| {
            crate::config::model::public_catalog::lookup_entry(&public.name)
                .is_some_and(|(_, meta)| meta.end_conversation_on_truncation)
        }),
        // The live-agent task corpus drives a native agent loop, never a
        // linear multi-turn conversation chain.
        Dataset::AgentTasks(_) => false,
    }
}

/// `AIPERF_DATASET_WEKA_TOOL_SHAPED_MESSAGES` — the environment spelling of
/// the WEKA tool-shaping control (the oracle's
/// `Environment.DATASET.WEKA_TOOL_SHAPED_MESSAGES`,
/// defined in the oracle's environment configuration).
///
/// @env type: bool
/// @env default: const
/// @env description: Opt-in: WEKA trace reconstruction emits the OpenAI tool-call wire shape for turns classified as tool-result continuations (the same-delta assistant message gains a synthetic tool_calls entry and the turn's new input is sent as a role='tool' message instead of plain user text; content unchanged). An authored dataset `options.tool_shaped_messages` wins when present. Accepted spellings are Pydantic's twelve case-insensitive boolean forms with no surrounding whitespace (1/true/t/yes/y/on and 0/false/f/no/n/off); unset keeps Python AIPerf default false, and a set but unparseable value fails the run instead of coercing to false.
pub const WEKA_TOOL_SHAPED_MESSAGES_ENV: &str = "AIPERF_DATASET_WEKA_TOOL_SHAPED_MESSAGES";
const DEFAULT_WEKA_TOOL_SHAPED_MESSAGES: bool = false;

/// The authored `options.tool_shaped_messages` value, when the dataset kind
/// carries an options map. Synthetic and live-agent corpora have no options.
pub fn dataset_tool_shaped_messages_option(dataset: &Dataset) -> Option<bool> {
    match dataset {
        Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
        Dataset::File(dataset) => dataset.options.get("tool_shaped_messages"),
        Dataset::Public(dataset) => dataset.options.get("tool_shaped_messages"),
    }
    .and_then(serde_json::Value::as_bool)
}

/// Resolve a dataset's effective WEKA tool-shaping control.
///
/// The authored `options.tool_shaped_messages` wins when present; the
/// environment variable is the fallback and the oracle default is `false`.
/// A set but unparseable environment value is an error rather than a silent
/// `false`, matching the pinned oracle's Pydantic `bool` field, which fails
/// the run instead of coercing. Both the reconstruction that emits the
/// messages and the AgentX provenance that reports the control resolve it
/// here, so the artifact cannot claim shaping the run did not apply.
pub fn weka_tool_shaped_messages_enabled(
    dataset: Option<&Dataset>,
) -> Result<bool, crate::env::EnvError> {
    if let Some(value) = dataset.and_then(dataset_tool_shaped_messages_option) {
        return Ok(value);
    }
    resolve_weka_tool_shaped_messages(crate::env::read_raw(WEKA_TOOL_SHAPED_MESSAGES_ENV)?)
}

/// Pure resolution from the already-read environment value, so the accepted
/// spelling matrix is testable without mutating process-global state.
fn resolve_weka_tool_shaped_messages(raw: Option<String>) -> Result<bool, crate::env::EnvError> {
    match raw {
        None => Ok(DEFAULT_WEKA_TOOL_SHAPED_MESSAGES),
        Some(raw) => crate::env::parse_python_bool(
            WEKA_TOOL_SHAPED_MESSAGES_ENV,
            &raw,
            crate::env::BoolValueRedaction::Expose,
        ),
    }
}

/// `AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES` — the environment spelling of the
/// WEKA fork-parent-message control (the oracle's
/// `Environment.DATASET.WEKA_FORK_PARENT_MESSAGES`).
///
/// @env type: bool
/// @env default: const
/// @env description: Keep the parent's message layout in a forked WEKA child's first turn over their shared hash prefix. False uses the flat system+user split. An authored dataset `options.fork_parent_messages` wins when present, matching the tool-shaped-message control's precedence. Accepted spellings are Pydantic's twelve case-insensitive boolean forms with no surrounding whitespace; unset keeps Python AIPerf default true, and a set but unparseable value fails the run instead of coercing.
pub const WEKA_FORK_PARENT_MESSAGES_ENV: &str = "AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES";
const DEFAULT_WEKA_FORK_PARENT_MESSAGES: bool = true;

/// The authored `options.fork_parent_messages` Boolean for file/public datasets.
/// Synthetic and live-agent corpora carry no options map.
pub fn dataset_fork_parent_messages_option(dataset: &Dataset) -> Option<bool> {
    match dataset {
        Dataset::Synthetic(_) | Dataset::AgentTasks(_) => None,
        Dataset::File(dataset) => dataset.options.get("fork_parent_messages"),
        Dataset::Public(dataset) => dataset.options.get("fork_parent_messages"),
    }
    .and_then(serde_json::Value::as_bool)
}

/// Resolve the effective WEKA fork-parent-message control.
///
/// Authored `options.fork_parent_messages` wins; the environment is fallback and
/// the oracle default remains `true`. This has the same precedence as
/// [`weka_tool_shaped_messages_enabled`], whose distinct default remains `false`.
/// A set but unparseable fallback is an error, not a silent `true`.
pub fn weka_fork_parent_messages_enabled(
    dataset: Option<&Dataset>,
) -> Result<bool, crate::env::EnvError> {
    if let Some(value) = dataset.and_then(dataset_fork_parent_messages_option) {
        return Ok(value);
    }
    resolve_weka_fork_parent_messages(crate::env::read_raw(WEKA_FORK_PARENT_MESSAGES_ENV)?)
}

/// `AIPERF_DATASET_HF_ROUTE` — the acquisition route for a Hugging Face
/// dataset source.
///
/// The selector governs an unpinned source, where the default ([`HfRoute::Viewer`])
/// keeps the Dataset Viewer `/rows` behaviour every existing run already has.
/// A source the public-dataset catalog pins with a `revision` reads the
/// repository-artifact route under **every** selector value, so pinning is the
/// catalog's adoption path and not an operator setting: the date-locked
/// `weka_trace` keys already take that route with no operator decision. The
/// repository-artifact route is measurably faster on the WEKA cc-trace corpora
/// but is not byte-identical to `/rows` (its stored timing columns differ at
/// ~1e-11 s, absorbed at integer-microsecond quantization), so adopting it for
/// a further source is a decision to record in the catalog or in the
/// environment — never a silent default change.
///
/// @env type: enum
/// @env default: viewer
/// @env description: Acquisition route for Hugging Face dataset sources. `viewer` (default) reads the Dataset Viewer /rows API; a configured revision still reads the pinned repository artifacts. `artifact` reads the pinned repository artifacts and fails closed when the dataset has no configured revision. `auto` reads the artifacts only for a format with no image/video/audio column and with explicit config/split coordinates, and uses the Viewer otherwise, because the artifact route inlines media as base64 data: URLs. A configured revision on a media corpus still reads the artifacts, because the pin selected that route rather than `auto`. An unpinned text-only source reads `main`, which is not reproducible across fetches. Because the coordinate check is the only fallback, an unpinned source whose default branch is not `main`, or whose repository has no supported tabular file for the requested config and split, fails under `auto` where `viewer` succeeds; pin a revision to make the route explicit. The media exclusion governs only the selection step: the Viewer path's own fallback to the artifacts on a non-throttle error still inlines media, under `viewer` and `auto` alike. The artifact route is not byte-identical to /rows; adopting it for an unpinned source is an operator decision, while a catalog entry that pins a revision reads the artifact route under every value of this variable, so the date-locked weka_trace keys do not consult this default. The selector is process-global: it applies to every tabular Hugging Face source in the run, including SPEED-Bench external-dataset fetches. It is read from the process environment at each production acquisition construction site except the SPEED-Bench pinned placeholder loader, which leaves the `viewer` default because its source is pinned to `SPEED_BENCH_REVISION`, so every route resolves to the artifact read. Because the other sites read it per process, a distributed or Kubernetes run whose processes do not all share the variable can acquire the same source on different routes, or fail validation on one process only; set it uniformly across every process. `h_cua_perf` is exempt: it always downloads its manifest and trace artifacts directly, so `viewer` and `auto` read those artifacts at `main` while `artifact` fails closed for an unpinned source. Values are trimmed and matched case-insensitively; an unrecognized value fails config validation rather than falling back.
pub const HF_ROUTE_ENV: &str = "AIPERF_DATASET_HF_ROUTE";

/// Resolve the Hugging Face acquisition route from the process environment.
///
/// An unrecognized value is an error, not a fallback: a typo must not silently
/// keep the Viewer route after the operator asked for the artifact one.
pub fn hf_route_from_env() -> Result<HfRoute, crate::env::EnvError> {
    resolve_hf_route(crate::env::read_raw(HF_ROUTE_ENV)?.as_deref())
}

/// Pure resolution from the already-read environment value, so the accepted
/// spelling matrix is testable without mutating process-global state.
///
/// `pub(crate)` so config validation can reuse the same grammar instead of
/// duplicating it.
pub(crate) fn resolve_hf_route(raw: Option<&str>) -> Result<HfRoute, crate::env::EnvError> {
    let Some(raw) = raw else {
        return Ok(HfRoute::Viewer);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "viewer" => Ok(HfRoute::Viewer),
        "artifact" => Ok(HfRoute::Artifact),
        "auto" => Ok(HfRoute::Auto),
        _ => Err(crate::env::EnvError::new(
            HF_ROUTE_ENV,
            format!("must be one of viewer, artifact, auto; got {raw:?}"),
        )),
    }
}

/// Pure resolution from the already-read environment value, so the accepted
/// spelling matrix is testable without mutating process-global state.
fn resolve_weka_fork_parent_messages(raw: Option<String>) -> Result<bool, crate::env::EnvError> {
    match raw {
        None => Ok(DEFAULT_WEKA_FORK_PARENT_MESSAGES),
        Some(raw) => crate::env::parse_python_bool(
            WEKA_FORK_PARENT_MESSAGES_ENV,
            &raw,
            crate::env::BoolValueRedaction::Expose,
        ),
    }
}

// Manually dispatched because the derived internally-tagged decode buffers
// members into serde's `Content`, which cannot deliver serde_json's raw-value
// token — buffering would break the file dataset's exact-text `records`.
// `records` is the one raw-text member; every other member decodes as a plain
// `Value` through the original map access, so the enclosing parser's
// depth/numeric budget still governs it exactly as the derived dispatch did.
impl<'de> Deserialize<'de> for Dataset {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct DatasetVisitor;
        impl<'de> serde::de::Visitor<'de> for DatasetVisitor {
            type Value = Dataset;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a dataset object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<Dataset, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut tag = None::<String>;
                // `None` = the member is absent; `Some(None)` = authored null
                // (stays absent, matching the plain `Option` field contract).
                let mut records = None::<Option<Box<serde_json::value::RawValue>>>;
                let mut members: Vec<(String, serde_json::Value)> = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "type" {
                        if tag.is_some() {
                            return Err(serde::de::Error::duplicate_field("type"));
                        }
                        tag = Some(map.next_value::<String>()?);
                    } else if key == "records" {
                        if records.is_some() {
                            return Err(serde::de::Error::duplicate_field("records"));
                        }
                        records =
                            Some(map.next_value::<Option<Box<serde_json::value::RawValue>>>()?);
                    } else {
                        members.push((key, map.next_value::<serde_json::Value>()?));
                    }
                }
                let tag = tag.ok_or_else(|| serde::de::Error::missing_field("type"))?;
                match tag.as_str() {
                    "file" => {
                        let mut file: FileDataset =
                            decode_dataset_members(&members).map_err(serde::de::Error::custom)?;
                        file.records = records.flatten();
                        Ok(Dataset::File(file))
                    }
                    other => {
                        // `records` is a FileDataset-only member: every other
                        // variant keeps the derived decoder's unknown-field
                        // refusal (the Null stand-in only feeds that refusal —
                        // no current variant accepts a `records` member).
                        if records.is_some() {
                            members.push(("records".to_owned(), serde_json::Value::Null));
                        }
                        match other {
                            "synthetic" => Ok(Dataset::Synthetic(
                                decode_dataset_members(&members)
                                    .map_err(serde::de::Error::custom)?,
                            )),
                            "public" => Ok(Dataset::Public(
                                decode_dataset_members(&members)
                                    .map_err(serde::de::Error::custom)?,
                            )),
                            "agent_tasks" => Ok(Dataset::AgentTasks(
                                decode_dataset_members(&members)
                                    .map_err(serde::de::Error::custom)?,
                            )),
                            other => Err(serde::de::Error::unknown_variant(
                                other,
                                &["synthetic", "file", "public", "agent_tasks"],
                            )),
                        }
                    }
                }
            }
        }
        deserializer.deserialize_map(DatasetVisitor)
    }
}

/// Decode one variant payload from the captured members (minus the `type`
/// tag). A free function with an owned-type bound keeps the member borrows at
/// the local scope; a closure returning the `MapDeserializer` would force the
/// deserializer's invariant lifetime onto them.
fn decode_dataset_members<T>(
    members: &[(String, serde_json::Value)],
) -> std::result::Result<T, serde_json::Error>
where
    T: serde::de::DeserializeOwned,
{
    serde::Deserialize::deserialize(serde::de::value::MapDeserializer::new(
        members.iter().map(|(key, value)| (key.as_str(), value)),
    ))
}

/// The agent-task dataset body (`type: agent_tasks`): the session corpus a
/// `cfg.agent` run admits from. Valid only alongside the `agent:` block (the
/// workload selector); `config::validate` enforces the pairing.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentTasksDataset {
    /// The task source.
    pub source: AgentTaskSource,
}

/// One agent-task source spelling.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentTaskSource {
    /// A JSONL file of agent tasks, one `{"task_id": …, "instruction": …}`
    /// object per line (`task_id` optional; the line's position names it
    /// otherwise). Read once at plan time, bounded and no-follow.
    pub instructions: std::path::PathBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file_with_records(records: &str) -> FileDataset {
        FileDataset {
            system_prompt: None,
            context_mode: None,
            format: Some("weka_trace".to_owned()),
            weka_nested_timestamp_basis: None,
            sampling: Sampling("sequential".to_owned()),
            options: serde_json::Map::new(),
            path: None,
            resolved_version: None,
            resolved_sha256: None,
            entries: None,
            random_seed: None,
            osl: None,
            prompts: None,
            records: Some(serde_json::value::RawValue::from_string(records.to_owned()).unwrap()),
            synthesis: None,
            graph: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        }
    }

    #[test]
    fn end_conversation_on_truncation_prefers_the_explicit_setting_over_the_catalog() {
        // SPEED-Bench qualitative defaults on from the public catalog.
        let public = |explicit: Option<bool>| {
            Dataset::Public(PublicDataset {
                system_prompt: None,
                context_mode: None,
                osl: None,
                name: "speed_bench_qualitative".to_owned(),
                format: "speed_bench".to_owned(),
                source: serde_json::json!({}),
                options: serde_json::Map::new(),
                weka_nested_timestamp_basis: None,
                sampling: Sampling("sequential".to_owned()),
                entries: None,
                entries_explicit: None,
                random_seed: None,
                prompts: None,
                synthesis: None,
                cache_bust: None,
                prefetch_media_urls: false,
                end_conversation_on_truncation: explicit,
            })
        };
        assert!(end_conversation_on_truncation_enabled(&public(None)));
        assert!(end_conversation_on_truncation_enabled(&public(Some(true))));
        // An explicit `false` outranks the loader default.
        assert!(!end_conversation_on_truncation_enabled(&public(Some(
            false
        ))));

        // A dataset with no loader default resolves to off.
        let Dataset::Public(mut other) = public(None) else {
            panic!("unexpected test case")
        };
        other.name = "sharegpt".to_owned();
        assert!(!end_conversation_on_truncation_enabled(&Dataset::Public(
            other
        )));

        // Ordinary file formats have no opt-in metadata: explicit or off.
        let file = |explicit: Option<bool>| {
            Dataset::File(FileDataset {
                end_conversation_on_truncation: explicit,
                ..file_with_records("[]")
            })
        };
        assert!(!end_conversation_on_truncation_enabled(&file(None)));
        assert!(end_conversation_on_truncation_enabled(&file(Some(true))));

        // The custom SPEED-Bench qualitative loader carries the same default
        // for a file dataset as its public-catalog counterpart.
        let mut speed_bench = file(None);
        {
            let Dataset::File(dataset) = &mut speed_bench else {
                panic!("unexpected test case")
            };
            dataset.format = Some("speed_bench_qualitative".to_owned());
        }
        assert!(end_conversation_on_truncation_enabled(&speed_bench));
        {
            let Dataset::File(dataset) = &mut speed_bench else {
                panic!("unexpected test case")
            };
            dataset.format = Some(" SPEED-BENCH-QUALITATIVE ".to_owned());
        }
        // The loader lookup follows the oracle's `_normalize_name` (lowercase
        // plus `-` to `_`, no whitespace trimming), so a padded spelling is a
        // distinct, unregistered format: it selects no loader default, and the
        // loader registry refuses it as unknown rather than reading it as
        // SPEED-Bench.
        assert!(
            !end_conversation_on_truncation_enabled(&speed_bench),
            "a whitespace-padded format is not the SPEED-Bench loader"
        );
    }

    #[test]
    fn records_value_fails_closed_on_out_of_range_numbers_without_panicking() {
        let file = file_with_records(r#"[{"id": 1e999}]"#);
        assert!(
            file.records_value().is_err(),
            "a non-finite number must fail the structural view, never panic"
        );
    }

    #[test]
    fn records_value_keeps_valid_wide_ids_exact_in_text_and_rounded_in_view() {
        let file = file_with_records(r#"[{"id": 18446744073709551616}]"#);
        assert!(
            file.records
                .as_ref()
                .unwrap()
                .get()
                .contains("18446744073709551616"),
            "the retained text keeps every digit"
        );
        let value = file.records_value().expect("wide ids decode").unwrap();
        assert_eq!(
            value[0]["id"],
            serde_json::json!(18446744073709551616_f64),
            "the structural view rounds through f64 by design"
        );
    }

    #[test]
    fn records_value_depth_matches_the_plain_value_parse() {
        let deep = format!("[{}1{}]", "[".repeat(512), "]".repeat(512));
        let file = file_with_records(&deep);
        assert_eq!(
            file.records_value().is_ok(),
            serde_json::from_str::<serde_json::Value>(&deep).is_ok(),
            "depth acceptance must match the plain Value parse"
        );
    }

    #[test]
    fn dataset_decode_keeps_the_derived_dispatch_refusals() {
        // The hand-written member decode replaces the derived
        // internally-tagged dispatch; its refusal contract is unchanged.
        let error = serde_json::from_str::<Dataset>(r#"{"type": "bogus"}"#)
            .expect_err("unknown variant refused");
        assert!(error.to_string().contains("unknown variant"), "{error}");
        let error = serde_json::from_str::<Dataset>(
            r#"{"type": "file", "format": "weka_trace", "bogus_field": 1}"#,
        )
        .expect_err("unknown field refused");
        assert!(error.to_string().contains("unknown field"), "{error}");
        let error =
            serde_json::from_str::<Dataset>(r#"{"type": "file", "format": "a", "format": "b"}"#)
                .expect_err("duplicate member refused");
        assert!(error.to_string().contains("duplicate field"), "{error}");
        let error = serde_json::from_str::<Dataset>(r#"{"type": "file", "type": "file"}"#)
            .expect_err("duplicate type tag refused");
        assert!(error.to_string().contains("duplicate field"), "{error}");
    }

    #[test]
    fn dataset_decode_charges_nonrecords_members_to_the_envelope_depth_budget() {
        // The hand-written dispatch decodes non-records members as plain
        // Values through the ORIGINAL map access, so the enclosing parser's
        // recursion budget governs them exactly as the derived
        // internally-tagged dispatch did. Derive the boundary from a
        // derived-reference control decoding the same document instead of
        // hardcoding a container count against serde_json's internals.
        #[derive(serde::Deserialize)]
        #[serde(tag = "type", rename_all = "snake_case")]
        #[allow(dead_code)]
        enum DerivedReference {
            File {
                format: Option<String>,
                sampling: String,
                options: serde_json::Map<String, serde_json::Value>,
            },
        }
        let document = |arrays: usize| {
            format!(
                r#"{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{"nested":{}0{}}}}}"#,
                "[".repeat(arrays),
                "]".repeat(arrays)
            )
        };
        let reference_refusal_depth = (1..1024)
            .find(|&arrays| serde_json::from_str::<DerivedReference>(&document(arrays)).is_err())
            .expect("the derived reference must hit the envelope recursion budget");
        assert!(
            reference_refusal_depth > 1,
            "the envelope itself must fit before the nested member"
        );
        let accepted = document(reference_refusal_depth - 1);
        serde_json::from_str::<Dataset>(&accepted)
            .expect("dispatch accepts the deepest document the derived reference accepts");
        let refused = document(reference_refusal_depth);
        let error = serde_json::from_str::<Dataset>(&refused)
            .expect_err("dispatch refuses at the derived-reference boundary");
        assert!(error.to_string().contains("recursion limit"), "{error}");
    }

    #[test]
    fn dataset_decode_records_member_keeps_its_standalone_raw_budget() {
        // records is the intended raw-text exception: raw capture does not
        // charge the envelope, and the standalone structural view still
        // enforces the plain-Value depth budget (pinned above). The boundary
        // comes from the plain-Value reference parse, not a hardcoded count.
        let bare = |arrays: usize| format!("{}1{}", "[".repeat(arrays), "]".repeat(arrays));
        let view_refusal_depth = (1..1024)
            .find(|&arrays| serde_json::from_str::<serde_json::Value>(&bare(arrays)).is_err())
            .expect("the plain Value parse must hit its recursion budget");
        let source = format!(
            r#"{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{}},"path":null,"records":{}}}"#,
            bare(view_refusal_depth + 1)
        );
        let dataset = serde_json::from_str::<Dataset>(&source)
            .expect("records raw capture does not charge the envelope");
        let Dataset::File(file) = dataset else {
            panic!("file variant");
        };
        assert!(
            file.records_value().is_err(),
            "the standalone records view still enforces the plain-Value depth budget"
        );
    }

    #[test]
    fn recorded_agent_graph_defaults_match_the_direct_contract() {
        let config = RecordedAgentGraphConfig::default();
        // Absent, not 900.0: an unset per-command deadline leaves each
        // environment recipe's own bound in force.
        assert_eq!(config.command_timeout_seconds, None);
        assert_eq!(config.container_stop_timeout_seconds, 5.0);
        assert_eq!(config.session_close_grace_seconds, 1.0);
        assert!(!config.execute_tools);
        assert!(!config.emit_warmup);
        assert!(!config.resume);
        assert_eq!(
            config.atif_aggregated_steps,
            AtifAggregatedStepPolicy::Refuse
        );
    }

    #[test]
    fn harbor_atif_spellings_and_the_aggregated_step_policy_wire_contract() {
        let format: RecordedAgentSourceFormat =
            serde_json::from_value(serde_json::json!("harbor_atif"))
                .expect("harbor_atif deserializes");
        assert_eq!(format, RecordedAgentSourceFormat::HarborAtif);
        assert_eq!(format.to_string(), "harbor_atif");
        assert_eq!(
            serde_json::to_value(format).expect("source format serializes"),
            serde_json::json!("harbor_atif")
        );
        for spelling in ["harbor_atif", "harbor-atif"] {
            assert_eq!(
                spelling
                    .parse::<RecordedAgentSourceFormat>()
                    .expect("harbor_atif spelling parses"),
                RecordedAgentSourceFormat::HarborAtif
            );
        }

        let graph = RecordedAgentGraphConfig::default();
        let wire = serde_json::to_value(&graph).expect("default graph serializes");
        assert!(
            wire.get("atif_aggregated_steps").is_none(),
            "the refuse default stays absent from the wire: {wire}"
        );

        let mut wire = serde_json::to_value(RecordedAgentGraphConfig::default())
            .expect("default graph serializes");
        wire["source_format"] = serde_json::json!("harbor_atif");
        wire["atif_aggregated_steps"] = serde_json::json!("reconstruct");
        let graph: RecordedAgentGraphConfig =
            serde_json::from_value(wire).expect("lossy opt-in deserializes");
        assert_eq!(graph.source_format, RecordedAgentSourceFormat::HarborAtif);
        assert_eq!(
            graph.atif_aggregated_steps,
            AtifAggregatedStepPolicy::Reconstruct
        );
        let wire = serde_json::to_value(graph).expect("lossy graph serializes");
        assert_eq!(
            wire["atif_aggregated_steps"],
            serde_json::json!("reconstruct")
        );

        assert!(
            "lower".parse::<AtifAggregatedStepPolicy>().is_err(),
            "unknown policy spellings fail closed"
        );
    }

    #[test]
    fn synthetic_tag_and_scalar_dist() {
        let d = Dataset::Synthetic(Synthetic {
            system_prompt: None,
            context_mode: None,
            prompts: Prompts {
                batch_size: 1,
                isl: Distribution {
                    mean: Some(550.0),
                    stddev: Some(0.0),
                    ..Default::default()
                },
                osl: None,
                num_prefix_prompts: None,
                prefix_prompt_length: None,
                block_size: None,
                corpus: Some("coding".into()),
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
            sampling: Sampling("sequential".into()),
            turns: None,
            turn_delay_ratio: 1.0,
            entries: Some(1),
            random_seed: None,
            num_conversations: None,
            turn_delay_ms: None,
            end_conversation_on_truncation: None,
        });
        let v = serde_json::to_value(&d).unwrap();
        assert_eq!(v["type"], serde_json::json!("synthetic"));
        assert_eq!(
            v["prompts"]["isl"],
            serde_json::json!({"mean":550.0,"stddev":0.0})
        );
        assert_eq!(v["prompts"]["isl"].get("value"), None);
        assert_eq!(v["prompts"]["corpus"], serde_json::json!("coding"));
    }

    #[test]
    fn weka_message_controls_keep_their_distinct_oracle_defaults() {
        assert!(resolve_weka_fork_parent_messages(None).unwrap());
        assert!(!resolve_weka_tool_shaped_messages(None).unwrap());
    }

    #[test]
    fn weka_tool_shaped_messages_is_off_when_unset() {
        assert!(!resolve_weka_tool_shaped_messages(None).unwrap());
    }

    #[test]
    fn weka_tool_shaped_messages_accepts_pydantics_true_spellings() {
        // The pinned oracle declares this control as a Pydantic `bool` field,
        // so every one of its twelve case-insensitive spellings is accepted.
        for spelling in ["1", "true", "TRUE", "True", "t", "T", "y", "Y", "yes", "on"] {
            assert!(
                resolve_weka_tool_shaped_messages(Some(spelling.to_owned())).unwrap(),
                "{spelling:?} must enable tool shaping"
            );
        }
    }

    #[test]
    fn weka_tool_shaped_messages_accepts_pydantics_false_spellings() {
        for spelling in ["0", "false", "FALSE", "f", "n", "no", "off"] {
            assert!(
                !resolve_weka_tool_shaped_messages(Some(spelling.to_owned())).unwrap(),
                "{spelling:?} must disable tool shaping"
            );
        }
    }

    #[test]
    fn weka_tool_shaped_messages_rejects_values_pydantic_rejects() {
        // Pydantic does not trim and does not accept numeric or partial
        // spellings; the oracle fails the run rather than coercing to false.
        for spelling in ["", " true ", "2", "1.0", "garbage", "yes please"] {
            let error = match resolve_weka_tool_shaped_messages(Some(spelling.to_owned())) {
                Ok(value) => panic!("{spelling:?} must be rejected, got {value}"),
                Err(error) => error,
            };
            assert_eq!(error.var(), WEKA_TOOL_SHAPED_MESSAGES_ENV);
        }
    }

    #[test]
    fn hf_route_defaults_to_viewer_and_accepts_the_three_spellings() {
        assert_eq!(resolve_hf_route(None).unwrap(), HfRoute::Viewer);
        assert_eq!(HfRoute::default(), HfRoute::Viewer);
        for (raw, expected) in [
            ("viewer", HfRoute::Viewer),
            ("artifact", HfRoute::Artifact),
            ("auto", HfRoute::Auto),
            // Trimmed and case-insensitive, matching the other documented
            // dataset environment switches.
            ("  ARTIFACT\n", HfRoute::Artifact),
            ("Auto", HfRoute::Auto),
        ] {
            assert_eq!(resolve_hf_route(Some(raw)).unwrap(), expected, "{raw:?}");
        }
    }

    #[test]
    fn hf_route_rejects_an_unknown_value_instead_of_falling_back() {
        for spelling in ["", " ", "viewers", "artifacts", "automatic", "0", "true"] {
            let error = match resolve_hf_route(Some(spelling)) {
                Ok(route) => panic!("{spelling:?} must be rejected, got {route:?}"),
                Err(error) => error,
            };
            assert_eq!(error.var(), HF_ROUTE_ENV);
            let text = error.to_string();
            assert!(
                text.contains("viewer") && text.contains("artifact") && text.contains("auto"),
                "the error must name the accepted values: {text}"
            );
        }
    }

    #[test]
    fn authored_tool_shaping_option_outranks_the_environment() {
        let mut dataset = file_with_records("[]");
        dataset
            .options
            .insert("tool_shaped_messages".to_owned(), serde_json::json!(true));
        assert_eq!(
            dataset_tool_shaped_messages_option(&Dataset::File(dataset.clone())),
            Some(true)
        );
        assert!(
            weka_tool_shaped_messages_enabled(Some(&Dataset::File(dataset))).unwrap(),
            "the authored option must win without consulting the environment"
        );

        // Synthetic and live-agent corpora carry no options map at all.
        let synthetic: Dataset = serde_json::from_value(serde_json::json!({
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {}},
            "sampling": "sequential",
            "turn_delay_ratio": 1.0
        }))
        .expect("minimal synthetic dataset");
        assert_eq!(dataset_tool_shaped_messages_option(&synthetic), None);
    }

    #[test]
    fn cache_bust_wire_accepts_snake_case_and_rejects_authoring_alias() {
        let cache_bust: CacheBust = serde_json::from_value(serde_json::json!({
            "target": "system_suffix",
            "media_uuids": true
        }))
        .unwrap();
        assert!(cache_bust.media_uuids);
        let error = serde_json::from_value::<CacheBust>(serde_json::json!({
            "target": "system_suffix",
            "mediaUuids": true
        }))
        .unwrap_err()
        .to_string();
        assert!(error.contains("unknown field `mediaUuids`"), "{error}");
    }
}
