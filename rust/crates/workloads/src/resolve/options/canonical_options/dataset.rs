// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset list-owner authoring: the Config v2 dataset value grammars and the
//! dataset item lowering.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::graph::generated_agent::{SaltMode, parse_execution_nonce};
use aiperf_core::canonical_options;
use aiperf_core::config::authoring::value::AuthoredValue;
use aiperf_core::config::model::dataset::{
    AtifAggregatedStepPolicy, AudioSpec, ContextMode, Dataset, Distribution, EmpiricalPoint,
    FileDataset, ImageSpec, Peak, PrefixPrompts, PublicDataset, RecordedAgentGraphConfig,
    RecordedAgentSourceFormat, Sampling, SeqDistEntry, VideoAudio, VideoSpec, is_h_cua_perf_format,
};
use aiperf_macros::ConfigDecodeKeys;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use aiperf_core::config::model::dataset::Rankings;

use crate::resolve::options::canonical_plan::{
    AudioOverlay, CanonicalOverlay, DatasetOverlay, DatasetSelector, FileOptionsOverlay,
    ImageOverlay, RecordedAgentGraphOverlay, SelectedDatasetOverlay, TraceSynthesisOverlay,
    VideoOverlay, default_dataset,
};
use crate::resolve::options::config::values::{
    normalize_sample_rate_khz, overlay_dataset_option, parse_cache_bust, parse_context_mode,
    parse_random_corpus_style, parse_random_range_ratio, parse_sequence_distribution,
    read_system_prompt_file, recorded_agent_source_format,
};

canonical_options! {
    owner = dataset;
    options_root = crate::resolve::options;
    decode_surface = crate::resolve::options::option_surface;
    defaults(
        validate = accept_dataset_value,
        absence = derived(lower_dataset_item),
        auto = forbidden,
    );

    /// Plan-layer identifier (sweep dot-paths, error messages): required on
    /// `datasets:` list entries, optional on the singular `dataset:` shorthand.
    /// For public entries without an explicit `dataset` or `source`, this
    /// selects the catalog id. Otherwise it is a plan identity, dropped at
    /// lowering; public wire names are always the resolved source identity.
    #[option(
        yaml(canonical = "name"),
    )]
    name: String;

    /// Dataset item `type`.
    #[option(
        yaml(canonical = "type"),
    )]
    dataset_type: String;

    /// Dataset item `entries`.
    #[option(
        yaml(canonical = "entries"),
    )]
    entries: u32;

    /// Dataset item `randomSeed`.
    #[option(
        yaml(canonical = "randomSeed"),
    )]
    random_seed: u64;

    /// Dataset item `sampling`.
    #[option(
        yaml(canonical = "sampling"),
    )]
    sampling: String;

    /// Dataset item `format`.
    #[option(
        yaml(canonical = "format"),
    )]
    format: String;

    /// Dataset item `dataset`.
    #[option(
        yaml(canonical = "dataset"),
    )]
    dataset: String;

    /// Dataset item `source`.
    #[option(
        yaml(canonical = "source"),
    )]
    source: ConfigPublicDatasetSource;

    /// Dataset item `options`.
    #[option(
        yaml(canonical = "options", deserialize_with = deserialize_present),
    )]
    options: serde_json::Map<String, Value>;

    /// Dataset item `hf_subset`.
    #[option(
        yaml(canonical = "hf_subset"),
    )]
    hf_subset: String;

    /// Dataset item `hf_weka_dataset`.
    #[option(
        yaml(canonical = "hf_weka_dataset"),
    )]
    hf_weka_dataset: String;

    /// Dataset item `hf_mooncake_dataset`.
    #[option(
        yaml(canonical = "hf_mooncake_dataset"),
    )]
    hf_mooncake_dataset: String;

    /// Dataset item `hf_mooncake_split`.
    #[option(
        yaml(canonical = "hf_mooncake_split"),
    )]
    hf_mooncake_split: String;

    /// Dataset item `mooncake_trace_to_hf_mapping`.
    #[option(
        yaml(canonical = "mooncake_trace_to_hf_mapping", deserialize_with = deserialize_present),
    )]
    mooncake_trace_to_hf_mapping: BTreeMap<String, String>;

    /// Dataset item `filters`.
    #[option(
        yaml(canonical = "filters", deserialize_with = deserialize_present),
    )]
    filters: BTreeMap<String, String>;

    /// Dataset item `path`.
    #[option(
        yaml(canonical = "path"),
    )]
    path: String;

    /// Inline file-dataset rows are endpoint-defined records and therefore retain
    /// their exact JSON text through Config-v2 lowering.
    #[option(
        yaml(canonical = "records"),
    )]
    records: Box<serde_json::value::RawValue>;

    /// Dataset item `system_prompt`.
    #[option(
        cli(
            long = "system-prompt",
            selector = only,
            heading = "Input",
            order = 86,
            help = "System prompt text prepended to requests",
        ),
        yaml(canonical = "system_prompt"),
        wire = "system_prompt",
    )]
    system_prompt: String;

    /// Dataset item `context_mode`.
    #[option(
        yaml(canonical = "context_mode"),
    )]
    context_mode: ContextMode;

    /// Dataset item `prompt_batch_size`.
    #[option(
        yaml(canonical = "prompt_batch_size"),
    )]
    prompt_batch_size: u32;

    /// Dataset item `image_batch_size`.
    #[option(
        yaml(canonical = "image_batch_size"),
    )]
    image_batch_size: u32;

    /// Dataset item `audio_batch_size`.
    #[option(
        yaml(canonical = "audio_batch_size"),
    )]
    audio_batch_size: u32;

    /// Dataset item `video_batch_size`.
    #[option(
        yaml(canonical = "video_batch_size"),
    )]
    video_batch_size: u32;

    /// Synthetic input-length shorthand sibling for `prompts.isl`
    /// (the oracle's `SyntheticDataset.isl`, hoisted into `prompts` by
    /// `_hoist_synthetic_prompt_fields`); the file/public branches refuse
    /// it by name, matching the oracle's `extra="forbid"` models.
    #[option(
        yaml(canonical = "isl"),
    )]
    isl: ConfigDistribution;

    /// File/public output-length fallback; row-authored limits take
    /// precedence. On synthetic datasets this is the shorthand sibling for
    /// `prompts.osl` (the oracle's `SyntheticDataset.osl`, hoisted into
    /// `prompts` by `_hoist_synthetic_prompt_fields`).
    #[option(
        yaml(canonical = "osl"),
    )]
    osl: ConfigDistribution;

    /// Dataset item `prompts`.
    #[option(
        yaml(canonical = "prompts"),
    )]
    prompts: ConfigPrompts;

    /// Dataset item `images`.
    #[option(
        yaml(canonical = "images"),
    )]
    images: ConfigImages;

    /// Dataset item `audio`.
    #[option(
        yaml(canonical = "audio"),
    )]
    audio: ConfigAudio;

    /// Dataset item `video`.
    #[option(
        yaml(canonical = "video"),
    )]
    video: ConfigVideo;

    /// Dataset item `prefix_prompts`.
    #[option(
        yaml(canonical = "prefix_prompts"),
    )]
    prefix_prompts: ConfigPrefixPrompts;

    /// Dataset item `turns`.
    #[option(
        yaml(canonical = "turns"),
    )]
    turns: ConfigDistribution;

    // Oracle spelling is `turnDelay`/`turn_delay`; the wire contract keeps
    // `turn_delay_ms` (the runner v2 contract declares `turn_delay_ms`).
    #[option(
        yaml(canonical = "turn_delay_ms", aliases = ["turnDelay", "turn_delay"]),
    )]
    turn_delay_ms: ConfigDistribution;

    /// Dataset item `turn_delay_ratio`.
    #[option(
        yaml(canonical = "turn_delay_ratio"),
    )]
    turn_delay_ratio: f64;

    /// Dataset item `block_size`.
    #[option(
        yaml(canonical = "block_size"),
    )]
    block_size: u32;

    /// Dataset item `synthesis`.
    #[option(
        yaml(canonical = "synthesis"),
    )]
    synthesis: ConfigSynthesis;

    /// Dataset item `graph`.
    #[option(
        yaml(canonical = "graph"),
    )]
    graph: ConfigRecordedAgentGraph;

    /// Dataset item `trace_session_sample_ratio`.
    #[option(
        cli(
            long = "trace-session-sample-ratio",
            selector = only,
            heading = "Input",
            order = 101,
            help = "Fraction of trace sessions to keep for replay, sampled whole-session to preserve multi-turn integrity; deterministic when `--random-seed` is set",
        ),
        yaml(canonical = "trace_session_sample_ratio"),
        validate = validate_trace_session_sample_ratio,
    )]
    trace_session_sample_ratio: f64;

    /// Dataset item `inter_turn_delay_cap_seconds`.
    #[option(
        cli(
            long = "inter-turn-delay-cap-seconds",
            selector = only,
            heading = "Input",
            order = 102,
            help = "Clamp per-turn replay delays to at most this many seconds (authored graphs: dag_jsonl only; conditional_graph uses edge anchors)",
        ),
        yaml(canonical = "inter_turn_delay_cap_seconds"),
        validate = validate_inter_turn_delay_cap_seconds,
    )]
    inter_turn_delay_cap_seconds: f64;

    /// Dataset item `weka_nested_timestamp_basis`.
    #[option(
        cli(
            long = "weka-nested-timestamp-basis",
            selector = only,
            heading = "Input",
            order = 116,
            value_parser = ["auto", "absolute", "relative"],
            help = "Interpretation of timestamps inside Weka subagent entries: `absolute` treats them as root-trace timestamps, `relative` adds the subagent marker timestamp, and `auto` selects relative for the entire corpus if any child precedes its marker by more than 1 microsecond, otherwise absolute. Full-input validation always runs; auto is a heuristic and cannot detect every mixed or malformed convention. Use an explicit basis when the producer convention is known",
        ),
        yaml(canonical = "weka_nested_timestamp_basis"),
    )]
    weka_nested_timestamp_basis: String;

    /// Dataset item `max_idle_gap_cap_seconds`.
    #[option(
        cli(
            long = "max-idle-gap-cap-seconds",
            selector = only,
            heading = "Input",
            order = 103,
            help = "Collapse idle gaps between consecutive requests across all sessions to at most this many seconds",
        ),
        yaml(canonical = "max_idle_gap_cap_seconds"),
        validate = validate_max_idle_gap_cap_seconds,
    )]
    max_idle_gap_cap_seconds: f64;

    /// Dataset item `replay_speedup`.
    #[option(
        cli(
            long = "replay-speedup",
            selector = only,
            heading = "Input",
            order = 104,
            help = "Trace replay wall-clock compression (10 = 10x faster than recorded)",
        ),
        yaml(canonical = "replay_speedup"),
        validate = validate_replay_speedup,
    )]
    replay_speedup: f64;

    /// Dataset item `open_loop_replay`.
    #[option(
        cli(
            long = "open-loop-replay",
            negation = "no-open-loop-replay",
            selector = only,
            heading = "Input",
            order = 105,
            shape = optional_value,
            help = "Open-loop replay (default): each session starts at its absolute recorded timestamp, scaled by --replay-speedup",
        ),
        yaml(canonical = "open_loop_replay"),
    )]
    open_loop_replay: bool;

    /// Dataset item `open_loop_strict`.
    #[option(
        cli(
            long = "open-loop-strict",
            selector = only,
            heading = "Input",
            order = 107,
            shape = switch,
            help = "In open-loop replay, fire every trace row at its absolute recorded timestamp as an independent single-turn session, trading away multi-turn grouping and session metrics",
        ),
        yaml(canonical = "open_loop_strict"),
    )]
    open_loop_strict: bool;

    /// Dataset item `omit_kv_hints`.
    #[option(
        cli(
            long = "omit-kv-hints",
            selector = only,
            heading = "Input",
            order = 108,
            shape = switch,
            help = "Drop recorded KV-cache hints (hash_ids, block_size) from replayed request bodies, for strict frontends that reject unknown parameters",
        ),
        yaml(canonical = "omit_kv_hints"),
    )]
    omit_kv_hints: bool;

    /// Dataset item `force_min_tokens`.
    #[option(
        cli(
            long = "force-min-tokens",
            negation = "no-force-min-tokens",
            selector = only,
            heading = "Input",
            order = 109,
            shape = optional_value,
            help = "Pin min_tokens to the recorded output length so replayed generations match recorded lengths",
        ),
        yaml(canonical = "force_min_tokens"),
    )]
    force_min_tokens: bool;

    /// Dataset item `end_conversation_on_truncation`.
    #[option(
        cli(
            long = "end-conversation-on-truncation",
            negation = "no-end-conversation-on-truncation",
            selector = only,
            heading = "Input",
            order = 117,
            shape = optional_value,
            help = "End a multi-turn conversation as soon as a turn is truncated by the output-token cap (finish_reason=length, Anthropic stop_reason=max_tokens, or an incomplete Responses reply), skipping its remaining turns; the truncated turn is still measured. Default: on for the SPEED-Bench qualitative public datasets (and their per-category splits), spec_al_mtbench, and file datasets with format speed_bench_qualitative, off otherwise. Rejected for DAG datasets and agentic replay. The ended-conversation and skipped-turn counts are recorded in the phase statistics and exported as conversations_ended_on_truncation and turns_skipped_on_truncation on scheduled runs, including controller-routed distributed runs; independent distributed reports omit them",
        ),
        yaml(canonical = "end_conversation_on_truncation"),
    )]
    end_conversation_on_truncation: bool;

    /// Dataset item `prefetch_media_urls`.
    #[option(
        cli(
            long = "prefetch-media-urls",
            selector = only,
            heading = "Input",
            order = 111,
            shape = switch,
            help = "Download remote image URLs before the run starts",
        ),
        yaml(canonical = "prefetch_media_urls", deserialize_with = deserialize_present),
    )]
    prefetch_media_urls: bool;

    /// Dataset item `cache_bust`. Decodes through [`ConfigCacheBust`] so the
    /// wire `CacheBust` stays a strict DTO while authoring keeps accepting an
    /// empty section (`target` defaults to `none`).
    #[option(
        yaml(canonical = "cache_bust", deserialize_with = decode_cache_bust),
    )]
    cache_bust: aiperf_core::config::model::dataset::CacheBust;

    /// Drop authored trace turn delays on replay (`--ignore-trace-delays`).
    /// The wire field is run-level; lowering hoists the single authored
    /// dataset's value onto the run.
    #[option(
        cli(
            long = "ignore-trace-delays",
            selector = only,
            heading = "Input",
            order = 90,
            shape = switch,
            help = "Ignore relative scheduled inter-turn delays or graph edge delays; trajectory WEKA replay also drops per-turn timestamps and API times. Under a fixed schedule the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace and tracelab it therefore suppresses fixed-schedule auto-promotion, and an explicit --fixed-schedule wins and the flag is ignored",
        ),
        yaml(canonical = "ignore_trace_delays"),
    )]
    ignore_trace_delays: bool;

    #[option(
        cli(
            long = "synthetic-input-tokens-mean",
            selector = only,
            heading = "Input",
            order = 1,
            visible_aliases = ["prompt-input-tokens-mean", "isl"],
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_value,
            help = "Mean number of tokens for synthetically generated input prompts. The value counts the special tokens the `--tokenizer` adds (e.g. BOS) and any prompt-budget overhead (chat-template wrapping under `--apply-chat-template`, cache-bust markers), so prompt text is generated around this value minus both. The server sees this length only when it uses the same tokenizer and adds nothing outside the budget (a chat endpoint wraps messages in its own template unless `--apply-chat-template` budgets that wrapping). `--seq-dist` pairs skip the special-token subtraction but still lose the overhead. Pass a comma-separated list (e.g. --isl 128,512,2048) to sweep over multiple input lengths; the list becomes a sweep on datasets.main.prompts.isl.mean",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.isl",
    )]
    synthetic_input_tokens_mean: f64;

    #[option(
        cli(
            long = "synthetic-input-tokens-stddev",
            selector = only,
            heading = "Input",
            order = 2,
            visible_aliases = ["prompt-input-tokens-stddev", "isl-stddev"],
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_value,
            help = "Standard deviation for synthetic input prompt token lengths. Pass a comma-separated list (e.g. --isl-stddev 10,50,200) to sweep over multiple stddev values; the list becomes a sweep on datasets.main.prompts.isl.stddev. Pair with a zip-mode --isl sweep to model realistic small/medium/large traffic shapes",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.isl",
    )]
    synthetic_input_tokens_stddev: f64;

    #[option(
        cli(
            long = "prompt-corpus",
            selector = only,
            heading = "Input",
            order = 3,
            help = "Source corpus for synthetic prompt text: 'sonnet' (Shakespeare sonnets) or 'coding' (code, shell output, JSON, tracebacks, diffs)",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.corpus",
        wire = "prompts.corpus",
    )]
    prompt_corpus: String;

    #[option(
        cli(
            long = "output-tokens-mean",
            selector = only,
            heading = "Input",
            order = 4,
            visible_aliases = ["prompt-output-tokens-mean", "osl"],
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_value,
            help = "Mean number of tokens to request in model outputs via `max_completion_tokens` field. Controls response length for synthetic and some custom datasets; ordinary single_turn and multi_turn files use it as a fallback when a turn has no authored output_length. When not set, the model determines output length unless the dataset supplies it. Pass a comma-separated list (e.g. --osl 64,128,256) to sweep over multiple output lengths; the list becomes a sweep on datasets.main.prompts.osl.mean",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.osl",
    )]
    output_tokens_mean: f64;

    #[option(
        cli(
            long = "output-tokens-stddev",
            selector = only,
            heading = "Input",
            order = 5,
            visible_aliases = ["prompt-output-tokens-stddev", "osl-stddev"],
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_value,
            help = "Standard deviation for output token length requests. Pass a comma-separated list (e.g. --osl-stddev 10,50) to sweep over multiple stddev values; the list becomes a sweep on datasets.main.prompts.osl.stddev",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.osl",
    )]
    output_tokens_stddev: f64;

    #[option(
        cli(
            long = "audio-length-mean",
            selector = only,
            heading = "Input",
            order = 6,
            help = "Mean duration in seconds for synthetically generated audio files",
        ),
        absence = derived(lower_cli_datasets),
        path = "audio.length",
    )]
    audio_length_mean: f64;

    #[option(
        cli(
            long = "audio-length-stddev",
            selector = only,
            heading = "Input",
            order = 7,
            help = "Standard deviation for synthetic audio duration in seconds",
        ),
        absence = derived(lower_cli_datasets),
        path = "audio.length",
    )]
    audio_length_stddev: f64;

    #[option(
        cli(
            long = "audio-format",
            selector = only,
            heading = "Input",
            order = 8,
            help = "File format for generated audio files",
        ),
        absence = derived(lower_cli_datasets),
        path = "audio.format",
    )]
    audio_format: String;

    #[option(
        cli(
            long = "audio-depths",
            selector = only,
            heading = "Input",
            order = 10,
            value_delimiter = ',',
            num_args = 1..,
            help = "List of audio bit depths in bits to randomly select from when generating audio files",
        ),
        validate = validate_audio_depths,
        absence = derived(lower_cli_datasets),
        path = "audio.depths",
    )]
    audio_depths: Vec<u32>;

    #[option(
        cli(
            long = "audio-sample-rates",
            selector = only,
            heading = "Input",
            order = 11,
            value_delimiter = ',',
            num_args = 1..,
            help = "A list of audio sample rates to randomly select from in kHz",
        ),
        validate = validate_audio_sample_rates,
        absence = derived(lower_cli_datasets),
        path = "audio.sample_rates",
    )]
    audio_sample_rates: Vec<f64>;

    #[option(
        cli(
            long = "audio-num-channels",
            selector = only,
            heading = "Input",
            order = 12,
            help = "Number of audio channels for synthetic audio generation",
        ),
        validate = validate_audio_num_channels,
        absence = derived(lower_cli_datasets),
        path = "audio.channels",
    )]
    audio_num_channels: u32;

    #[option(
        cli(
            long = "rankings-passages-mean",
            selector = only,
            heading = "Input",
            order = 13,
            help = "Mean number of passages to include per ranking request",
        ),
        absence = derived(lower_cli_datasets),
    )]
    rankings_passages_mean: f64;

    #[option(
        cli(
            long = "rankings-passages-stddev",
            selector = only,
            heading = "Input",
            order = 14,
            help = "Standard deviation for number of passages per ranking request",
        ),
        absence = derived(lower_cli_datasets),
    )]
    rankings_passages_stddev: f64;

    #[option(
        cli(
            long = "rankings-passages-prompt-token-mean",
            selector = only,
            heading = "Input",
            order = 15,
            help = "Mean token length for each passage in ranking requests",
        ),
        absence = derived(lower_cli_datasets),
    )]
    rankings_passages_prompt_token_mean: f64;

    #[option(
        cli(
            long = "rankings-passages-prompt-token-stddev",
            selector = only,
            heading = "Input",
            order = 16,
            help = "Standard deviation for passage token lengths in ranking requests",
        ),
        absence = derived(lower_cli_datasets),
    )]
    rankings_passages_prompt_token_stddev: f64;

    #[option(
        cli(
            long = "rankings-query-prompt-token-mean",
            selector = only,
            heading = "Input",
            order = 17,
            help = "Mean token length for query text in ranking requests",
        ),
        absence = derived(lower_cli_datasets),
    )]
    rankings_query_prompt_token_mean: f64;

    #[option(
        cli(
            long = "rankings-query-prompt-token-stddev",
            selector = only,
            heading = "Input",
            order = 18,
            help = "Standard deviation for query token lengths in ranking requests",
        ),
        absence = derived(lower_cli_datasets),
    )]
    rankings_query_prompt_token_stddev: f64;

    #[option(
        cli(
            long = "video-width",
            selector = only,
            heading = "Input",
            order = 19,
            help = "Video frame width in pixels",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.width",
    )]
    video_width: u32;

    #[option(
        cli(
            long = "video-height",
            selector = only,
            heading = "Input",
            order = 20,
            help = "Video frame height in pixels",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.height",
    )]
    video_height: u32;

    #[option(
        cli(
            long = "video-duration",
            selector = only,
            heading = "Input",
            order = 21,
            help = "Duration in seconds for each synthetically generated video clip",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.duration",
    )]
    video_duration: f64;

    #[option(
        cli(
            long = "video-fps",
            selector = only,
            heading = "Input",
            order = 22,
            help = "Frames per second for generated video",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.fps",
    )]
    video_fps: u32;

    #[option(
        cli(
            long = "video-format",
            selector = only,
            heading = "Input",
            order = 23,
            help = "Container format for generated video files",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.format",
    )]
    video_format: String;

    #[option(
        cli(
            long = "video-codec",
            selector = only,
            heading = "Input",
            order = 24,
            help = "Video codec for generated video files",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.codec",
    )]
    video_codec: String;

    #[option(
        cli(
            long = "video-synth-type",
            selector = only,
            heading = "Input",
            order = 25,
            help = "Algorithm for generating synthetic video content",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.synth_type",
    )]
    video_synth_type: String;

    #[option(
        cli(
            long = "video-audio-num-channels",
            selector = only,
            heading = "Input",
            order = 26,
            help = "Number of audio channels to embed in generated video files. 0 = disabled (no audio track, default), 1 = mono, 2 = stereo",
        ),
        validate = validate_video_audio_num_channels,
        absence = derived(lower_cli_datasets),
        path = "video.audio.channels",
    )]
    video_audio_num_channels: u32;

    #[option(
        cli(
            long = "video-audio-sample-rate",
            selector = only,
            heading = "Input",
            order = 27,
            help = "Audio sample rate in Hz or kHz for the embedded audio track",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.audio.sample_rate",
    )]
    video_audio_sample_rate: f64;

    #[option(
        cli(
            long = "video-audio-codec",
            selector = only,
            heading = "Input",
            order = 28,
            help = "Audio codec for the embedded audio track",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.audio.codec",
    )]
    video_audio_codec: String;

    #[option(
        cli(
            long = "video-audio-depth",
            selector = only,
            heading = "Input",
            order = 30,
            help = "Audio bit depth for the embedded audio track",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.audio.depth",
    )]
    video_audio_depth: u32;

    #[option(
        cli(
            long = "image-width-mean",
            selector = only,
            heading = "Input",
            order = 31,
            help = "Mean width in pixels for synthetically generated images",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.width",
    )]
    image_width_mean: f64;

    #[option(
        cli(
            long = "image-width-stddev",
            selector = only,
            heading = "Input",
            order = 32,
            help = "Standard deviation for synthetic image widths in pixels",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.width",
    )]
    image_width_stddev: f64;

    #[option(
        cli(
            long = "image-height-mean",
            selector = only,
            heading = "Input",
            order = 33,
            help = "Mean height in pixels for synthetically generated images",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.height",
    )]
    image_height_mean: f64;

    #[option(
        cli(
            long = "image-height-stddev",
            selector = only,
            heading = "Input",
            order = 34,
            help = "Standard deviation for synthetic image heights in pixels",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.height",
    )]
    image_height_stddev: f64;

    #[option(
        cli(
            long = "image-format",
            selector = only,
            heading = "Input",
            order = 36,
            help = "Image file format for generated images",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.format",
    )]
    image_format: String;

    #[option(
        cli(
            long = "image-source",
            selector = only,
            heading = "Input",
            order = 37,
            help = "Source image generation mode (default `noise`)",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.source",
    )]
    image_source: String;

    #[option(
        cli(
            long = "image-source-sampling",
            selector = only,
            heading = "Input",
            order = 38,
            help = "How source images are selected from finite image sources selected by `--image-source assets` or `--image-source <directory>`",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.source_sampling",
    )]
    image_source_sampling: String;

    #[option(
        cli(
            long = "prompt-prefix-pool-size",
            selector = only,
            heading = "Input",
            order = 40,
            visible_aliases = ["prefix-prompt-pool-size", "num-prefix-prompts"],
            help = "Number of distinct prefix prompts to generate for K-V cache testing",
        ),
        absence = derived(lower_cli_datasets),
        path = "prefix_prompts",
    )]
    prompt_prefix_pool_size: u32;

    #[option(
        cli(
            long = "prompt-prefix-length",
            selector = only,
            heading = "Input",
            order = 41,
            visible_aliases = ["prefix-prompt-length"],
            help = "Token length of each generated prefix prompt",
        ),
        absence = derived(lower_cli_datasets),
        path = "prefix_prompts",
    )]
    prompt_prefix_length: u32;

    #[option(
        cli(
            long = "shared-system-prompt-length",
            ident = prompt_prefix_shared_system_length,
            selector = only,
            heading = "Input",
            order = 42,
            help = "Token length of the shared system-prompt prefix prepended to every prompt",
        ),
        absence = derived(lower_cli_datasets),
        path = "prefix_prompts",
    )]
    prompt_prefix_shared_system_length: u32;

    #[option(
        cli(
            long = "user-context-prompt-length",
            ident = prompt_prefix_user_context_length,
            selector = only,
            heading = "Input",
            order = 43,
            help = "Token length of the per-user context suffix appended after the shared system prompt",
        ),
        absence = derived(lower_cli_datasets),
        path = "prefix_prompts",
    )]
    prompt_prefix_user_context_length: u32;

    #[option(
        cli(
            long = "random-range-ratio",
            ident = prompt_random_range_ratio,
            selector = only,
            heading = "Input",
            order = 44,
            help = "Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.random_range_ratio",
    )]
    prompt_random_range_ratio: String;

    #[option(
        cli(
            long = "random-corpus-style",
            ident = prompt_random_corpus_style,
            selector = only,
            heading = "Input",
            order = 45,
            help = "Benchmark style for RANDOM corpus generation",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.random_corpus_style",
    )]
    prompt_random_corpus_style: String;

    #[option(
        cli(
            long = "num-dataset-entries",
            selector = only,
            heading = "Input",
            order = 46,
            visible_aliases = ["num-prompts"],
            help = "Total number of unique entries to generate for the dataset. For random_pool files, sizes generated conversations without limiting pool rows. Does not cap source records in single_turn, multi_turn, raw_payload, or most trace files. For weka_trace files, selects only the first eligible traces up to this limit; use --num-conversations to limit conversations issued from ordinary files. On a streaming public-dataset key that is not entries-first this does not raise the implied request-count cap — use --request-count or --num-conversations (docs/benchmark-datasets.md)",
        ),
        absence = derived(lower_cli_datasets),
        path = "entries",
    )]
    num_dataset_entries: u32;

    #[option(
        env(var = "AIPERF_DATASET__TURNS__MEAN", type_hint = "f64 (finite)", apply = crate::resolve::options::config::env::apply_dataset_turns_mean),
        cli(
            long = "session-turns-mean",
            selector = only,
            heading = "Input",
            order = 47,
            visible_aliases = ["conversation-turn-mean"],
            field = Vec<f64>,
            value_delimiter = ',',
            pack = first_value,
            help = "Mean number of request-response turns per conversation. Pass a comma-separated list (e.g. --conversation-turn-mean 1,3,8) to sweep over multiple turn-mean values; the list becomes a sweep on datasets.main.turns.mean",
        ),
        absence = derived(lower_cli_datasets),
        path = "turns.mean",
    )]
    session_turns_mean: f64;

    #[option(
        env(var = "AIPERF_DATASET__TURNS__STDDEV", type_hint = "f64 (finite)", apply = crate::resolve::options::config::env::apply_dataset_turns_stddev),
        cli(
            long = "session-turns-stddev",
            selector = only,
            heading = "Input",
            order = 48,
            visible_aliases = ["conversation-turn-stddev"],
            help = "Standard deviation for number of turns per conversation",
        ),
        absence = derived(lower_cli_datasets),
        path = "turns.stddev",
    )]
    session_turns_stddev: f64;

    #[option(
        cli(
            long = "session-turn-delay-mean",
            selector = only,
            heading = "Input",
            order = 49,
            visible_aliases = ["conversation-turn-delay-mean"],
            help = "Mean delay in milliseconds between consecutive turns within a multi-turn conversation",
        ),
        absence = derived(lower_cli_datasets),
        path = "turn_delay_ms",
    )]
    session_turn_delay_mean: f64;

    #[option(
        cli(
            long = "session-turn-delay-stddev",
            selector = only,
            heading = "Input",
            order = 50,
            visible_aliases = ["conversation-turn-delay-stddev"],
            help = "Standard deviation for turn delays in milliseconds",
        ),
        absence = derived(lower_cli_datasets),
        path = "turn_delay_ms",
    )]
    session_turn_delay_stddev: f64;

    #[option(
        cli(
            long = "session-delay-ratio",
            selector = only,
            heading = "Input",
            order = 51,
            visible_aliases = ["conversation-turn-delay-ratio"],
            help = "Multiplier for scaling all turn delays within conversations",
        ),
        absence = derived(lower_cli_datasets),
        path = "turn_delay_ratio",
    )]
    session_delay_ratio: f64;

    #[option(
        cli(
            long = "sequence-distribution",
            selector = only,
            heading = "Input",
            order = 52,
            visible_aliases = ["seq-dist"],
            help = "Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.sequence_distribution",
        wire = "prompts.sequence_distribution",
    )]
    sequence_distribution: String;

    #[option(
        cli(
            long = "context-mode",
            selector = only,
            heading = "Input",
            order = 53,
            ident = context_mode,
            help = "Context construction mode for replayed turns: deltas_without_responses, deltas_with_responses, message_array_with_responses, or message_array_without_responses",
        ),
        absence = derived(lower_cli_datasets),
        path = "context_mode",
        wire = "context_mode",
    )]
    cli_context_mode: String;

    #[option(
        cli(
            long = "input-file",
            selector = only,
            heading = "Input",
            order = 54,
            help = "Path to file or directory containing benchmark dataset, or a remote reference: hf://[datasets/]<org>/<repo>[@<rev>][/<path>], an https:// / http:// URL, or an s3://<bucket>/<key>[?versionId=<id>] reference downloaded into a local cache before the run",
        ),
        absence = derived(lower_cli_datasets),
        path = "path",
        wire = "path",
    )]
    input_file: PathBuf;

    #[option(
        cli(
            long = "public-dataset",
            selector = only,
            heading = "Input",
            order = 55,
            help = "Pre-configured public dataset to download and use for benchmarking (e.g., `sharegpt`); a bare run on a streaming catalog key loads at most the implied profiling request count (10 at the default concurrency), so set an explicit corpus bound (docs/benchmark-datasets.md)",
        ),
        absence = derived(lower_cli_datasets),
        path = "dataset",
        wire = "dataset",
    )]
    public_dataset: String;

    #[option(
        cli(
            long = "hf-dataset",
            selector = only,
            heading = "Input",
            order = 56,
            help = "Hugging Face dataset repository ID to load directly, bypassing the public dataset catalog",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.dataset",
        wire = ["dataset", "source.type", "source.dataset"],
    )]
    hf_dataset: String;

    #[option(
        cli(
            long = "hf-subset",
            ident = hf_dataset_subset,
            selector = only,
            heading = "Input",
            order = 57,
            help = "Hugging Face dataset subset/config name to override the default (for example 'sharegpt4o')",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.subset",
        wire = "source.subset",
    )]
    hf_dataset_subset: String;

    #[option(
        cli(
            long = "hf-split",
            ident = hf_dataset_split,
            selector = only,
            heading = "Input",
            order = 58,
            help = "Hugging Face dataset split to load (for example `train`)",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.split",
        wire = "source.split",
    )]
    hf_dataset_split: String;

    #[option(
        cli(
            long = "hf-revision",
            ident = hf_dataset_revision,
            selector = only,
            heading = "Input",
            order = 59,
            help = "Hugging Face dataset revision: a branch, tag, or commit hash",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.revision",
        wire = "source.revision",
    )]
    hf_dataset_revision: String;

    #[option(
        cli(
            long = "hf-text-column",
            selector = only,
            heading = "Input",
            order = 60,
            help = "Name of the input text column in the Hugging Face dataset",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.text_column",
        wire = ["options.text_column", "options.prompt_column", "options.conversation_column"],
    )]
    hf_text_column: String;

    #[option(
        cli(
            long = "hf-output-column",
            selector = only,
            heading = "Input",
            order = 61,
            help = "Name of the output (response) column in the Hugging Face dataset",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.output_column",
        wire = "options.output_column",
    )]
    hf_output_column: String;

    #[option(
        cli(
            long = "hf-output-len",
            selector = only,
            heading = "Input",
            order = 62,
            help = "Synthetic output length for generated responses; only supported by --hf-format hf",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.output_len",
        wire = "options.output_len",
    )]
    hf_output_len: usize;

    #[option(
        cli(
            long = "hf-format",
            ident = hf_dataset_format,
            selector = only,
            heading = "Input",
            order = 63,
            help = "Hugging Face dataset row format: hf, hf_conversation, or hf_instruction_response [default: hf]",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.format",
    )]
    hf_dataset_format: String;

    #[option(
        cli(
            long = "dataset-filter",
            selector = only,
            heading = "Input",
            order = 65,
            shape = repeated,
            help = "Dataset-specific filter in key=value form; repeat for multiple filters; requires a public dataset whose loader declares filter support (h_cua_perf, exgentic, exgentic_v2, mooncake_hf), the generic --hf-dataset source, or a file dataset (--input-file), where keys pass through as loader options",
        ),
        absence = derived(lower_cli_datasets),
        path = "filters",
        wire = "options.filters",
    )]
    dataset_filter: Vec<String>;

    #[option(
        cli(
            long = "custom-dataset-type",
            selector = only,
            heading = "Input",
            order = 66,
            help = "Format specification for custom dataset provided via `--input-file`",
        ),
        absence = derived(lower_cli_datasets),
        path = "format",
        wire = "format",
    )]
    custom_dataset_type: String;

    #[option(
        cli(
            long = "graph-format",
            selector = only,
            heading = "Input",
            order = 67,
            conflicts_with = "custom_dataset_type",
            help = "Graph input format for `--input-file`; accepts any built-in graph format",
        ),
        absence = derived(lower_cli_datasets),
        path = "format",
        wire = "format",
    )]
    graph_format: String;

    #[option(
        cli(
            long = "graph-recording-source",
            selector = only,
            heading = "Input",
            order = 68,
            help = "Recorded-agent source decoder (the producer format of the recording)",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.source_format",
    )]
    graph_recording_source: String;

    #[option(
        cli(
            long = "graph-include-subagents",
            selector = only,
            heading = "Input",
            order = 69,
            shape = optional_value,
            help = "Whether direct subagent sessions participate in replay",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.include_subagents",
    )]
    graph_include_subagents: bool;

    #[option(
        cli(
            long = "graph-replay-root",
            selector = only,
            heading = "Input",
            order = 70,
            help = "Root directory for manifest-relative recordings and task assets",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.replay_root",
    )]
    graph_replay_root: PathBuf;

    #[option(
        cli(
            long = "graph-execute-tools",
            selector = only,
            heading = "Input",
            order = 71,
            shape = switch,
            help = "Execute recorded tool commands rather than retaining recorded gaps",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.execute_tools",
    )]
    graph_execute_tools: bool;

    #[option(
        cli(
            long = "graph-tool-image",
            selector = only,
            heading = "Input",
            order = 73,
            help = "Fallback image for a low-level tool recipe without an adapter image",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.tool_image",
    )]
    graph_tool_image: String;

    #[option(
        cli(
            long = "graph-pinch-image",
            selector = only,
            heading = "Input",
            order = 75,
            help = "PinchBench environment image",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.pinch_image",
    )]
    graph_pinch_image: String;

    #[option(
        cli(
            long = "graph-tool-command-timeout",
            selector = only,
            heading = "Input",
            order = 76,
            help = "Per-command deadline in seconds",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.command_timeout_seconds",
    )]
    graph_tool_command_timeout: f64;

    #[option(
        cli(
            long = "graph-tool-container-stop-timeout",
            selector = only,
            heading = "Input",
            order = 77,
            help = "Container stop/removal deadline in seconds",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.container_stop_timeout_seconds",
    )]
    graph_tool_container_stop_timeout: f64;

    #[option(
        cli(
            long = "graph-tool-session-close-grace",
            selector = only,
            heading = "Input",
            order = 78,
            help = "Session-shell graceful shutdown deadline in seconds",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.session_close_grace_seconds",
    )]
    graph_tool_session_close_grace: f64;

    #[option(
        cli(
            long = "graph-emit-warmup",
            selector = only,
            heading = "Input",
            order = 81,
            shape = switch,
            help = "Emit one excluded warmup plan before each trace",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.emit_warmup",
    )]
    graph_emit_warmup: bool;

    #[option(
        cli(
            long = "graph-resume",
            selector = only,
            heading = "Input",
            order = 82,
            shape = switch,
            help = "Resume an interrupted manifest run",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.resume",
    )]
    graph_resume: bool;

    #[option(
        cli(
            long = "graph-playback-output",
            selector = only,
            heading = "Input",
            order = 84,
            help = "Opt-in Playback Bundle v1 output directory for recorded-agent replay; one execution subdirectory is written per completed replay trace this invocation actually dispatches",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.playback_output",
    )]
    graph_playback_output: PathBuf;

    #[option(
        cli(
            long = "graph-atif-aggregated-steps",
            selector = only,
            heading = "Input",
            order = 85,
            help = "Policy for Harbor ATIF steps with `llm_call_count > 1`: `refuse` (default) refuses the whole trajectory; `reconstruct` lowers each aggregated step to one reconstructed call labeled `aggregated_step` (lossy; never counts toward the acceptance bar). Only valid with `--graph-recording-source harbor_atif`",
        ),
        absence = derived(lower_cli_datasets),
        path = "graph.atif_aggregated_steps",
    )]
    graph_atif_aggregated_steps: String;

    #[option(
        cli(
            long = "agent-harness-headers",
            selector = only,
            heading = "Input",
            order = 117,
            value_parser = ["none", "claude-code", "codex"],
            help = "Harness header dialect a generated_agent run stamps on every request: `none` (default), `claude-code` or `codex`",
        ),
        absence = derived(lower_cli_datasets),
        path = "harness_headers",
        wire = "options.harness_headers",
    )]
    agent_harness_headers: String;

    #[option(
        cli(
            long = "dynamo-session-final",
            selector = only,
            heading = "Input",
            order = 118,
            shape = switch,
            help = "Mark the last request of each generated_agent session so Dynamo can release its session state",
        ),
        absence = derived(lower_cli_datasets),
        path = "dynamo_session_final",
        wire = "options.dynamo_session_final",
    )]
    dynamo_session_final: bool;

    #[option(
        cli(
            long = "agent-arrival-rate-scale",
            selector = only,
            heading = "Input",
            order = 119,
            help = "Multiplier applied to a generated_agent arrival schedule's rates; refused for a streams profile",
        ),
        absence = derived(lower_cli_datasets),
        path = "arrival_rate_scale",
        wire = "options.arrival_rate_scale",
        validate = validate_arrival_rate_scale,
    )]
    agent_arrival_rate_scale: f64;

    #[option(
        cli(
            long = "plan-fidelity-gate",
            selector = only,
            heading = "Input",
            order = 120,
            shape = switch,
            help = "Fail a generated_agent run (exit 1) unless every planned request succeeded with completion usage equal to its planned output budget and every planned abort aborted",
        ),
        absence = derived(lower_cli_datasets),
        path = "plan_fidelity_gate",
        wire = "options.plan_fidelity_gate",
    )]
    plan_fidelity_gate: bool;

    #[option(
        cli(
            long = "agent-salt",
            selector = only,
            heading = "Input",
            order = 121,
            help = "Salt for a generated_agent run's block labels past the shared prefix: `run` (default) derives it from the run's execution nonce, `none` sends unsalted labels, and `fixed:<u64>` (ASCII decimal digits) replays a recorded salt so two runs send identical token content",
        ),
        absence = derived(lower_cli_datasets),
        path = "salt",
        wire = "options.salt",
        validate = validate_agent_salt,
    )]
    agent_salt: String;

    #[option(
        cli(
            long = "agent-execution-nonce",
            selector = only,
            heading = "Input",
            order = 122,
            help = "Execution nonce (a UUID) for a generated_agent run, replaying an earlier run's identity: its harness wire session IDs and, with the default `run` salt, its block-label salt. The plan-context artifact labels the run as a replayed identity. Omit it and every run mints a fresh nonce",
        ),
        absence = derived(lower_cli_datasets),
        path = "execution_nonce",
        wire = "options.execution_nonce",
        validate = validate_agent_execution_nonce,
    )]
    agent_execution_nonce: String;

    #[option(
        cli(
            long = "system-prompt-file",
            selector = only,
            heading = "Input",
            order = 87,
            help = "Path to a file whose contents are used as the system prompt",
        ),
        yaml(canonical = "system_prompt_file"),
        absence = derived(lower_cli_datasets),
        wire = "system_prompt",
    )]
    system_prompt_file: PathBuf;

    #[option(
        cli(
            long = "dataset-sampling-strategy",
            selector = only,
            heading = "Input",
            order = 88,
            help = "Strategy for selecting dataset entries during benchmarking: sequential, shuffle, or random",
        ),
        absence = derived(lower_cli_datasets),
        path = "sampling",
        wire = "sampling",
    )]
    dataset_sampling_strategy: String;

    #[option(
        cli(
            long = "isl-block-size",
            selector = only,
            heading = "Input",
            order = 89,
            visible_aliases = ["prompt-input-tokens-block-size", "synthetic-input-tokens-block-size"],
            range = 1..,
            help = "Token block size for hash-based prompt synthesis when dataset entries carry hash_ids",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.block_size",
        wire = ["prompts.block_size", "options.block_size"],
    )]
    isl_block_size: u32;

    #[option(
        cli(
            long = "use-think-time-only",
            selector = only,
            heading = "Input",
            order = 91,
            shape = switch,
            help = "For weka_trace and tracelab inputs, schedule turns using only the recorded per-request think_time instead of the full inter-arrival delta. For dynamo_trace/aiperf_trace recorded replay, true is reported as ineffective and recorded timing is preserved. Under a fixed schedule the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace and tracelab it therefore suppresses fixed-schedule auto-promotion, and an explicit --fixed-schedule wins and the flag is ignored.",
        ),
        absence = derived(lower_cli_datasets),
    )]
    use_think_time_only: bool;

    #[option(
        cli(
            long = "synthesis-speedup-ratio",
            selector = only,
            heading = "Input",
            order = 92,
            help = "Multiplier for timestamp scaling in synthesized traces",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.speedup_ratio",
    )]
    synthesis_speedup_ratio: f64;

    #[option(
        cli(
            long = "synthesis-prefix-len-multiplier",
            selector = only,
            heading = "Input",
            order = 93,
            help = "Multiplier for core prefix branch lengths in radix tree",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.prefix_len_multiplier",
    )]
    synthesis_prefix_len_multiplier: f64;

    #[option(
        cli(
            long = "synthesis-prefix-root-multiplier",
            selector = only,
            heading = "Input",
            order = 94,
            help = "Number of independent radix trees to distribute traces across",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.prefix_root_multiplier",
    )]
    synthesis_prefix_root_multiplier: u64;

    #[option(
        cli(
            long = "synthesis-prompt-len-multiplier",
            selector = only,
            heading = "Input",
            order = 95,
            help = "Multiplier for leaf path (unique prompt) lengths",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.prompt_len_multiplier",
    )]
    synthesis_prompt_len_multiplier: f64;

    #[option(
        cli(
            long = "synthesis-output-len-multiplier",
            selector = only,
            heading = "Input",
            order = 96,
            help = "Multiplier for output lengths in synthesized traces",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.output_len_multiplier",
    )]
    synthesis_output_len_multiplier: f64;

    #[option(
        cli(
            long = "synthesis-max-isl",
            selector = only,
            heading = "Input",
            order = 97,
            help = "Maximum input sequence length for filtering",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.max_isl",
    )]
    synthesis_max_isl: u64;

    #[option(
        cli(
            long = "synthesis-max-osl",
            selector = only,
            heading = "Input",
            order = 98,
            help = "Maximum output sequence length for filtering. For recorded graph replay, output capping applies only to weka_trace/tracelab; dynamo_trace/aiperf_trace preserve recorded output budgets and report this control as ineffective.",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.max_osl",
    )]
    synthesis_max_osl: u32;

    #[option(
        cli(
            long = "trace-idle-gap-cap-seconds",
            selector = only,
            heading = "Input",
            order = 99,
            help = "Hard ceiling (seconds) for idle gaps within each individual trace",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.idle_gap_cap_seconds",
    )]
    trace_idle_gap_cap_seconds: f64;

    #[option(
        cli(
            long = "max-context-length",
            selector = only,
            heading = "Input",
            order = 100,
            help = "Maximum context length in tokens for trace synthesis and replay",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.max_context_length",
    )]
    max_context_length: u64;

    #[option(
        cli(
            long = "allow-dataset-wrap",
            selector = only,
            heading = "Input",
            order = 112,
            shape = optional_value,
            negation = "no-allow-dataset-wrap",
            help = "Allow weka/agentic replay and authored dag_jsonl/conditional_graph inputs to wrap (reuse distinct eligible traces across concurrency lanes) when concurrency exceeds the loaded pool; recorded replay defaults to false, authored graphs to true",
        ),
        absence = derived(lower_cli_datasets),
        path = "synthesis.allow_dataset_wrap",
    )]
    allow_dataset_wrap: bool;

    #[option(
        cli(
            long = "cache-bust",
            selector = only,
            heading = "Input",
            order = 113,
            ident = cache_bust,
            help = "Strategy for defeating prefix-cache reuse between requests: none, system_prefix, system_suffix, first_turn_prefix, first_turn_suffix, warmup_isolation_system, or warmup_isolation_first_turn",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.cache_bust",
        wire = ["prompts.cache_bust", "cache_bust"],
    )]
    cli_cache_bust: String;

    #[option(
        cli(
            long = "cache-bust-media-uuids",
            selector = only,
            heading = "Input",
            order = 114,
            shape = switch,
            ident = cache_bust_media_uuids,
            help = "Append the trajectory's RID digest to every media uuid; requires a RID --cache-bust target and --endpoint-type chat",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.cache_bust.media_uuids",
        wire = ["prompts.cache_bust.media_uuids", "cache_bust.media_uuids"],
    )]
    cli_cache_bust_media_uuids: bool;

    #[option(
        cli(
            long = "prefix-reuse-fraction",
            selector = only,
            heading = "Input",
            order = 114,
            help = "Fraction of synthetic prompts that reuse a shared leading prefix (0-1)",
        ),
        validate = validate_prefix_reuse_fraction,
        absence = derived(lower_cli_datasets),
        path = "prompts.prefix_reuse_fraction",
    )]
    prefix_reuse_fraction: f64;

    #[option(
        cli(
            long = "prefix-reuse-ratio",
            selector = only,
            heading = "Input",
            order = 115,
            help = "Shared-prefix fraction of each reusing prompt's length (0-1)",
        ),
        validate = validate_prefix_reuse_ratio,
        absence = derived(lower_cli_datasets),
        path = "prompts.prefix_reuse_ratio",
    )]
    prefix_reuse_ratio: f64;

    #[option(
        cli(
            long = "audio-batch-size",
            selector = only,
            ident = audio_batch_size,
            heading = "Input",
            order = 9,
            visible_aliases = ["batch-size-audio"],
            help = "The number of audio inputs to include in each request",
        ),
        absence = derived(lower_cli_datasets),
        path = "audio.batch_size",
    )]
    cli_audio_batch_size: u32;

    #[option(
        cli(
            long = "hf-weka-dataset",
            selector = only,
            ident = hf_weka_dataset,
            heading = "Input",
            order = 64,
            help = "Hugging Face dataset repo for the generic Weka loader (for example semianalysisai/cc-traces-weka-formatted); requires --public-dataset weka_hf",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.dataset",
        wire = ["dataset", "source.type", "source.dataset"],
    )]
    cli_hf_weka_dataset: String;

    #[option(
        cli(
            long = "hf-mooncake-dataset",
            selector = only,
            ident = hf_mooncake_dataset,
            heading = "Input",
            order = 80,
            help = "Hugging Face dataset repo for the generic Mooncake trajectory loader (for example org/trajectory-dataset); auto-selects --public-dataset mooncake_hf",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.dataset",
        wire = ["dataset", "source.type", "source.dataset"],
    )]
    cli_hf_mooncake_dataset: String;

    #[option(
        cli(
            long = "hf-mooncake-split",
            selector = only,
            ident = hf_mooncake_split,
            heading = "Input",
            order = 106,
            help = "Hugging Face split for mooncake_hf (for example train or test) [default: test]",
        ),
        absence = derived(lower_cli_datasets),
        path = "source.split",
        wire = "source.split",
    )]
    cli_hf_mooncake_split: String;

    #[option(
        cli(
            long = "mooncake-trace-to-hf-mapping",
            selector = only,
            ident = mooncake_trace_to_hf_mapping,
            heading = "Input",
            order = 110,
            shape = repeated,
            help = "Mooncake target field to dotted source column path for mooncake_hf (target=source); targets are session_id, messages, tools, output_length, extra, or extra.PARAMETER",
        ),
        absence = derived(lower_cli_datasets),
        path = "mooncake_trace_to_hf_mapping",
        wire = "options.mooncake_trace_to_hf_mapping",
    )]
    cli_mooncake_trace_to_hf_mapping: Vec<String>;

    #[option(
        cli(
            long = "image-batch-size",
            selector = only,
            ident = image_batch_size,
            heading = "Input",
            order = 35,
            visible_aliases = ["batch-size-image"],
            help = "Number of images to include in each multimodal request",
        ),
        absence = derived(lower_cli_datasets),
        path = "images.batch_size",
    )]
    cli_image_batch_size: u32;

    #[option(
        cli(
            long = "prompt-batch-size",
            selector = only,
            ident = prompt_batch_size,
            heading = "Input",
            order = 39,
            visible_aliases = ["batch-size-text", "batch-size"],
            short = 'b',
            help = "Number of text inputs to include in each request for batch processing endpoints",
        ),
        absence = derived(lower_cli_datasets),
        path = "prompts.batch_size",
    )]
    cli_prompt_batch_size: u32;

    #[option(
        cli(
            long = "video-batch-size",
            selector = only,
            ident = video_batch_size,
            heading = "Input",
            order = 29,
            visible_aliases = ["batch-size-video"],
            help = "Number of video files to include in each multimodal request",
        ),
        absence = derived(lower_cli_datasets),
        path = "video.batch_size",
    )]
    cli_video_batch_size: u32;
}

/// Config-v2 authoring shape of `cache_bust`: the wire `CacheBust` is a
/// strict DTO; authoring accepts a missing `target` (the `none` default).
/// An explicit `target: null` stays a decode error, exactly as the wire
/// enum's direct decode.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigCacheBust {
    #[serde(
        default,
        deserialize_with = "aiperf_core::config::model::normalized_enum::deserialize_lax_enum_required"
    )]
    target: aiperf_core::config::model::dataset::CacheBustTarget,
    #[serde(default, alias = "mediaUuids")]
    media_uuids: bool,
}

/// Decode an authored `cache_bust` section into the wire type, filling the
/// authoring default.
fn decode_cache_bust<'de, D>(
    deserializer: D,
) -> Result<Option<aiperf_core::config::model::dataset::CacheBust>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(
        Option::<ConfigCacheBust>::deserialize(deserializer)?.map(|cache_bust| {
            aiperf_core::config::model::dataset::CacheBust {
                target: cache_bust.target,
                media_uuids: cache_bust.media_uuids,
            }
        }),
    )
}

/// A non-`Option` item field decodes through this so an explicit `null`
/// stays a decode error, exactly as the plain field it replaces; omission
/// stays absent.
fn deserialize_present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Dataset item values are validated in one ordered pass by
/// [`lower_dataset_item`], whose first-error order is the contract.
fn accept_dataset_value<T>(_: &T) -> Result<()> {
    Ok(())
}

/// The `pack` projection of a dataset multi-value list flag: the typed dataset
/// item carries the first authored value as its scalar placeholder, exactly
/// like the phase list flags. A genuine multi-value list is lifted into static
/// sweep coordinates by `build_static_coordinates` (CLI-only) or the
/// `sweep.parameters` merge (`--config`); the placeholder only has to keep the
/// base document valid.
#[expect(
    clippy::expect_used,
    reason = "invariant: list-flag producers (clap, generator rewrites) never author an empty vector"
)]
fn first_value<T: Copy>(values: Vec<T>) -> T {
    *values
        .first()
        .expect("list-flag producers (clap, generator rewrites) never author an empty vector")
}

/// The packed first value of a dataset multi-value list flag, as the typed
/// dataset item sees it.
fn packed_first(values: Option<&Vec<f64>>) -> Option<f64> {
    values.and_then(|values| values.first().copied())
}

/// Per-option domain of the trace session sample ratio, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_trace_session_sample_ratio(value: &f64) -> Result<()> {
    ensure!(
        *value > 0.0 && *value <= 1.0,
        "--trace-session-sample-ratio must be in (0, 1]"
    );
    Ok(())
}

/// Per-option domain of the per-turn replay delay clamp, shared by
/// declaration validation and the ordered validation pass. The `Some(..)`
/// wrapper keeps the ordered pass's verbatim CLI message, which formats the
/// authored fragment field as its `Option`.
pub fn validate_inter_turn_delay_cap_seconds(value: &f64) -> Result<()> {
    ensure!(
        value.is_finite() && *value >= 0.0,
        "--inter-turn-delay-cap-seconds (inter_turn_delay_cap_seconds) value Some({value:?}) is outside the finite non-negative range [0, f64::MAX]"
    );
    Ok(())
}

/// Per-option domain of the cross-session idle-gap clamp, shared by
/// declaration validation and the ordered validation pass. The finite
/// conjunct closes the `> 0.0` acceptance of `+inf` (the wire requires
/// finite numbers at serialization).
pub fn validate_max_idle_gap_cap_seconds(value: &f64) -> Result<()> {
    ensure!(
        value.is_finite() && *value > 0.0,
        "--max-idle-gap-cap-seconds must be finite and positive"
    );
    Ok(())
}

/// Per-option domain of the trace replay speedup, shared by declaration
/// validation and the ordered validation pass. The finite conjunct closes
/// the `> 0.0` acceptance of `+inf`.
pub fn validate_replay_speedup(value: &f64) -> Result<()> {
    ensure!(
        value.is_finite() && *value > 0.0,
        "--replay-speedup must be finite and positive"
    );
    Ok(())
}

/// Per-option domain of the generated_agent arrival-rate scale, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_arrival_rate_scale(value: &f64) -> Result<()> {
    ensure!(
        value.is_finite() && *value > 0.0,
        "--agent-arrival-rate-scale must be finite and positive"
    );
    Ok(())
}

/// Per-option domain of the generated_agent salt, shared by declaration
/// validation and the ordered validation pass. The grammar is the adapter's
/// own ([`SaltMode::parse`]), so a salt this accepts is never refused when the
/// run loads.
pub fn validate_agent_salt(value: &str) -> Result<()> {
    SaltMode::parse(Some(value)).map_err(|error| anyhow!("--agent-salt: {error}"))?;
    Ok(())
}

/// Per-option domain of the generated_agent execution nonce, shared by
/// declaration validation and the ordered validation pass. The parse is the
/// adapter's own ([`parse_execution_nonce`]), so a malformed nonce is refused
/// before the run starts rather than when the engine loads the dataset.
pub fn validate_agent_execution_nonce(value: &str) -> Result<()> {
    parse_execution_nonce(value).map_err(|error| anyhow!("--agent-execution-nonce: {error}"))?;
    Ok(())
}

/// Per-option domain of the synthetic audio sample-rate list, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_audio_sample_rates(values: &[f64]) -> Result<()> {
    ensure!(
        !values.is_empty() && values.iter().all(|value| value.is_finite() && *value > 0.0),
        "--audio-sample-rates must contain finite positive values"
    );
    Ok(())
}

/// Per-option domain of the synthetic audio bit-depth list, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_audio_depths(values: &[u32]) -> Result<()> {
    ensure!(
        !values.is_empty() && values.iter().all(|value| *value > 0),
        "--audio-depths must contain positive values"
    );
    Ok(())
}

/// Per-option domain of the synthetic audio channel count, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_audio_num_channels(value: &u32) -> Result<()> {
    ensure!(
        (1..=2).contains(value),
        "--audio-num-channels must be 1 or 2"
    );
    Ok(())
}

/// CLI ordered-pass domain of the embedded video audio-track channel count.
/// `0` disables the track, so the accepted domain is `[0, 2]` (the oracle's
/// `VideoAudioConfig.channels: ge=0, le=2`). Config-v2 admission enforces this
/// independently; this CLI-only declaration has no YAML/env validation hook.
pub fn validate_video_audio_num_channels(value: &u32) -> Result<()> {
    ensure!(
        (0..=2).contains(value),
        "--video-audio-num-channels must be 0, 1, or 2; got {value}"
    );
    Ok(())
}

#[cfg(test)]
mod video_audio_channel_tests {
    #[test]
    fn channel_domain_includes_both_boundaries_and_refuses_the_next_value() {
        for value in [0, 1, 2] {
            super::validate_video_audio_num_channels(&value).expect("valid channel count");
        }
        assert!(super::validate_video_audio_num_channels(&3).is_err());
    }
}

/// Per-option domain of the synthetic prefix-reuse fraction, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_prefix_reuse_fraction(value: &f64) -> Result<()> {
    ensure!(
        (0.0..=1.0).contains(value),
        "--prefix-reuse-fraction must be between 0 and 1"
    );
    Ok(())
}

/// Per-option domain of the synthetic prefix-reuse length ratio, shared by
/// declaration validation and the ordered validation pass.
pub fn validate_prefix_reuse_ratio(value: &f64) -> Result<()> {
    ensure!(
        (0.0..=1.0).contains(value),
        "--prefix-reuse-ratio must be between 0 and 1"
    );
    Ok(())
}

#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum ConfigPublicDatasetSource {
    HuggingFace {
        dataset: String,
        #[serde(default)]
        subset: String,
        #[serde(default)]
        split: String,
        #[serde(default)]
        revision: Option<String>,
        #[serde(default, alias = "layout")]
        format: Option<String>,
        #[serde(default, alias = "textColumn")]
        text_column: Option<String>,
        #[serde(default, alias = "outputColumn")]
        output_column: Option<String>,
        #[serde(default, alias = "outputLen")]
        output_len: Option<usize>,
    },
}

pub(crate) struct ConfigPublicDatasetSourceParts {
    pub(crate) identity: String,
    pub(crate) source: Value,
    pub(crate) format: Option<String>,
    pub(crate) text_column: Option<String>,
    pub(crate) output_column: Option<String>,
    pub(crate) output_len: Option<usize>,
}

impl ConfigPublicDatasetSource {
    pub(crate) fn into_parts(self) -> Result<ConfigPublicDatasetSourceParts> {
        match self {
            Self::HuggingFace {
                dataset,
                subset,
                split,
                revision,
                format,
                text_column,
                output_column,
                output_len,
            } => {
                ensure!(
                    !dataset.trim().is_empty(),
                    "Hugging Face source dataset must not be empty"
                );
                ensure!(
                    revision.is_none() || (!subset.is_empty() && !split.is_empty()),
                    "Hugging Face source revision requires explicit subset and split"
                );
                ensure!(
                    revision
                        .as_ref()
                        .is_none_or(|value| !value.trim().is_empty()),
                    "Hugging Face source revision must not be empty"
                );
                let mut source = serde_json::json!({
                    "type": "hugging_face",
                    "dataset": dataset,
                    "subset": subset,
                    "split": split,
                });
                if let Some(revision) = revision {
                    source
                        .as_object_mut()
                        .context("Hugging Face source must be a mapping")?
                        .insert("revision".to_owned(), Value::String(revision));
                }
                Ok(ConfigPublicDatasetSourceParts {
                    identity: source["dataset"]
                        .as_str()
                        .context("Hugging Face source dataset must be a string")?
                        .to_owned(),
                    source,
                    format,
                    text_column,
                    output_column,
                    output_len,
                })
            }
        }
    }
}

pub(crate) fn merge_config_public_source_option(
    options: &mut serde_json::Map<String, Value>,
    key: &str,
    value: Option<Value>,
) -> Result<()> {
    let Some(value) = value else {
        return Ok(());
    };
    ensure!(
        !options.contains_key(key),
        "generic public source option {key:?} is authored twice"
    );
    options.insert(key.to_owned(), value);
    Ok(())
}

pub(crate) fn lower_config_public_source_options(
    format: &str,
    parts: &ConfigPublicDatasetSourceParts,
    options: &mut serde_json::Map<String, Value>,
) -> Result<()> {
    const KNOWN_HF_FORMATS: &[&str] = &["hf", "hf_conversation", "hf_instruction_response"];
    ensure!(
        KNOWN_HF_FORMATS.contains(&format),
        "generic Hugging Face format must be one of {KNOWN_HF_FORMATS:?}"
    );
    let text_key = match format {
        "hf_instruction_response" => "prompt_column",
        "hf_conversation" => "conversation_column",
        _ => "text_column",
    };
    merge_config_public_source_option(
        options,
        text_key,
        parts.text_column.clone().map(Value::String),
    )?;
    ensure!(
        format == "hf" || (parts.output_column.is_none() && parts.output_len.is_none()),
        "generic Hugging Face outputColumn/outputLen are only valid with format hf"
    );
    merge_config_public_source_option(
        options,
        "output_column",
        parts.output_column.clone().map(Value::String),
    )?;
    merge_config_public_source_option(options, "output_len", parts.output_len.map(Value::from))?;
    Ok(())
}

/// Config-v2 `prefixPrompts`/`prefix_prompts` authoring shape: the wire
/// `PrefixPrompts` is snake_case-only (the protocol-v2 shape), while the
/// oracle grammar also spells the members camelCase (the shipped templates
/// author `poolSize`), so the partial accepts both spellings and the
/// lowering maps to the wire type.
#[derive(Clone, Debug, Default, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigPrefixPrompts {
    /// Shared system prompt length.
    #[serde(default, alias = "sharedSystemLength")]
    pub(crate) shared_system_length: Option<u32>,
    /// Per-user context prompt length.
    #[serde(default, alias = "userContextLength")]
    pub(crate) user_context_length: Option<u32>,
    /// Pool prefix length.
    #[serde(default)]
    pub(crate) length: Option<u32>,
    /// Prefix pool size.
    #[serde(default, alias = "poolSize")]
    pub(crate) pool_size: Option<u32>,
}

impl ConfigPrefixPrompts {
    fn into_wire(self) -> PrefixPrompts {
        PrefixPrompts {
            shared_system_length: self.shared_system_length,
            user_context_length: self.user_context_length,
            length: self.length,
            pool_size: self.pool_size,
        }
    }
}

/// The canonical spellings of the synthetic-media enums, in the form the run
/// wire's strict enums decode (the oracle's `CaseInsensitiveStrEnum` member
/// values; pinned ai-dynamo/aiperf @ 62510dc2b).
const IMAGE_FORMATS: &[&str] = &["png", "jpeg", "random"];
const IMAGE_SOURCE_SAMPLINGS: &[&str] = &[
    "random-with-replacement",
    "shuffle-cycle",
    "sequential-cycle",
];
const AUDIO_FORMATS: &[&str] = &["wav", "mp3"];
const VIDEO_FORMATS: &[&str] = &["mp4", "webm"];
const VIDEO_SYNTH_TYPES: &[&str] = &["moving_shapes", "grid_clock", "noise"];

/// Resolve an authored media-enum token to its canonical spelling, matching the
/// oracle's `CaseInsensitiveStrEnum` lookup (lowercase, then `-` -> `_`) while
/// storing the member value the run wire's strict enum decodes. A token that
/// names no member is kept verbatim, so the engine's strict decode still reports
/// it (the pre-existing late rejection).
fn canonical_media_enum(value: String, valid: &[&str]) -> String {
    aiperf_core::config::model::normalized_enum::canonical_enum_spelling(&value, valid)
        .unwrap_or(value)
}

/// The oracle's default synthetic image dimension: `FixedDistribution(512)`
/// (pinned ai-dynamo/aiperf @ 62510dc2b). An image subtable that names
/// no dimension keeps this default rather than collapsing to a zero-pixel size,
/// which the engine's `_include_image` gate (`expected_value() > 0`) would turn
/// into a silently disabled modality.
pub(crate) fn default_image_dimension() -> Distribution {
    Distribution {
        mean: Some(512.0),
        stddev: Some(0.0),
        ..Distribution::default()
    }
}

/// The oracle's default synthetic audio clip length: `FixedDistribution(10.0)`
/// seconds (pinned ai-dynamo/aiperf @ 62510dc2b). An audio subtable that names
/// no length keeps this default rather than collapsing to a zero-second clip,
/// which the engine's `_include_audio` gate (`expected_value() > 0`) would turn
/// into a silently disabled modality.
pub(crate) fn default_audio_length() -> Distribution {
    Distribution {
        mean: Some(10.0),
        stddev: Some(0.0),
        ..Distribution::default()
    }
}

/// A batch field that distinguishes an omitted key, explicit null, and an
/// integer. File/random-pool treats the first two as omission; synthetic
/// validation refuses explicit null as the oracle's non-nullable integer.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum MediaBatchSize {
    #[default]
    Missing,
    Null,
    Value(u32),
}

impl<'de> Deserialize<'de> for MediaBatchSize {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(match Option::<u32>::deserialize(deserializer)? {
            Some(value) => Self::Value(value),
            None => Self::Null,
        })
    }
}

impl MediaBatchSize {
    fn into_option(self) -> Option<u32> {
        match self {
            Self::Missing | Self::Null => None,
            Self::Value(value) => Some(value),
        }
    }

    fn ensure_synthetic_not_null(self, modality: &str) -> Result<()> {
        ensure!(
            !matches!(self, Self::Null),
            "synthetic {modality}.batchSize must be a u32, not null"
        );
        Ok(())
    }
}

impl From<Option<u32>> for MediaBatchSize {
    fn from(value: Option<u32>) -> Self {
        match value {
            Some(value) => Self::Value(value),
            None => Self::Missing,
        }
    }
}

/// Partial Config-v2 image settings. The resolved native dataset always owns a
/// complete [`ImageSpec`], while Config-v2 permits the KServe shorthand that
/// specifies only a batch size and dimensions.
#[derive(Clone, Debug, ConfigDecodeKeys, Default, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigImages {
    /// Synthetic validation rejects explicit null; file/random-pool treats it
    /// like omission. Presence is retained until dataset-aware lowering.
    #[serde(default, alias = "batchSize")]
    pub(crate) batch_size: MediaBatchSize,
    #[serde(default)]
    pub(crate) format: Option<String>,
    #[serde(default)]
    pub(crate) height: Option<ConfigDistribution>,
    #[serde(default)]
    pub(crate) width: Option<ConfigDistribution>,
    #[serde(default)]
    pub(crate) source: Option<String>,
    #[serde(default, rename = "sourceSampling", alias = "source_sampling")]
    pub(crate) source_sampling: Option<String>,
}

impl ConfigImages {
    pub(crate) fn into_image_spec(self) -> ImageSpec {
        // The oracle's `ImageConfig` defaults `batch_size` to 0 (disabled) and
        // each dimension to `FixedDistribution(512)` (pinned ai-dynamo/aiperf @
        // 62510dc2b). A positive
        // batch size is the enable switch; an unset dimension keeps the 512 px
        // default; the engine's `_include_image` gate requires a positive
        // expected size.
        let dimension = |value: Option<ConfigDistribution>| {
            value
                .map(ConfigDistribution::into_distribution)
                .unwrap_or_else(default_image_dimension)
        };
        ImageSpec {
            // The oracle's `ImageConfig` defaults `batch_size` to 0 (disabled)
            // and `format` to `jpeg` (pinned ai-dynamo/aiperf @ 62510dc2b). The CLI-only
            // implicit batch of 1 is applied by the flag fill, not here.
            batch_size: self.batch_size.into_option().unwrap_or(0),
            format: self
                .format
                .map(|value| canonical_media_enum(value, IMAGE_FORMATS))
                .unwrap_or_else(|| "jpeg".to_owned()),
            height: dimension(self.height),
            width: dimension(self.width),
            source: self.source.unwrap_or_else(|| "noise".to_owned()),
            source_sampling: self
                .source_sampling
                .map(|value| canonical_media_enum(value, IMAGE_SOURCE_SAMPLINGS))
                .unwrap_or_else(|| "random-with-replacement".to_owned()),
        }
    }

    pub(crate) fn has_non_batch_fields(&self) -> bool {
        self.format.is_some()
            || self.height.is_some()
            || self.width.is_some()
            || self.source.is_some()
            || self.source_sampling.is_some()
    }
}

/// Partial Config-v2 audio settings lowered directly to the canonical synthetic
/// dataset owner.
#[derive(Clone, Debug, ConfigDecodeKeys, Default, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigAudio {
    /// Synthetic validation rejects explicit null; file/random-pool treats it
    /// like omission. Presence is retained until dataset-aware lowering.
    #[serde(default, rename = "batchSize", alias = "batch_size")]
    pub(crate) batch_size: MediaBatchSize,
    #[serde(default)]
    pub(crate) channels: Option<u32>,
    #[serde(default)]
    pub(crate) depths: Option<Vec<u32>>,
    #[serde(default)]
    pub(crate) format: Option<String>,
    #[serde(default)]
    pub(crate) length: Option<ConfigDistribution>,
    #[serde(default, rename = "sampleRates", alias = "sample_rates")]
    pub(crate) sample_rates: Option<Vec<f64>>,
}

impl ConfigAudio {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.depths.as_ref().is_none_or(|values| !values.is_empty()),
            "Config-v2 audio.depths must contain at least one value"
        );
        ensure!(
            self.sample_rates
                .as_ref()
                .is_none_or(|values| !values.is_empty()),
            "Config-v2 audio.sampleRates must contain at least one value"
        );
        Ok(())
    }

    pub(crate) fn into_audio_spec(self) -> AudioSpec {
        // The oracle's `AudioConfig` defaults `batch_size` to 0 (disabled) and
        // `length` to `FixedDistribution(10.0)` seconds (pinned ai-dynamo/aiperf
        // @ 62510dc2b). A positive
        // batch size is the enable switch; an unset length keeps the 10 s
        // default. The previous zero-length default made every length-less
        // audio subtable silently disable audio, because the engine's
        // `_include_audio` gate requires a positive expected duration.
        AudioSpec {
            // The oracle's `AudioConfig` defaults `batch_size` to 0 (disabled)
            // and `format` to `wav` (pinned ai-dynamo/aiperf @ 62510dc2b).
            batch_size: self.batch_size.into_option().unwrap_or(0),
            channels: self.channels.unwrap_or(1),
            depths: self.depths.unwrap_or_else(|| vec![16]),
            format: self
                .format
                .map(|value| canonical_media_enum(value, AUDIO_FORMATS))
                .unwrap_or_else(|| "wav".to_owned()),
            length: self
                .length
                .map_or_else(default_audio_length, ConfigDistribution::into_distribution),
            sample_rates: self.sample_rates.unwrap_or_else(|| vec![16.0]),
        }
    }

    pub(crate) fn has_non_batch_fields(&self) -> bool {
        self.channels.is_some()
            || self.depths.is_some()
            || self.format.is_some()
            || self.length.is_some()
            || self.sample_rates.is_some()
    }
}

#[derive(Clone, Debug, ConfigDecodeKeys, Default, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigVideoAudio {
    #[serde(default)]
    pub(crate) channels: Option<u32>,
    #[serde(default)]
    pub(crate) codec: Option<String>,
    #[serde(default)]
    pub(crate) depth: Option<u32>,
    #[serde(default, alias = "sampleRate")]
    pub(crate) sample_rate: Option<f64>,
}

#[derive(Clone, Debug, ConfigDecodeKeys, Default, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigVideo {
    #[serde(default)]
    pub(crate) audio: Option<ConfigVideoAudio>,
    /// Synthetic validation rejects explicit null; file/random-pool treats it
    /// like omission. Presence is retained until dataset-aware lowering.
    #[serde(default, alias = "batchSize")]
    pub(crate) batch_size: MediaBatchSize,
    #[serde(default)]
    pub(crate) codec: Option<String>,
    #[serde(default)]
    pub(crate) duration: Option<f64>,
    #[serde(default)]
    pub(crate) format: Option<String>,
    #[serde(default)]
    pub(crate) fps: Option<u32>,
    #[serde(default, alias = "synthType")]
    pub(crate) synth_type: Option<String>,
    #[serde(default)]
    pub(crate) width: Option<u32>,
    #[serde(default)]
    pub(crate) height: Option<u32>,
}

impl ConfigVideo {
    pub(crate) fn into_video_spec(self) -> VideoSpec {
        let audio = self.audio.unwrap_or_default();
        VideoSpec {
            audio: VideoAudio {
                channels: audio.channels.unwrap_or(0),
                codec: audio.codec,
                depth: audio.depth.unwrap_or(16),
                sample_rate: audio.sample_rate.unwrap_or(44.1),
            },
            batch_size: self.batch_size.into_option().unwrap_or(0),
            codec: self.codec.unwrap_or_else(|| "libvpx-vp9".to_owned()),
            // The oracle's `VideoConfig` defaults `batch_size` to 0 (disabled),
            // `duration` to 1.0 s, `format` to `webm`, and `synth_type` to
            // `moving_shapes` (pinned ai-dynamo/aiperf @ 62510dc2b).
            duration: self.duration.unwrap_or(1.0),
            format: self
                .format
                .map(|value| canonical_media_enum(value, VIDEO_FORMATS))
                .unwrap_or_else(|| "webm".to_owned()),
            fps: self.fps.unwrap_or(4),
            synth_type: self
                .synth_type
                .map(|value| canonical_media_enum(value, VIDEO_SYNTH_TYPES))
                .unwrap_or_else(|| "moving_shapes".to_owned()),
            width: self.width,
            height: self.height,
        }
    }

    pub(crate) fn has_non_batch_fields(&self) -> bool {
        self.audio.is_some()
            || self.codec.is_some()
            || self.duration.is_some()
            || self.format.is_some()
            || self.fps.is_some()
            || self.synth_type.is_some()
            || self.width.is_some()
            || self.height.is_some()
    }
}

/// Authoring decode of `graph.sourceFormat`: the wire
/// `RecordedAgentSourceFormat` is a strict single-spelling DTO; authoring
/// additionally accepts kebab-case spellings. The shim mirrors the
/// wire variants one-for-one (a new wire variant fails this `From`, keeping
/// the map honest); an unknown spelling errors with the wire enum's own
/// snake_case variant list.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ConfigRecordedAgentSourceFormat {
    /// Preserve existing recording detection and sniff a single JSONL input.
    Auto,
    /// Require the Mini-SWE-Agent recording or replay-manifest contract.
    #[serde(alias = "mini-swe-agent")]
    MiniSweAgent,
    /// Require a Codex CLI session export.
    Codex,
    /// Require a Claude Code session export.
    #[serde(alias = "claude-code")]
    ClaudeCode,
    /// Require a Harbor ATIF v1.7 or v1.8 trajectory.
    #[serde(alias = "harbor-atif")]
    HarborAtif,
    /// Require a Hermès v2026.5.16 request-replay source.
    Hermes,
    /// Require an EXO Hermès sanity-check conversion manifest.
    ExoHermesSanityChecks,
    /// Require a native `aiperf.trajectory/1` trial directory.
    #[serde(alias = "aiperf-trajectory")]
    AiperfTrajectory,
    /// Require an eval run directory admitted by `aiperf_eval::runs::replay::`
    /// binding, driven by `aiperf eval replay` with its binding descriptor.
    #[serde(alias = "eval-run")]
    EvalRun,
}

impl From<ConfigRecordedAgentSourceFormat> for RecordedAgentSourceFormat {
    fn from(value: ConfigRecordedAgentSourceFormat) -> Self {
        match value {
            ConfigRecordedAgentSourceFormat::Auto => Self::Auto,
            ConfigRecordedAgentSourceFormat::MiniSweAgent => Self::MiniSweAgent,
            ConfigRecordedAgentSourceFormat::Codex => Self::Codex,
            ConfigRecordedAgentSourceFormat::ClaudeCode => Self::ClaudeCode,
            ConfigRecordedAgentSourceFormat::HarborAtif => Self::HarborAtif,
            ConfigRecordedAgentSourceFormat::Hermes => Self::Hermes,
            ConfigRecordedAgentSourceFormat::ExoHermesSanityChecks => Self::ExoHermesSanityChecks,
            ConfigRecordedAgentSourceFormat::AiperfTrajectory => Self::AiperfTrajectory,
            ConfigRecordedAgentSourceFormat::EvalRun => Self::EvalRun,
        }
    }
}

/// Decode an authored `sourceFormat` into the wire type (absent and explicit
/// null both decode to absent, exactly like the field's plain derive).
fn decode_source_format<'de, D>(
    deserializer: D,
) -> Result<Option<RecordedAgentSourceFormat>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(
        Option::<ConfigRecordedAgentSourceFormat>::deserialize(deserializer)?
            .map(RecordedAgentSourceFormat::from),
    )
}

/// Config-v2's dataset-owned recorded-agent replay settings.
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigRecordedAgentGraph {
    #[serde(
        default,
        rename = "sourceFormat",
        alias = "source_format",
        deserialize_with = "decode_source_format"
    )]
    pub(crate) source_format: Option<RecordedAgentSourceFormat>,
    #[serde(default, rename = "includeSubagents", alias = "include_subagents")]
    pub(crate) include_subagents: Option<bool>,
    #[serde(default, rename = "replayRoot", alias = "replay_root")]
    pub(crate) replay_root: Option<PathBuf>,
    #[serde(default, rename = "executeTools", alias = "execute_tools")]
    pub(crate) execute_tools: Option<bool>,
    #[serde(default, rename = "toolImage", alias = "tool_image")]
    pub(crate) tool_image: Option<String>,
    #[serde(default, rename = "pinchImage", alias = "pinch_image")]
    pub(crate) pinch_image: Option<String>,
    #[serde(
        default,
        rename = "commandTimeoutSeconds",
        alias = "command_timeout_seconds"
    )]
    pub(crate) command_timeout_seconds: Option<f64>,
    #[serde(
        default,
        rename = "containerStopTimeoutSeconds",
        alias = "container_stop_timeout_seconds"
    )]
    pub(crate) container_stop_timeout_seconds: Option<f64>,
    #[serde(
        default,
        rename = "sessionCloseGraceSeconds",
        alias = "session_close_grace_seconds"
    )]
    pub(crate) session_close_grace_seconds: Option<f64>,
    #[serde(default, rename = "emitWarmup", alias = "emit_warmup")]
    pub(crate) emit_warmup: Option<bool>,
    #[serde(default)]
    pub(crate) resume: Option<bool>,
    #[serde(default, rename = "playbackOutput", alias = "playback_output")]
    pub(crate) playback_output: Option<PathBuf>,
    #[serde(
        default,
        rename = "atifAggregatedSteps",
        alias = "atif_aggregated_steps"
    )]
    pub(crate) atif_aggregated_steps: Option<AtifAggregatedStepPolicy>,
    /// Timing-warmup passes per replayed trace before the measured clock
    /// starts.
    #[serde(default, rename = "warmupPasses", alias = "warmup_passes")]
    pub(crate) warmup_passes: Option<u32>,
    /// The bound eval-run replay descriptor (required for
    /// `source_format=eval_run`, rejected otherwise).
    #[serde(default, rename = "evalRun", alias = "eval_run")]
    pub(crate) eval_run: Option<aiperf_core::config::model::dataset::EvalRunReplayBinding>,
    /// The replay's declared inference-cache isolation policy for
    /// non-eval-run sources.
    #[serde(default, rename = "cacheIsolation", alias = "cache_isolation")]
    pub(crate) cache_isolation:
        Option<aiperf_core::config::model::dataset::EvalReplayCacheIsolation>,
    /// Explicit opt-in to executing recorded tool commands on the host
    /// without a Docker sandbox.
    #[serde(default, rename = "allowHostTools", alias = "allow_host_tools")]
    pub(crate) allow_host_tools: Option<bool>,
    /// Free-form hardware description recorded verbatim.
    #[serde(default)]
    pub(crate) hardware: Option<String>,
}

impl ConfigRecordedAgentGraph {
    pub(crate) fn into_model(self) -> RecordedAgentGraphConfig {
        let mut graph = RecordedAgentGraphConfig::default();
        if let Some(value) = self.source_format {
            graph.source_format = value;
        }
        graph.include_subagents = self.include_subagents;
        graph.replay_root = self.replay_root;
        if let Some(value) = self.execute_tools {
            graph.execute_tools = value;
        }
        graph.tool_image = self.tool_image;
        graph.pinch_image = self.pinch_image;
        graph.command_timeout_seconds = self.command_timeout_seconds;
        if let Some(value) = self.container_stop_timeout_seconds {
            graph.container_stop_timeout_seconds = value;
        }
        if let Some(value) = self.session_close_grace_seconds {
            graph.session_close_grace_seconds = value;
        }
        if let Some(value) = self.emit_warmup {
            graph.emit_warmup = value;
        }
        if let Some(value) = self.resume {
            graph.resume = value;
        }
        graph.playback_output = self.playback_output;
        if let Some(value) = self.atif_aggregated_steps {
            graph.atif_aggregated_steps = value;
        }
        graph.warmup_passes = self.warmup_passes;
        graph.eval_run = self.eval_run;
        graph.cache_isolation = self.cache_isolation;
        graph.allow_host_tools = self.allow_host_tools;
        graph.hardware = self.hardware;
        graph
    }
}

/// Config-v2's declared trace-synthesis owner.  It lowers into the stable wire
/// object after normalizing the Config-v2 camel-case field names.
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigSynthesis {
    #[serde(default)]
    pub(crate) corpus: Option<String>,
    #[serde(default, alias = "speedupRatio")]
    pub(crate) speedup_ratio: Option<f64>,
    #[serde(default, alias = "prefixLenMultiplier")]
    pub(crate) prefix_len_multiplier: Option<f64>,
    #[serde(default, alias = "prefixRootMultiplier")]
    pub(crate) prefix_root_multiplier: Option<u64>,
    #[serde(default, alias = "promptLenMultiplier")]
    pub(crate) prompt_len_multiplier: Option<f64>,
    #[serde(default, alias = "outputLenMultiplier")]
    pub(crate) output_len_multiplier: Option<f64>,
    #[serde(default, alias = "maxIsl")]
    pub(crate) max_isl: Option<u64>,
    #[serde(default, alias = "maxOsl")]
    pub(crate) max_osl: Option<u32>,
    #[serde(default, alias = "maxContextLength")]
    pub(crate) max_context_length: Option<u64>,
    #[serde(default, alias = "allowDatasetWrap")]
    pub(crate) allow_dataset_wrap: Option<bool>,
    #[serde(default, alias = "idleGapCapSeconds")]
    pub(crate) idle_gap_cap_seconds: Option<f64>,
    #[serde(default, alias = "trajectoryStartMinRatio")]
    pub trajectory_start_min_ratio: Option<f64>,
    #[serde(default, alias = "trajectoryStartMaxRatio")]
    pub trajectory_start_max_ratio: Option<f64>,
    #[serde(default, alias = "useThinkTimeOnly")]
    pub(crate) use_think_time_only: Option<bool>,
    #[serde(default, alias = "tStarRandomSeed")]
    pub(crate) t_star_random_seed: Option<u64>,
    #[serde(default, alias = "datasetSamplingStrategy")]
    pub(crate) dataset_sampling_strategy: Option<String>,
    #[serde(default, alias = "cacheBustTarget")]
    pub(crate) cache_bust_target: Option<String>,
}

impl ConfigSynthesis {
    pub(crate) fn into_value(self) -> Value {
        let mut fields = serde_json::Map::new();
        for (key, value) in [
            ("corpus", self.corpus.map(Value::from)),
            ("speedup_ratio", self.speedup_ratio.map(Value::from)),
            (
                "prefix_len_multiplier",
                self.prefix_len_multiplier.map(Value::from),
            ),
            (
                "prefix_root_multiplier",
                self.prefix_root_multiplier.map(Value::from),
            ),
            (
                "prompt_len_multiplier",
                self.prompt_len_multiplier.map(Value::from),
            ),
            (
                "output_len_multiplier",
                self.output_len_multiplier.map(Value::from),
            ),
            ("max_isl", self.max_isl.map(Value::from)),
            ("max_osl", self.max_osl.map(Value::from)),
            (
                "max_context_length",
                self.max_context_length.map(Value::from),
            ),
            (
                "allow_dataset_wrap",
                self.allow_dataset_wrap.map(Value::from),
            ),
            (
                "idle_gap_cap_seconds",
                self.idle_gap_cap_seconds.map(Value::from),
            ),
            (
                "trajectory_start_min_ratio",
                self.trajectory_start_min_ratio.map(Value::from),
            ),
            (
                "trajectory_start_max_ratio",
                self.trajectory_start_max_ratio.map(Value::from),
            ),
            (
                "use_think_time_only",
                self.use_think_time_only.map(Value::from),
            ),
            (
                "t_star_random_seed",
                self.t_star_random_seed.map(Value::from),
            ),
            (
                "dataset_sampling_strategy",
                self.dataset_sampling_strategy.map(Value::from),
            ),
            ("cache_bust_target", self.cache_bust_target.map(Value::from)),
        ] {
            if let Some(value) = value {
                fields.insert(key.to_owned(), value);
            }
        }
        Value::Object(fields)
    }
}

#[derive(Clone, Debug, Default, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigPrompts {
    #[serde(default)]
    pub(crate) isl: Option<ConfigDistribution>,
    #[serde(default)]
    pub(crate) osl: Option<ConfigDistribution>,
    #[serde(default, alias = "batchSize")]
    pub(crate) batch_size: Option<u32>,
    #[serde(default, alias = "blockSize")]
    pub(crate) block_size: Option<u32>,
    #[serde(default)]
    pub(crate) corpus: Option<String>,
    #[serde(default, alias = "sequenceDistribution")]
    pub(crate) sequence_distribution: Option<Vec<ConfigSeqDistEntry>>,
    #[serde(default, alias = "randomRangeRatio")]
    pub(crate) random_range_ratio:
        Option<aiperf_core::config::model::random_range::RandomRangeRatioInput>,
    #[serde(
        default,
        alias = "randomCorpusStyle",
        deserialize_with = "aiperf_core::config::model::normalized_enum::deserialize_lax_enum"
    )]
    pub(crate) random_corpus_style:
        Option<aiperf_core::config::model::random_range::RandomCorpusStyle>,
    #[serde(default, alias = "prefixReuseFraction")]
    pub(crate) prefix_reuse_fraction: Option<f64>,
    #[serde(default, alias = "prefixReuseRatio")]
    pub(crate) prefix_reuse_ratio: Option<f64>,
    #[serde(default, alias = "cacheBust", deserialize_with = "decode_cache_bust")]
    pub(crate) cache_bust: Option<aiperf_core::config::model::dataset::CacheBust>,
}

impl ConfigPrompts {
    pub(crate) fn has_synthetic_fields(&self) -> bool {
        self.isl.is_some()
            || self.osl.is_some()
            || self.block_size.is_some()
            || self.sequence_distribution.is_some()
            || self.random_range_ratio.is_some()
            || self.random_corpus_style.is_some()
            || self.prefix_reuse_fraction.is_some()
            || self.prefix_reuse_ratio.is_some()
            || self.cache_bust.is_some()
    }
}

/// Config-v2 sampling-distribution authoring.
///
/// Mirrors the oracle grammar (`aiperf.config.distributions`): a bare scalar
/// is a fixed value; an object dispatches on an explicit `type` key when
/// present, else structurally on `peaks` / `points` / `median` / `stddev` /
/// `value` / `mean`, in that order. Decode stays permissive about partial
/// parameter sets — CLI overlays complete them later — so semantic rules
/// (mean >= 0, median <= mean, >= 2 peaks, …) live in
/// `aiperf_core::config::validate`, not here.
#[derive(Clone, Debug)]
pub enum ConfigDistribution {
    Scalar(f64),
    Detailed(Distribution),
}

impl ConfigDistribution {
    pub fn into_distribution(self) -> Distribution {
        match self {
            Self::Scalar(value) => Distribution {
                value: Some(value),
                ..Distribution::default()
            },
            Self::Detailed(value) => value,
        }
    }
}

impl<'de> Deserialize<'de> for ConfigDistribution {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        decode_config_distribution(value).map_err(serde::de::Error::custom)
    }
}

/// `type` spellings accepted by the oracle discriminator.
pub(crate) const CONFIG_DISTRIBUTION_TYPES: [&str; 5] =
    ["fixed", "normal", "lognormal", "multimodal", "empirical"];

pub(crate) fn decode_config_distribution(value: Value) -> Result<ConfigDistribution, String> {
    match value {
        Value::Number(number) => {
            Ok(ConfigDistribution::Scalar(number.as_f64().ok_or_else(
                || "distribution scalar must be a finite number".to_owned(),
            )?))
        }
        // The oracle's discriminator routes `isinstance(v, (int, float))` to
        // the fixed scalar — and a Python bool IS an int — so a bare bool
        // authors the fixed 1.0/0.0 scalar there. Strings stay rejected (the
        // discriminator has no str arm; only the typed `float` leaves inside
        // a distribution object get pydantic's lax string coercion).
        Value::Bool(flag) => Ok(ConfigDistribution::Scalar(if flag { 1.0 } else { 0.0 })),
        Value::Object(fields) => {
            decode_config_distribution_object(fields).map(ConfigDistribution::Detailed)
        }
        other => Err(format!(
            "invalid distribution {other}: expected a scalar or an object \
             (e.g. {{mean: 512, stddev: 100}})"
        )),
    }
}

pub(crate) fn decode_config_distribution_object(
    mut fields: serde_json::Map<String, Value>,
) -> Result<Distribution, String> {
    let explicit = match fields.remove("type") {
        None => None,
        Some(Value::String(name)) if CONFIG_DISTRIBUTION_TYPES.contains(&name.as_str()) => {
            Some(name)
        }
        Some(Value::String(name)) => {
            return Err(format!(
                "unknown distribution type {name:?}: expected one of \
                 {CONFIG_DISTRIBUTION_TYPES:?} or omit `type` and rely on structural inference"
            ));
        }
        Some(_) => return Err("distribution `type` must be a string".to_owned()),
    };
    let kind = match explicit.as_deref() {
        Some(kind) => kind,
        None if fields.contains_key("peaks") => "multimodal",
        None if fields.contains_key("points") => "empirical",
        None if fields.contains_key("median") => "lognormal",
        None if fields.contains_key("stddev") => "normal",
        None if fields.contains_key("value") => "fixed",
        None if fields.contains_key("mean") => "normal",
        None => {
            return Err(
                "cannot determine distribution type from keys: expected a scalar, \
                 {mean+stddev}, {mean+median}, {peaks: [...]}, or {points: [...]}"
                    .to_owned(),
            );
        }
    };
    match kind {
        "fixed" => decode_fixed_config_distribution(fields),
        "normal" => decode_normal_config_distribution(fields),
        "lognormal" => decode_lognormal_config_distribution(fields),
        "multimodal" => decode_multimodal_config_distribution(fields),
        "empirical" => decode_empirical_config_distribution(fields),
        other => Err(format!(
            "unknown distribution type {other:?}: expected one of {CONFIG_DISTRIBUTION_TYPES:?}"
        )),
    }
}

pub(crate) fn pop_config_f64(
    fields: &mut serde_json::Map<String, Value>,
    key: &'static str,
) -> Result<Option<f64>, String> {
    match fields.remove(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("distribution `{key}` must be a finite number")),
        // Pydantic-lax parity (the oracle's distribution leaves are plain
        // `float` fields): a numeric string or bool coerces through the
        // authoring tree's typed float decode; anything else keeps the
        // hand-rolled grammar's rejection wording.
        Some(other) => {
            let node =
                crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(
                    other,
                );
            let rendered = node.to_json_text();
            match crate::resolve::options::config::yaml_value::decode_tree::<f64>(&node) {
                Ok(value) if value.is_finite() => Ok(Some(value)),
                _ => Err(format!(
                    "distribution `{key}` must be a number, got {rendered}"
                )),
            }
        }
    }
}

pub(crate) fn pop_config_bounds(
    fields: &mut serde_json::Map<String, Value>,
) -> Result<(Option<f64>, Option<f64>), String> {
    Ok((
        pop_config_f64(fields, "min")?,
        pop_config_f64(fields, "max")?,
    ))
}

/// Oracle `extra="forbid"` parity: anything left after the variant's own keys
/// were consumed is rejected. This also rejects the documented-but-nonexistent
/// `split` key and sibling keys beside a canonical peak's `distribution`.
pub(crate) fn reject_config_distribution_leftovers(
    fields: &serde_json::Map<String, Value>,
    kind: &str,
    allowed: &[&str],
) -> Result<(), String> {
    if let Some(key) = fields.keys().next() {
        return Err(format!(
            "unknown distribution key `{key}` for a {kind} distribution (allowed: {})",
            allowed.join(", ")
        ));
    }
    Ok(())
}

pub(crate) fn decode_fixed_config_distribution(
    mut fields: serde_json::Map<String, Value>,
) -> Result<Distribution, String> {
    let value = pop_config_f64(&mut fields, "value")?;
    let (min, max) = pop_config_bounds(&mut fields)?;
    reject_config_distribution_leftovers(&fields, "fixed", &["value", "min", "max"])?;
    Ok(Distribution {
        value,
        min,
        max,
        ..Distribution::default()
    })
}

pub(crate) fn decode_normal_config_distribution(
    mut fields: serde_json::Map<String, Value>,
) -> Result<Distribution, String> {
    let mean = pop_config_f64(&mut fields, "mean")?;
    let stddev = pop_config_f64(&mut fields, "stddev")?;
    let (min, max) = pop_config_bounds(&mut fields)?;
    reject_config_distribution_leftovers(&fields, "normal", &["mean", "stddev", "min", "max"])?;
    // The oracle materializes stddev's 0.0 default at validation; the engine
    // requires the field, so mirror the default when only `mean` is authored.
    let stddev = stddev.or(mean.map(|_| 0.0));
    Ok(Distribution {
        mean,
        stddev,
        min,
        max,
        ..Distribution::default()
    })
}

pub(crate) fn decode_lognormal_config_distribution(
    mut fields: serde_json::Map<String, Value>,
) -> Result<Distribution, String> {
    let mean = pop_config_f64(&mut fields, "mean")?;
    let median = pop_config_f64(&mut fields, "median")?;
    let (min, max) = pop_config_bounds(&mut fields)?;
    reject_config_distribution_leftovers(&fields, "lognormal", &["mean", "median", "min", "max"])?;
    Ok(Distribution {
        mean,
        median,
        min,
        max,
        ..Distribution::default()
    })
}

pub(crate) fn decode_multimodal_config_distribution(
    mut fields: serde_json::Map<String, Value>,
) -> Result<Distribution, String> {
    let peaks = match fields.remove("peaks") {
        Some(Value::Array(peaks)) => peaks
            .into_iter()
            .map(decode_config_peak)
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("multimodal `peaks` must be a list".to_owned()),
        None => return Err("multimodal distribution requires `peaks`".to_owned()),
    };
    let (min, max) = pop_config_bounds(&mut fields)?;
    reject_config_distribution_leftovers(&fields, "multimodal", &["peaks", "min", "max"])?;
    Ok(Distribution {
        peaks: Some(peaks),
        min,
        max,
        ..Distribution::default()
    })
}

/// One `peaks` entry: canonical `{distribution: {...}, weight: N}` or the
/// inline form where every remaining key is the peak's own distribution.
pub(crate) fn decode_config_peak(value: Value) -> Result<Peak, String> {
    let Value::Object(mut fields) = value else {
        return Err(format!(
            "multimodal `peaks` entries must be objects, got {value}"
        ));
    };
    let weight = pop_config_f64(&mut fields, "weight")?.unwrap_or(1.0);
    let distribution = match fields.remove("distribution") {
        Some(distribution) => {
            reject_config_distribution_leftovers(&fields, "peak", &["distribution", "weight"])?;
            decode_config_distribution(distribution)?.into_distribution()
        }
        None => decode_config_distribution_object(fields)?,
    };
    Ok(Peak {
        distribution,
        weight,
    })
}

pub(crate) fn decode_empirical_config_distribution(
    mut fields: serde_json::Map<String, Value>,
) -> Result<Distribution, String> {
    let points = match fields.remove("points") {
        Some(Value::Array(points)) => points
            .into_iter()
            .map(decode_config_empirical_point)
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("empirical `points` must be a list".to_owned()),
        None => return Err("empirical distribution requires `points`".to_owned()),
    };
    let (min, max) = pop_config_bounds(&mut fields)?;
    reject_config_distribution_leftovers(&fields, "empirical", &["points", "min", "max"])?;
    Ok(Distribution {
        points: Some(points),
        min,
        max,
        ..Distribution::default()
    })
}

/// One `points` entry: `{value: N, weight: M}` with `weight` defaulting to
/// 1.0, matching the oracle's `EmpiricalPoint` field default. Point count and
/// weight sign are semantic rules enforced by `aiperf_core::config::validate`.
pub(crate) fn decode_config_empirical_point(value: Value) -> Result<EmpiricalPoint, String> {
    let Value::Object(mut fields) = value else {
        return Err(format!(
            "empirical `points` entries must be objects, got {value}"
        ));
    };
    let point_value = pop_config_f64(&mut fields, "value")?
        .ok_or_else(|| "empirical `points` entries require `value`".to_owned())?;
    let weight = pop_config_f64(&mut fields, "weight")?.unwrap_or(1.0);
    reject_config_distribution_leftovers(&fields, "empirical point", &["value", "weight"])?;
    Ok(EmpiricalPoint {
        value: point_value,
        weight,
    })
}

/// Config-v2 `sequenceDistribution` entry authoring.
///
/// Mirrors the oracle's `SequenceDistributionEntry` (`aiperf.config.types`):
/// `isl`/`osl` take the full sampling-distribution grammar, and the
/// `isl_stddev`/`osl_stddev` shorthands turn a scalar length into a normal
/// distribution. The oracle silently discards a shorthand when the length is
/// already a distribution object; the native CLI fails closed instead
/// (recorded divergence).
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub(crate) struct ConfigSeqDistEntry {
    pub(crate) isl: ConfigDistribution,
    pub(crate) osl: ConfigDistribution,
    pub(crate) probability: f64,
    #[serde(default, alias = "islStddev")]
    pub(crate) isl_stddev: Option<f64>,
    #[serde(default, alias = "oslStddev")]
    pub(crate) osl_stddev: Option<f64>,
}

impl ConfigSeqDistEntry {
    pub(crate) fn into_entry(self) -> Result<SeqDistEntry> {
        Ok(SeqDistEntry {
            isl: merge_stddev_shorthand(self.isl, self.isl_stddev, "isl")?,
            osl: merge_stddev_shorthand(self.osl, self.osl_stddev, "osl")?,
            probability: self.probability,
        })
    }
}

pub(crate) fn merge_stddev_shorthand(
    distribution: ConfigDistribution,
    stddev: Option<f64>,
    field: &str,
) -> Result<Distribution> {
    let Some(stddev) = stddev else {
        return Ok(distribution.into_distribution());
    };
    ensure!(
        stddev.is_finite() && stddev >= 0.0,
        "sequenceDistribution `{field}_stddev` must be a finite number >= 0, got {stddev}"
    );
    match distribution {
        ConfigDistribution::Scalar(mean) => Ok(Distribution {
            mean: Some(mean),
            stddev: Some(stddev),
            ..Distribution::default()
        }),
        ConfigDistribution::Detailed(_) => bail!(
            "sequenceDistribution `{field}_stddev` cannot be combined with a distribution object for `{field}`"
        ),
    }
}

/// Lower Config-v2's authored `dataset.synthesis` block into the stable wire
/// object after normalizing the camel-case field names. The trajectory window
/// itself is validated and hoisted to `run.config.trajectory_start_*` by the
/// caller -- the root and `dataset.synthesis` spellings name one semantic
/// window -- and the canonical planner projects the completed pair from there
/// onto every dataset whose replay reads one, so the block lowered here keeps
/// only the fields the user authored under `synthesis`.
///
/// An authored synthesis block does not introduce an idle cap by default.
/// WEKA trace caps are profiling runtime watchdogs, not timeline transforms.
///
/// The recorded-agent replay is the one dataset input that rejects a
/// `synthesis` block outright, and it never reads a trajectory window: without
/// this refusal, authoring the bound on an `agent_recording` dataset sails
/// through planning and dies at preparation with a serde error naming a field
/// the user never wrote.
pub(crate) fn lower_config_synthesis(
    synthesis: Option<ConfigSynthesis>,
    has_trajectory_window: bool,
    dataset_format: Option<&str>,
) -> Result<Option<Value>> {
    ensure!(
        !(has_trajectory_window && dataset_format == Some("agent_recording")),
        "a trajectory-start window does not apply to an agent_recording dataset: \
         the recorded-agent replay never reads one, so \
         benchmark.trajectoryStartMinRatio/trajectoryStartMaxRatio and \
         dataset.synthesis.trajectoryStart*Ratio have no consumer there"
    );
    Ok(synthesis.map(ConfigSynthesis::into_value))
}

/// Closed, value-free failure of a Config-v2 dataset item.
///
/// The original lowering error may contain authored repository names or option
/// values. It is classified here and deliberately not retained as a source.
#[derive(Clone)]
pub struct DatasetAuthoringError {
    local_detail: String,
    /// Schema-only location; list indices are generated by the decoder.
    path: String,
    /// Guidance built only from schema and catalog vocabulary.
    message: String,
}

impl std::fmt::Display for DatasetAuthoringError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // An envelope refusal carries no separate value-bearing detail, so it
        // leaves `local_detail` empty; rendering the `; ` separator there would
        // print the same guidance twice. Item lowering still renders both
        // halves: its `local_detail` is the value-bearing explanation and its
        // `message` is the value-free guidance.
        if self.local_detail.is_empty() {
            write!(formatter, "{}: {}", self.path, self.message)
        } else {
            write!(
                formatter,
                "{}: {}; {}",
                self.path, self.local_detail, self.message
            )
        }
    }
}

impl std::error::Error for DatasetAuthoringError {}

impl std::fmt::Debug for DatasetAuthoringError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DatasetAuthoringError")
            .field("path", &self.path)
            .field("message", &self.message)
            .finish_non_exhaustive()
    }
}

/// Closed envelope constraints checked before item lowering.
#[derive(Clone, Copy, Debug)]
pub enum DatasetEnvelopeRule {
    /// Exactly one of the finite singular/plural owner or streaming owner.
    Sources,
    /// The finite plural owner contains exactly one dataset.
    ListLength,
    /// Plural dataset entries have nonempty plan identities.
    Name,
}

impl DatasetAuthoringError {
    /// Preserve this closed cause while scrubbing its local-only explanation.
    pub fn scrub_local_detail(&self, scrub: impl FnOnce(&str) -> String) -> Self {
        let mut result = self.clone();
        result.local_detail = scrub(&self.local_detail);
        result
    }

    /// Construct a value-free envelope refusal.
    pub fn envelope(rule: DatasetEnvelopeRule) -> Self {
        let (path, message) = match rule {
            DatasetEnvelopeRule::Sources => (
                "benchmark",
                "Config-v2 requires exactly one finite dataset or benchmark.dataset_streams; accepted owners: dataset, datasets (one item), dataset_streams; do not combine owners",
            ),
            DatasetEnvelopeRule::ListLength => (
                "benchmark.datasets",
                "benchmark.datasets must contain exactly one entry; accepted length: 1",
            ),
            DatasetEnvelopeRule::Name => (
                "benchmark.datasets[0].name",
                "benchmark.datasets[0] requires a non-empty 'name' field; accepted name: non-empty string",
            ),
        };
        Self {
            path: path.to_owned(),
            message: message.to_owned(),
            // Envelope refusals are value-free: the guidance is the whole
            // explanation, so there is no separate local detail to render.
            local_detail: String::new(),
        }
    }

    /// Retain which accepted spelling selected the catalog or source format.
    pub fn for_item(mut self, item: &PartialDataset) -> Self {
        if self.path != "benchmark.dataset"
            && self.path.ends_with(".dataset")
            && item.dataset.explicit().is_none()
            && item.source.explicit().is_none()
            && item.name.explicit().is_some()
        {
            self.path.truncate(self.path.len() - "dataset".len());
            self.path.push_str("name");
        }
        if self.path.ends_with(".format")
            && item.format.explicit().is_none()
            && item.source.explicit().is_some()
        {
            self.path.truncate(self.path.len() - "format".len());
            self.path.push_str("source.format");
        }
        let group = if self
            .local_detail
            .starts_with("public Config-v2 dataset rejects file path/records")
        {
            vec![
                ("path", item.path.explicit().is_some()),
                ("records", item.records.explicit().is_some()),
            ]
        } else if self
            .local_detail
            .starts_with("public Config-v2 dataset rejects synthetic/file-only")
        {
            vec![
                (
                    "prompt_batch_size",
                    item.prompt_batch_size.explicit().is_some(),
                ),
                (
                    "image_batch_size",
                    item.image_batch_size.explicit().is_some(),
                ),
                (
                    "audio_batch_size",
                    item.audio_batch_size.explicit().is_some(),
                ),
                (
                    "video_batch_size",
                    item.video_batch_size.explicit().is_some(),
                ),
                ("images", item.images.explicit().is_some()),
                ("audio", item.audio.explicit().is_some()),
                ("video", item.video.explicit().is_some()),
                ("prefix_prompts", item.prefix_prompts.explicit().is_some()),
                ("turns", item.turns.explicit().is_some()),
                ("turn_delay_ms", item.turn_delay_ms.explicit().is_some()),
                (
                    "turn_delay_ratio",
                    item.turn_delay_ratio.explicit().is_some(),
                ),
                ("block_size", item.block_size.explicit().is_some()),
                ("graph", item.graph.explicit().is_some()),
            ]
        } else if self
            .local_detail
            .starts_with("generic public source rejects catalog-only")
        {
            vec![
                ("hf_subset", item.hf_subset.explicit().is_some()),
                ("hf_weka_dataset", item.hf_weka_dataset.explicit().is_some()),
                (
                    "hf_mooncake_dataset",
                    item.hf_mooncake_dataset.explicit().is_some(),
                ),
                (
                    "hf_mooncake_split",
                    item.hf_mooncake_split.explicit().is_some(),
                ),
                (
                    "mooncake_trace_to_hf_mapping",
                    item.mooncake_trace_to_hf_mapping.explicit().is_some(),
                ),
            ]
        } else if self
            .local_detail
            .starts_with("file Config-v2 dataset rejects public dataset selectors")
            || self
                .local_detail
                .starts_with("public dataset selectors require type: public")
        {
            vec![
                ("dataset", item.dataset.explicit().is_some()),
                ("source", item.source.explicit().is_some()),
                ("hf_subset", item.hf_subset.explicit().is_some()),
                ("hf_weka_dataset", item.hf_weka_dataset.explicit().is_some()),
                (
                    "hf_mooncake_dataset",
                    item.hf_mooncake_dataset.explicit().is_some(),
                ),
                (
                    "hf_mooncake_split",
                    item.hf_mooncake_split.explicit().is_some(),
                ),
                (
                    "mooncake_trace_to_hf_mapping",
                    item.mooncake_trace_to_hf_mapping
                        .explicit()
                        .is_some_and(|value| !value.is_empty()),
                ),
                (
                    "filters",
                    item.filters
                        .explicit()
                        .is_some_and(|value| !value.is_empty()),
                ),
                (
                    "options",
                    item.options
                        .explicit()
                        .is_some_and(|value| !value.is_empty()),
                ),
            ]
        } else {
            Vec::new()
        };
        if let Some((field, _)) = group.into_iter().find(|(_, present)| *present) {
            self.path.push('.');
            self.path.push_str(field);
            // A file dataset's options bag is the CLI-only channel: the
            // oracle's `FileDataset` is `extra="forbid"`, so a document-authored
            // bag is refused. Name that channel instead of the generic
            // catalog-owned guidance, which sends the reader to `type: public`
            // for a format whose loader is source-agnostic.
            if field == "options"
                && self
                    .local_detail
                    .starts_with("file Config-v2 dataset rejects public dataset selectors")
            {
                // Name `--dataset-filter` only for a format whose file loader
                // actually reads loader options. `fill_file_dataset` refuses
                // the flag for every other format, so naming it there would
                // send the reader to a remedy that cannot work.
                self.message = match item.format.explicit().map(String::as_str) {
                    Some("sharegpt") => {
                        "a file dataset has no `options` bag; use the --input-file route \
                         with --dataset-filter min_sequence_tokens=N, max_prompt_tokens=N, \
                         or max_total_tokens=N for sharegpt"
                            .to_owned()
                    }
                    Some(format) if file_format_reads_loader_options(format) => {
                        "a file dataset has no `options` bag; use the --input-file route \
                         with --dataset-filter key=value for an option consumed by the format"
                            .to_owned()
                    }
                    // The file form takes no options bag, and the format either
                    // reads none from the `--dataset-filter` channel or is
                    // auto-detected, so name no flag.
                    _ => {
                        "a file dataset has no `options` bag; remove the `options` field".to_owned()
                    }
                };
            } else {
                self.message = format!(
                    "field is not accepted for this dataset form; {}",
                    dataset_authoring_guidance(&self.path)
                );
            }
        }
        if (self.local_detail.starts_with("public Config-v2 prompts")
            || self.local_detail.starts_with("file Config-v2 prompts"))
            && let Some(prompts) = item.prompts.explicit()
        {
            let field = [
                ("isl", prompts.isl.is_some()),
                ("osl", prompts.osl.is_some()),
                ("block_size", prompts.block_size.is_some()),
                (
                    "sequence_distribution",
                    prompts.sequence_distribution.is_some(),
                ),
                ("random_range_ratio", prompts.random_range_ratio.is_some()),
                ("random_corpus_style", prompts.random_corpus_style.is_some()),
                (
                    "prefix_reuse_fraction",
                    prompts.prefix_reuse_fraction.is_some(),
                ),
                ("prefix_reuse_ratio", prompts.prefix_reuse_ratio.is_some()),
                ("cache_bust", prompts.cache_bust.is_some()),
                ("batch_size", prompts.batch_size.is_some()),
            ]
            .into_iter()
            .find_map(|(field, present)| present.then_some(field));
            if let Some(field) = field {
                self.path.push('.');
                self.path.push_str(field);
                self.message = "public prompts accept only corpus; file prompts accept corpus and random_pool batch_size; remove the synthetic-only prompt field".to_owned();
            }
        }
        self
    }

    /// The closed schema location.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// The value-free authoring guidance.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Close an item-lowering failure at its document-owned location.
    pub fn from_lowering(error: anyhow::Error, index: usize, plural: bool) -> Self {
        let root = error.root_cause().to_string();
        // Prefixes classify causes, but never become output. Every emitted
        // path and accepted-value hint is selected from closed vocabulary.
        let field = [
            ("Config-v2 audio.depths", "audio.depths"),
            ("Config-v2 audio.sampleRates", "audio.sampleRates"),
            (
                "public Config-v2 dataset requires dataset or source",
                "dataset",
            ),
            ("unknown public dataset ", "dataset"),
            ("native Config-v2 profile does not support", "type"),
            ("Hugging Face source dataset", "source.dataset"),
            ("Hugging Face source revision", "source.revision"),
            ("generic public dataset name", "dataset"),
            ("generic public dataset format", "format"),
            ("generic Hugging Face format", "format"),
            (
                "generic Hugging Face outputColumn/outputLen",
                "source.output_column",
            ),
            ("generic public source option", "options"),
            ("public Config-v2 options require", "options"),
            ("public Config-v2 dataset rejects dataset-level isl", "isl"),
            ("file Config-v2 dataset rejects dataset-level isl", "isl"),
            ("public Config-v2 prompts", "prompts"),
            ("file Config-v2 prompts", "prompts"),
            ("public dataset weka_hf requires", "hf_weka_dataset"),
            ("dataset mooncake_hf", "hf_mooncake_dataset"),
            ("hf_weka_dataset", "hf_weka_dataset"),
            ("hf_mooncake_dataset", "hf_mooncake_dataset"),
            ("hf_mooncake_split", "hf_mooncake_split"),
            (
                "mooncake_trace_to_hf_mapping",
                "mooncake_trace_to_hf_mapping",
            ),
            ("hf_subset", "hf_subset"),
            ("Public dataset ", "filters"),
            ("duplicate public dataset filter", "filters"),
            (
                "inter_turn_delay_cap_seconds",
                "inter_turn_delay_cap_seconds",
            ),
            ("Baseten replay options", "format"),
            ("open_loop_strict", "open_loop_strict"),
            ("synthetic Config-v2 blockSize", "blockSize"),
            ("synthetic Config-v2 dataset authors cacheBust", "cacheBust"),
            ("benchmark dataset name", "name"),
            ("dataset.system_prompt conflicts", "system_prompt"),
            ("file Config-v2 dataset requires", "path"),
            ("file media/text batch sizes", "format"),
            ("file block_size", "blockSize"),
            ("weka_nested_timestamp_basis", "weka_nested_timestamp_basis"),
            ("prefetch_media_urls", "prefetch_media_urls"),
            ("an agent_tasks dataset requires", "path"),
            ("endpoint.uuid_and_strip", "format"),
        ]
        .into_iter()
        .find_map(|(prefix, field)| root.starts_with(prefix).then_some(field))
        .unwrap_or("");
        let owner = if plural {
            format!("benchmark.datasets[{index}]")
        } else {
            "benchmark.dataset".to_owned()
        };
        let path = if field.is_empty() {
            owner
        } else {
            format!("{owner}.{field}")
        };
        let guidance = dataset_authoring_guidance(&path);
        Self {
            path,
            message: guidance,
            local_detail: root,
        }
    }
}

/// Accepted dataset authoring vocabulary for an already-redacted schema path.
/// No authored value or unknown key is interpolated into this guidance.
pub fn dataset_authoring_guidance(path: &str) -> String {
    if path == "benchmark.datasets" {
        return "datasets accepts a one-item list of dataset objects; each entry requires a non-empty name. For a public catalog entry use [{type: public, name: <catalog-id>}]".to_owned();
    }
    if path.ends_with(".source.type") || path.ends_with(".source") {
        return "accepted source: {type: hugging_face, dataset: <repository>, subset: <subset>, split: <split>}; for a catalog entry omit source and use type: public with dataset: <catalog-id>".to_owned();
    }
    if path.ends_with(".format") {
        return "accepted generic Hugging Face formats: hf, hf_conversation, hf_instruction_response; catalog format is resolved from the selected catalog id (omit format); file format must be a registered dataset loader".to_owned();
    }
    if path.contains(".source.") {
        return "accepted source fields: type (hugging_face), dataset (non-empty repository, not a catalog id), subset (string), split (string), revision (non-empty string, requires subset and split), format (hf, hf_conversation, hf_instruction_response), text_column (string), output_column (string, format hf only), output_len (nonnegative integer, format hf only); omit source for catalog-owned coordinates".to_owned();
    }
    if (path.ends_with(".dataset") && path != "benchmark.dataset") || path.ends_with(".name") {
        let names = aiperf_core::config::model::public_catalog::catalog_entries()
            .map(|(name, _)| name)
            .collect::<Vec<_>>()
            .join(", ");
        return format!(
            "required catalog selector; accepted dataset values: {names}; alternatively author source with type: hugging_face"
        );
    }
    let relative = path
        .strip_prefix("benchmark.dataset.")
        .or_else(|| {
            path.strip_prefix("benchmark.datasets[")
                .and_then(|path| path.split_once("].").map(|(_, field)| field))
        })
        .unwrap_or("");
    if relative == "audio.depths" || relative == "audio.sampleRates" {
        return "requires a nonempty array of integer bit depths for depths or numeric kHz sample rates for sampleRates; omit the field to use its default".to_owned();
    }
    if relative == "type" {
        return "accepted dataset types: synthetic, file, public, agent_tasks; select a catalog id with type: public and name: <catalog-id> (or explicit dataset: <catalog-id>)".to_owned();
    }
    if path.ends_with(".isl") && !path.ends_with(".prompts.isl") {
        return "dataset-level isl is accepted only for type: synthetic; public/file datasets accept osl as their output-length fallback; remove isl".to_owned();
    }
    if path.ends_with(".hf_weka_dataset") {
        return "hf_weka_dataset requires selector weka_hf and a non-empty Hugging Face repository string; a catalog id needs no repository override".to_owned();
    }
    if path.ends_with(".hf_mooncake_dataset")
        || path.ends_with(".hf_mooncake_split")
        || path.ends_with(".mooncake_trace_to_hf_mapping")
    {
        return "Mooncake pairing fields require selector mooncake_hf; hf_mooncake_dataset must be a non-empty repository, hf_mooncake_split a non-empty string (default test), and mooncake_trace_to_hf_mapping an object of target-to-source column strings".to_owned();
    }
    if path.ends_with(".hf_subset") {
        return "hf_subset accepts a Hugging Face subset string for a catalog-backed Hugging Face dataset; h_cua_perf and generic source reject it (use source.subset for generic sources)".to_owned();
    }
    if path.ends_with(".prompts.isl") || path.ends_with(".prompts") {
        // Oracle `SyntheticDataset.prompts` and `PromptConfig.isl` both
        // default to `None`, and the Python composer reads either absence as
        // text disabled, so neither is required here.
        return "synthetic prompts and prompts.isl are optional: omitting either disables text (the same as isl: 0), even when sequenceDistribution is authored; a positive expected input length enables text, and sequenceDistribution entries then supply the per-request lengths; public prompts accept only corpus".to_owned();
    }
    let entries =
        crate::resolve::options::option_surface::walk_decode_paths_from("CanonicalDatasetYaml");
    let parent = relative.rsplit_once('.').map_or("", |(parent, _)| parent);
    let mut accepted = std::collections::BTreeSet::new();
    for entry in entries {
        let (entry_parent, field) = entry.path.rsplit_once('.').unwrap_or(("", &entry.path));
        if entry_parent == parent {
            accepted.insert(format!("{field} ({})", entry.value_type));
        }
    }
    format!(
        "accepted dataset forms: {{type: public, name: <catalog-id>}} or {{type: public, source: {{type: hugging_face, dataset: <repository>}}}}; synthetic accepts an optional prompts block (text stays disabled until prompts.isl has a positive expected input length; sequenceDistribution supplies lengths but does not enable text) plus optional images, audio, and video; file requires path or records; agent_tasks requires path. Accepted fields at this owner: {}. Public catalog format/source/options are catalog-owned; remove file/synthetic-only fields",
        accepted.into_iter().collect::<Vec<_>>().join(", ")
    )
}

/// Whether one authored document item named a batch size for each media
/// modality, retained because the lowered [`Dataset`] cannot express it.
///
/// `SyntheticDataset.images` / `.audio` / `.video` lower to `Option<ImageSpec>`
/// / `Option<AudioSpec>` / `Option<VideoSpec>` with a resolved `batch_size: u32`,
/// so an omitted media `batchSize` and an explicit `batchSize: 0` both become
/// `0`. The oracle's `apply_implicit_media_batch_override` inspects the raw
/// YAML key in the Python converter: it fills
/// `batch_size = 1` only when the authored sub-table carries no
/// `batch_size`/`batchSize` key, so an explicit zero stays disabled.
/// [`push_implicit_media_batch_overlays`] reads this bit to reproduce that
/// rule.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct AuthoredMediaBatch {
    pub(crate) images: bool,
    pub(crate) audio: bool,
    pub(crate) video: bool,
}

impl AuthoredMediaBatch {
    /// The media batch sizes one document item authored, at either the nested
    /// media owner (`images.batchSize`) or the dataset-level spelling
    /// (`image_batch_size`); [`merge_config_batch_size`] refuses authoring
    /// both, so either names the same modality.
    pub(crate) fn of(item: &PartialDataset) -> Self {
        let named =
            |top_level: Option<u32>, nested: Option<u32>| top_level.is_some() || nested.is_some();
        Self {
            images: named(
                item.image_batch_size.explicit().copied(),
                item.images
                    .explicit()
                    .and_then(|images| images.batch_size.into_option()),
            ),
            audio: named(
                item.audio_batch_size.explicit().copied(),
                item.audio
                    .explicit()
                    .and_then(|audio| audio.batch_size.into_option()),
            ),
            video: named(
                item.video_batch_size.explicit().copied(),
                item.video
                    .explicit()
                    .and_then(|video| video.batch_size.into_option()),
            ),
        }
    }
}

/// Lower the document's dataset items into wire datasets at
/// materialization: each item (whether a trajectory window was authored
/// shapes the synthesis checks), then the `endpoint.uuid_and_strip`
/// single-turn file requirement and option.
pub fn lower_dataset_items(
    items: &[PartialDataset],
    has_trajectory_window: bool,
    uuid_and_strip: bool,
) -> Result<Vec<Dataset>> {
    let mut datasets = items
        .iter()
        .map(|item| {
            lower_dataset_item(
                item,
                &DatasetOrigin::Document {
                    has_trajectory_window,
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    if uuid_and_strip {
        ensure!(
            datasets.len() == 1,
            "endpoint.uuid_and_strip requires exactly one file dataset"
        );
        let Dataset::File(file) = &mut datasets[0] else {
            bail!("endpoint.uuid_and_strip requires a file dataset")
        };
        ensure!(
            file.format.as_deref() == Some("single_turn"),
            "endpoint.uuid_and_strip requires file format single_turn and rejects multi_turn data"
        );
        file.options
            .insert("uuid_and_strip".to_owned(), Value::Bool(true));
    }
    Ok(datasets)
}

/// Where a lowered dataset item comes from.
pub(crate) enum DatasetOrigin {
    /// A Config v2 document item: every document contract check applies, and
    /// the authored trajectory window shapes the synthesis checks.
    Document { has_trajectory_window: bool },
    /// The CLI layer's fill ([`lower_cli_datasets`]): the fill replicates the
    /// retired whole-item builders' per-flavor field reads on the partial, so
    /// the document-only contract checks (the file/public field rejections
    /// and the public source/catalog reconciliation) are gated off and the
    /// fill's wire-level carries are trusted. The CLI fill never authors a
    /// `synthesis` block and the CLI builders never ran the trajectory-window
    /// synthesis check, so the CLI origin carries no window.
    Cli(Box<CliDatasetCarry>),
}

/// The CLI fill's wire-level carries the typed item cannot express.
#[derive(Clone, Debug, Default)]
pub(crate) struct CliDatasetCarry {
    /// The public flavor's resolved wire source (the catalog/flag
    /// reconciliation's result): the typed item `source` grammar predates
    /// URL-shaped catalog sources and the flag-merged subset/split/revision
    /// coordinates.
    pub(crate) public_source: Option<Value>,
    /// The public flavor's entries author-intent sentinel: `Some(true)` only
    /// when `--num-dataset-entries` named the count (the oracle's
    /// `_entries_explicit`); a backfilled count is `Some(false)`.
    pub(crate) entries_explicit: Option<bool>,
    /// The agent_recording file flavor's graph constructor result (the
    /// document grammar authors the typed `graph` block instead).
    pub(crate) file_graph: Option<RecordedAgentGraphConfig>,
    /// The public flavor's authored `--dataset-filter` keys, in authoring
    /// order. The fill merges each filter into the item's options bag, where
    /// it is indistinguishable from a loader option, so the filter spellings
    /// are recorded here for the format-support check at lowering.
    pub(crate) filter_keys: Vec<String>,
    /// True when the public flavor is the native generic `--hf-dataset`
    /// source rather than a catalog `--public-dataset`. The generic source is
    /// a native-only surface with no oracle counterpart, and its
    /// `--dataset-filter key=value` spelling is a documented loader-option
    /// channel, so it
    /// is exempt from the oracle's filter-support refusal.
    pub(crate) generic_hf_source: bool,
}

/// Whether a public dataset format's loader consumes a `filters` bag.
///
/// Follows the oracle's introspection rule: `PublicDatasetComposer` forwards
/// `filters` only when the loader class declares a `filters` parameter on its
/// constructor, and otherwise raises
/// `Public dataset {dataset_type!r} does not support --dataset-filter`
/// (`_loader_accepts_kwarg`). `{dataset_type!r}` renders the dataset enum
/// (`PublicDatasetType.SHAREGPT`), not the native `"sharegpt"` token. Resolving
/// every oracle public loader class through that predicate admits exactly
/// H-CUA-Perf, Exgentic v1/v2, and Mooncake at the current upstream checkout
/// (Mooncake has no native catalog entry); the pinned `62510dc2b` predates
/// `h_cua_perf`, so its admitted set is Exgentic v1/v2 alone. Every other
/// catalog format is refused, so an accepted-but-unapplied filter can never
/// silently benchmark the unfiltered dataset.
///
/// `weka_trace` is refused even though the native WEKA loader reads
/// `inter_turn_delay_cap_seconds`/`max_conversations` from the options bag:
/// every `semianalysis_cc_traces_weka*` entry resolves to
/// `SemiAnalysisCCTracesWekaLoader`, whose constructor declares only
/// `**kwargs`, so the oracle refuses it, and `--dataset-filter` could not
/// supply a usable value anyway: the flag always merges a `Value::String`
/// (the `aiperf` profile's `overlay_dataset_option`, no coercion).
/// `validate_weka_replay_options` (`aiperf-core`'s config validation)
/// type-checks only `inter_turn_delay_cap_seconds` as a JSON number and admits
/// `max_conversations` by key without a type check, so a string
/// `max_conversations` passes config validation and is rejected later at the
/// runtime lowerer (the `aiperf-workloads` graph input for public datasets,
/// the `aiperf-engine` online execution otherwise), which requires a
/// positive integer. A WEKA filter therefore always errored — never silently
/// dropped. The two consumed keys keep their dedicated surfaces:
/// `--inter-turn-delay-cap-seconds` for the per-turn cap, and
/// `entries`/`--num-dataset-entries` for the conversation cap
/// (the `aiperf-workloads` graph input takes
/// `input.entries.or(option_limit)`, and `max_conversations`,
/// `aiperf-core`'s public catalog, derives the cap from
/// `entries` or the request count).
///
/// The refusal is a loader-level rule, not a per-key check, so it also closes
/// the override spelling for the catalog formats that read one or two options
/// from the same bag: `sharegpt`, `hf_instruction_response`, and
/// `hf_conversation` read `min_sequence_tokens`/`max_prompt_tokens`/
/// `max_total_tokens` and their column keys through `TokenBudget::from_config`
/// (`aiperf-workloads`'s public format support), `aimo` reads
/// `prompt_column`, and SPEED-Bench reads `category`. The oracle refuses those
/// too, so `--dataset-filter` cannot override them for a catalog dataset.
fn format_accepts_dataset_filters(format: &str) -> bool {
    is_h_cua_perf_format(format) || matches!(format, "exgentic" | "exgentic_v2" | "mooncake_hf")
}

/// Canonical `mooncake_hf` mapping targets (the oracle's `_validate_hf_mooncake`
/// allow-list); `extra.PARAMETER` is admitted separately.
const MOONCAKE_MAPPING_TARGETS: &[&str] =
    &["session_id", "messages", "tools", "output_length", "extra"];

/// The oracle's `_validate_hf_mooncake` scope refusals: each `mooncake_hf`-only
/// surface names itself and the dataset it requires, in the oracle's wording.
fn ensure_mooncake_hf_scope(has_dataset: bool, has_split: bool, has_mapping: bool) -> Result<()> {
    ensure!(
        !has_dataset,
        "hf_mooncake_dataset (--hf-mooncake-dataset) can only be used with \
         dataset mooncake_hf (--public-dataset mooncake_hf)"
    );
    ensure!(
        !has_split,
        "hf_mooncake_split (--hf-mooncake-split) can only be used with \
         dataset mooncake_hf (--public-dataset mooncake_hf)"
    );
    ensure!(
        !has_mapping,
        "mooncake_trace_to_hf_mapping (--mooncake-trace-to-hf-mapping) can only be used \
         with dataset mooncake_hf (--public-dataset mooncake_hf)"
    );
    Ok(())
}

/// Validate the `mooncake_trace_to_hf_mapping` bag and lower it into the
/// loader options object the `mooncake_hf` loader reads.
fn mooncake_mapping_options(
    mapping: &BTreeMap<String, String>,
) -> Result<serde_json::Map<String, Value>> {
    let mut options = serde_json::Map::new();
    if mapping.is_empty() {
        return Ok(options);
    }
    let mut lowered = serde_json::Map::new();
    for (target, source) in mapping {
        let extra_parameter = target
            .strip_prefix("extra.")
            .is_some_and(|parameter| !parameter.is_empty() && !parameter.contains('.'));
        ensure!(
            MOONCAKE_MAPPING_TARGETS.contains(&target.as_str()) || extra_parameter,
            "--mooncake-trace-to-hf-mapping target '{target}' is unsupported; use session_id, \
             messages, tools, output_length, extra, or extra.PARAMETER"
        );
        ensure!(
            !source.is_empty() && source.split('.').all(|part| !part.is_empty()),
            "--mooncake-trace-to-hf-mapping {target}: invalid source path '{source}'"
        );
        lowered.insert(target.clone(), Value::String(source.clone()));
    }
    options.insert(
        "mooncake_trace_to_hf_mapping".to_owned(),
        Value::Object(lowered),
    );
    Ok(options)
}

/// Lower one decoded dataset item to its wire dataset, applying every
/// Config v2 dataset check in its first-error order under the document
/// origin.
pub(crate) fn lower_dataset_item(item: &PartialDataset, origin: &DatasetOrigin) -> Result<Dataset> {
    let (has_trajectory_window, cli_carry) = match origin {
        DatasetOrigin::Document {
            has_trajectory_window,
        } => (*has_trajectory_window, None),
        DatasetOrigin::Cli(carry) => (false, Some(carry)),
    };
    let entry_name = item.name.explicit().cloned();
    let dataset_type = item.dataset_type.explicit().cloned();
    let entries = item.entries.explicit().cloned();
    let random_seed = item.random_seed.explicit().cloned();
    let sampling = item.sampling.explicit().cloned();
    let format = item.format.explicit().cloned();
    let dataset = item.dataset.explicit().cloned();
    let source = item.source.explicit().cloned();
    let authored_options = item.options.explicit().cloned().unwrap_or_default();
    let hf_subset = item.hf_subset.explicit().cloned();
    let hf_weka_dataset = item.hf_weka_dataset.explicit().cloned();
    let hf_mooncake_dataset = item.hf_mooncake_dataset.explicit().cloned();
    let hf_mooncake_split = item.hf_mooncake_split.explicit().cloned();
    let mooncake_trace_to_hf_mapping = item
        .mooncake_trace_to_hf_mapping
        .explicit()
        .cloned()
        .unwrap_or_default();
    let filters = item.filters.explicit().cloned().unwrap_or_default();
    let path = item.path.explicit().cloned();
    let records = item.records.explicit().cloned();
    // Observe effective/env-authored source before later semantic validation.
    // This is inert outside an explicitly scoped Kubernetes producer.
    crate::resolve::options::producer_records::observe_producer_records(records.as_deref());
    let system_prompt = item.system_prompt.explicit().cloned();
    ensure!(
        !(system_prompt.is_some() && item.system_prompt_file.explicit().is_some()),
        "dataset.system_prompt conflicts with dataset.system_prompt_file"
    );
    let context_mode = item.context_mode.explicit().cloned();
    let prompt_batch_size = item.prompt_batch_size.explicit().cloned();
    let image_batch_size = item.image_batch_size.explicit().cloned();
    let audio_batch_size = item.audio_batch_size.explicit().cloned();
    let video_batch_size = item.video_batch_size.explicit().cloned();
    // Keep the dataset-level lengths in authoring form until the per-type
    // branch: synthetic hoists them into `prompts` (the oracle's
    // `_hoist_synthetic_prompt_fields`); file/public take `osl` as the
    // resolved output-length fallback and refuse `isl` outright.
    let osl = item.osl.explicit().cloned();
    let isl = item.isl.explicit().cloned();
    let prompts = item.prompts.explicit().cloned();
    let images = item.images.explicit().cloned();
    let audio = item.audio.explicit().cloned();
    let video = item.video.explicit().cloned();
    let prefix_prompts = item.prefix_prompts.explicit().cloned();
    let turns = item.turns.explicit().cloned();
    let turn_delay_ms = item.turn_delay_ms.explicit().cloned();
    let turn_delay_ratio = item.turn_delay_ratio.explicit().cloned();
    let block_size = item.block_size.explicit().cloned();
    let synthesis = item.synthesis.explicit().cloned();
    let graph = item.graph.explicit().cloned();
    let trace_session_sample_ratio = item.trace_session_sample_ratio.explicit().cloned();
    let inter_turn_delay_cap_seconds = item.inter_turn_delay_cap_seconds.explicit().cloned();
    let weka_nested_timestamp_basis = item.weka_nested_timestamp_basis.explicit().cloned();
    let max_idle_gap_cap_seconds = item.max_idle_gap_cap_seconds.explicit().cloned();
    let replay_speedup = item.replay_speedup.explicit().cloned();
    let open_loop_replay = item.open_loop_replay.explicit().cloned();
    let open_loop_strict = item.open_loop_strict.explicit().cloned();
    let omit_kv_hints = item.omit_kv_hints.explicit().cloned();
    let force_min_tokens = item.force_min_tokens.explicit().cloned();
    let prefetch_media_urls = item
        .prefetch_media_urls
        .explicit()
        .copied()
        .unwrap_or(false);
    let cache_bust = item.cache_bust.explicit().cloned();
    let ignore_trace_delays = item.ignore_trace_delays.explicit().cloned();
    let end_conversation_on_truncation = item.end_conversation_on_truncation.explicit().cloned();

    // Oracle `_DatasetName` is `min_length=1`; validated here and dropped.
    if let Some(entry_name) = &entry_name {
        ensure!(
            !entry_name.is_empty(),
            "benchmark dataset name must not be empty"
        );
    }

    let nested_prompt_batch = prompts.as_ref().and_then(|value| value.batch_size);
    let nested_image_batch = images
        .as_ref()
        .and_then(|value| value.batch_size.into_option());
    let nested_audio_batch = audio
        .as_ref()
        .and_then(|value| value.batch_size.into_option());
    let nested_video_batch = video
        .as_ref()
        .and_then(|value| value.batch_size.into_option());
    let prompt_batch_size =
        merge_config_batch_size("prompt batch size", prompt_batch_size, nested_prompt_batch)?;
    let image_batch_size =
        merge_config_batch_size("image batch size", image_batch_size, nested_image_batch)?;
    let audio_batch_size =
        merge_config_batch_size("audio batch size", audio_batch_size, nested_audio_batch)?;
    let video_batch_size =
        merge_config_batch_size("video batch size", video_batch_size, nested_video_batch)?;

    if dataset_type.as_deref() == Some("agent_tasks") {
        // The live-agent task corpus takes `type`, `path` (the instructions
        // JSONL) and an optional `name`. Every other dataset setting is
        // refused by name rather than silently ignored.
        let authored_settings = [
            ("entries", entries.is_some()),
            ("random_seed", random_seed.is_some()),
            ("sampling", sampling.is_some()),
            ("format", format.is_some()),
            ("dataset", dataset.is_some()),
            ("source", source.is_some()),
            ("options", !authored_options.is_empty()),
            ("hf_subset", hf_subset.is_some()),
            ("hf_weka_dataset", hf_weka_dataset.is_some()),
            ("hf_mooncake_dataset", hf_mooncake_dataset.is_some()),
            ("hf_mooncake_split", hf_mooncake_split.is_some()),
            (
                "mooncake_trace_to_hf_mapping",
                !mooncake_trace_to_hf_mapping.is_empty(),
            ),
            ("filters", !filters.is_empty()),
            ("records", records.is_some()),
            ("system_prompt", system_prompt.is_some()),
            ("context_mode", context_mode.is_some()),
            ("prompt_batch_size", prompt_batch_size.is_some()),
            ("image_batch_size", image_batch_size.is_some()),
            ("audio_batch_size", audio_batch_size.is_some()),
            ("video_batch_size", video_batch_size.is_some()),
            ("osl", osl.is_some()),
            ("isl", isl.is_some()),
            ("prompts", prompts.is_some()),
            ("images", images.is_some()),
            ("audio", audio.is_some()),
            ("video", video.is_some()),
            ("prefix_prompts", prefix_prompts.is_some()),
            ("turns", turns.is_some()),
            ("turn_delay_ms", turn_delay_ms.is_some()),
            ("turn_delay_ratio", turn_delay_ratio.is_some()),
            ("block_size", block_size.is_some()),
            ("synthesis", synthesis.is_some()),
            ("graph", graph.is_some()),
            (
                "trace_session_sample_ratio",
                trace_session_sample_ratio.is_some(),
            ),
            (
                "inter_turn_delay_cap_seconds",
                inter_turn_delay_cap_seconds.is_some(),
            ),
            (
                "weka_nested_timestamp_basis",
                weka_nested_timestamp_basis.is_some(),
            ),
            (
                "max_idle_gap_cap_seconds",
                max_idle_gap_cap_seconds.is_some(),
            ),
            ("replay_speedup", replay_speedup.is_some()),
            ("open_loop_replay", open_loop_replay.is_some()),
            ("open_loop_strict", open_loop_strict.is_some()),
            ("omit_kv_hints", omit_kv_hints.is_some()),
            ("force_min_tokens", force_min_tokens.is_some()),
            ("prefetch_media_urls", prefetch_media_urls),
            ("cache_bust", cache_bust.is_some()),
            ("ignore_trace_delays", ignore_trace_delays.is_some()),
            (
                "end_conversation_on_truncation",
                end_conversation_on_truncation.is_some(),
            ),
        ];
        let refused: Vec<&str> = authored_settings
            .iter()
            .filter(|(_, is_authored)| *is_authored)
            .map(|(name, _)| *name)
            .collect();
        ensure!(
            refused.is_empty(),
            "an agent_tasks dataset takes only `type`, `path` (the instructions JSONL) and \
             `name`; refused: {}",
            refused.join(", ")
        );
        let path = path.ok_or_else(|| {
            anyhow!("an agent_tasks dataset requires `path`: the instructions JSONL")
        })?;
        return Ok(Dataset::AgentTasks(
            aiperf_core::config::model::dataset::AgentTasksDataset {
                source: aiperf_core::config::model::dataset::AgentTaskSource {
                    instructions: std::path::PathBuf::from(path),
                },
            },
        ));
    }

    if dataset_type.as_deref() == Some("public") {
        ensure!(
            path.is_none() && records.is_none(),
            "public Config-v2 dataset rejects file path/records fields"
        );
        // The oracle's PublicDataset is `extra="forbid"` with no `isl`
        // field; the dataset-level shorthand is synthetic-only.
        ensure!(
            isl.is_none(),
            "public Config-v2 dataset rejects dataset-level isl (a synthetic prompts shorthand)"
        );
        ensure!(
            prompt_batch_size.is_none()
                && image_batch_size.is_none()
                && audio_batch_size.is_none()
                && video_batch_size.is_none()
                && images.is_none()
                && audio.is_none()
                && video.is_none()
                && prefix_prompts.is_none()
                && turns.is_none()
                && turn_delay_ms.is_none()
                && turn_delay_ratio.is_none()
                && block_size.is_none()
                && graph.is_none(),
            "public Config-v2 dataset rejects synthetic/file-only media, prefix, turn, block-size, and graph fields"
        );
        let prompt_corpus = prompts
            .map(|value| {
                ensure!(
                    !value.has_synthetic_fields() && value.batch_size.is_none(),
                    "public Config-v2 prompts accepts only corpus"
                );
                Ok(value.corpus)
            })
            .transpose()?
            .flatten();
        ensure!(
            trace_session_sample_ratio.is_none()
                && max_idle_gap_cap_seconds.is_none()
                && replay_speedup.is_none()
                && open_loop_replay.is_none()
                && open_loop_strict.is_none()
                && omit_kv_hints.is_none()
                && force_min_tokens.is_none(),
            "Baseten replay options are only valid for file format baseten_trace"
        );
        // The native generic Hugging Face source (no catalog entry) keeps
        // `--dataset-filter`/`filters` as its loader-option channel; a
        // catalog public dataset mirrors the oracle's filter-support refusal.
        let generic_hf_source = match origin {
            DatasetOrigin::Cli(carry) => carry.generic_hf_source,
            DatasetOrigin::Document { .. } => source.is_some(),
        };
        let (name, format, mut source, mut options) = match origin {
            // The CLI fill ran the catalog/flag reconciliation with the CLI
            // spellings and messages (the retired `public_dataset_from_args`);
            // the document-only reconciliation is gated off and the fill's
            // carries are trusted.
            DatasetOrigin::Cli(carry) => {
                let name =
                    dataset.context("public Config-v2 dataset requires dataset or source")?;
                let format = format.context("a CLI public dataset fill carries its format")?;
                let source = carry
                    .public_source
                    .clone()
                    .context("a CLI public dataset fill carries its source")?;
                (name, format, source, authored_options.clone())
            }
            DatasetOrigin::Document { .. } => {
                if let Some(source) = source {
                    ensure!(
                        hf_subset.is_none()
                            && hf_weka_dataset.is_none()
                            && hf_mooncake_dataset.is_none()
                            && hf_mooncake_split.is_none()
                            && mooncake_trace_to_hf_mapping.is_empty(),
                        "generic public source rejects catalog-only hf_subset, hf_weka_dataset, \
                         hf_mooncake_dataset, hf_mooncake_split, and mooncake_trace_to_hf_mapping"
                    );
                    let parts = source.into_parts()?;
                    if let Some(name) = &dataset {
                        ensure!(
                            name == &parts.identity,
                            "generic public dataset name {name:?} must match source dataset {:?}",
                            parts.identity
                        );
                    }
                    if let (Some(authored), Some(source)) = (&format, &parts.format) {
                        ensure!(
                            authored == source,
                            "generic public dataset format {authored:?} conflicts with source format {source:?}"
                        );
                    }
                    let format = format
                        .or_else(|| parts.format.clone())
                        .unwrap_or_else(|| "hf".to_owned());
                    let mut options = authored_options;
                    lower_config_public_source_options(&format, &parts, &mut options)?;
                    (
                        dataset.unwrap_or(parts.identity),
                        format,
                        parts.source,
                        options,
                    )
                } else {
                    ensure!(
                        authored_options.is_empty(),
                        "public Config-v2 options require an explicit source"
                    );
                    // `name` is also the concise catalog selector when no
                    // explicit dataset/source is supplied. An explicit dataset
                    // keeps name's existing plan-identity meaning.
                    let name = dataset
                        .or_else(|| entry_name.clone())
                        .context("public Config-v2 dataset requires dataset or source")?;
                    // Aliases normalize like the oracle's enum parse; the stored name
                    // is the canonical catalog key (weka_hf stays a pairing-only
                    // special case, never a catalog entry).
                    let (name, format, source, options) =
                        if aiperf_core::config::model::public_catalog::normalize_name(&name)
                            == "weka_hf"
                        {
                            let repository = hf_weka_dataset
                                .context("public dataset weka_hf requires hf_weka_dataset")?;
                            ensure_mooncake_hf_scope(
                                hf_mooncake_dataset.is_some(),
                                hf_mooncake_split.is_some(),
                                !mooncake_trace_to_hf_mapping.is_empty(),
                            )?;
                            (
                                "weka_hf".to_owned(),
                                "weka_trace".to_owned(),
                                serde_json::json!({
                                    "type":"hugging_face", "dataset":repository, "subset":"default", "split":"train"
                                }),
                                serde_json::Map::new(),
                            )
                        } else if aiperf_core::config::model::public_catalog::normalize_name(&name)
                            == "mooncake_hf"
                        {
                            let repository = hf_mooncake_dataset.context(
                                "dataset mooncake_hf (--public-dataset mooncake_hf) requires a \
                                 non-empty hf_mooncake_dataset (--hf-mooncake-dataset) HuggingFace repo",
                            )?;
                            let repository = repository.trim().to_owned();
                            // The oracle strips the repo and folds "absent" and
                            // "blank" into one refusal, so a whitespace-only
                            // value reports the same message.
                            ensure!(
                                !repository.is_empty(),
                                "dataset mooncake_hf (--public-dataset mooncake_hf) requires a \
                                 non-empty hf_mooncake_dataset (--hf-mooncake-dataset) HuggingFace repo"
                            );
                            ensure!(
                                hf_weka_dataset.is_none(),
                                "hf_weka_dataset is only valid for public dataset weka_hf"
                            );
                            let split = hf_mooncake_split.unwrap_or_else(|| "test".to_owned());
                            ensure!(
                                !split.trim().is_empty(),
                                "hf_mooncake_split must not be blank"
                            );
                            (
                                "mooncake_hf".to_owned(),
                                "mooncake_hf".to_owned(),
                                serde_json::json!({
                                    "type":"hugging_face", "dataset":repository, "subset":"default", "split":split
                                }),
                                mooncake_mapping_options(&mooncake_trace_to_hf_mapping)?,
                            )
                        } else {
                            ensure!(
                                hf_weka_dataset.is_none(),
                                "hf_weka_dataset is only valid for public dataset weka_hf"
                            );
                            ensure_mooncake_hf_scope(
                                hf_mooncake_dataset.is_some(),
                                hf_mooncake_split.is_some(),
                                !mooncake_trace_to_hf_mapping.is_empty(),
                            )?;
                            let (canonical, meta) =
                                aiperf_core::config::model::public_catalog::lookup_entry(&name)
                                    .with_context(|| format!("unknown public dataset {name}"))?;
                            (
                                canonical.to_owned(),
                                meta.format.clone(),
                                meta.source.clone(),
                                meta.options.clone(),
                            )
                        };
                    (name, format, source, options)
                }
            }
        };
        if let Some(subset) = &hf_subset {
            // Same authored-subset rejection as the CLI flag path: the
            // h_cua_perf corpus has no subset dimension.
            ensure!(
                !is_h_cua_perf_format(&format),
                "hf_subset {subset:?} is invalid for public dataset h_cua_perf: \
                 Hcompany/h_cua_perf has no subsets; remove hf_subset"
            );
            if !aiperf_core::config::model::public_catalog::is_hub_file_source(&source) {
                let object = source
                    .as_object_mut()
                    .context("hf_subset requires a HuggingFace public dataset")?;
                ensure!(
                    object.get("type").and_then(Value::as_str) == Some("hugging_face"),
                    "hf_subset requires a HuggingFace public dataset"
                );
                object.insert("subset".to_owned(), Value::String(subset.clone()));
            }
        }
        // A single-file catalog source names its file from the subset; the
        // CLI fill already resolved it, so only the catalog shape remains here.
        if aiperf_core::config::model::public_catalog::is_hub_file_source(&source)
            && source.get("path_template").is_some()
        {
            source = aiperf_core::config::model::public_catalog::resolve_hub_file_source(
                &name,
                &source,
                hf_subset.as_deref(),
            )
            .map_err(anyhow::Error::msg)?;
        }
        // A filter the selected loader cannot apply must fail closed: the
        // oracle refuses `--dataset-filter` for a public loader whose
        // constructor does not declare a `filters` parameter.
        // Without this, the filter
        // would be merged into the loader options bag and silently dropped,
        // benchmarking the unfiltered dataset. The CLI fill records its
        // authored filter keys on the carry (they are indistinguishable from
        // loader options once merged); the Config-v2 document authors the
        // `filters` bag directly. The native generic `--hf-dataset`/`source:`
        // surface is exempt: it has no oracle counterpart and documents
        // `--dataset-filter key=value` as a loader-option channel.
        //
        // This is the loader-level admission rule only: key-level validation
        // stays with each admitted format's loader, whose filter model is the
        // oracle's `extra="forbid"` (`h_cua_perf` rejects an unknown key with
        // the supported-key list in `HCuaPerfFilters::parse`).
        let has_authored_filter = match cli_carry {
            Some(carry) => !carry.filter_keys.is_empty(),
            None => !filters.is_empty(),
        };
        ensure!(
            generic_hf_source || !has_authored_filter || format_accepts_dataset_filters(&format),
            "Public dataset {name:?} does not support --dataset-filter"
        );
        for (key, value) in filters {
            ensure!(
                !options.contains_key(&key),
                "duplicate public dataset filter key {key}"
            );
            options.insert(key, Value::String(value));
        }
        if let Some(value) = inter_turn_delay_cap_seconds {
            ensure!(
                format == "weka_trace" || is_h_cua_perf_format(&format),
                "inter_turn_delay_cap_seconds requires public Weka or H CUA Perf replay"
            );
            options.insert(
                "inter_turn_delay_cap_seconds".to_owned(),
                Value::from(value),
            );
        }
        let synthesis = lower_config_synthesis(synthesis, has_trajectory_window, Some(&format))?;
        return Ok(Dataset::Public(PublicDataset {
            system_prompt,
            context_mode,
            osl: osl.map(ConfigDistribution::into_distribution),
            name,
            format,
            source,
            options,
            weka_nested_timestamp_basis,
            sampling: Sampling(sampling.unwrap_or_else(|| "sequential".to_owned())),
            entries,
            entries_explicit: match origin {
                DatasetOrigin::Cli(carry) => carry.entries_explicit,
                // An authored `entries` in a Config-v2 dataset block names the
                // count on purpose — the oracle's `_resolve_entries_explicit`
                // promotion.
                DatasetOrigin::Document { .. } => entries.map(|_| true),
            },
            random_seed,
            prompts: prompt_corpus.map(|corpus| {
                aiperf_core::config::model::dataset::PromptSelection {
                    corpus: Some(corpus),
                }
            }),
            synthesis,
            cache_bust,
            prefetch_media_urls,
            end_conversation_on_truncation,
        }));
    }
    if dataset_type.as_deref() == Some("file") {
        ensure!(
            dataset.is_none()
                && source.is_none()
                && hf_subset.is_none()
                && hf_weka_dataset.is_none()
                && hf_mooncake_dataset.is_none()
                && hf_mooncake_split.is_none()
                && mooncake_trace_to_hf_mapping.is_empty()
                && filters.is_empty()
                // The CLI file fill carries its options bag (the block-size
                // and random_pool batch flags) on the item; the document
                // grammar rejects file-level options.
                && (cli_carry.is_some() || authored_options.is_empty()),
            "file Config-v2 dataset rejects public dataset selectors"
        );
        // `mooncake_hf` is a catalog entry, but its loader is source-agnostic:
        // it reads a local path through `load_public_rows`'s
        // `jsonl_or_json_rows` branch, and the engine already accepts it as a
        // file trace-synthesis format
        // (the `aiperf-workloads` dataset builders), so the file form is
        // accepted. The replay gates that a catalog `mooncake_hf` gets are
        // applied to the file form too (`validate_hf_mooncake_replay`).
        ensure!(
            prefix_prompts.is_none()
                && turns.is_none()
                && turn_delay_ms.is_none()
                && turn_delay_ratio.is_none(),
            "file Config-v2 dataset rejects synthetic prefix and turn fields"
        );
        // The oracle's FileDataset is `extra="forbid"` with no `isl` field.
        ensure!(
            isl.is_none(),
            "file Config-v2 dataset rejects dataset-level isl (a synthetic prompts shorthand)"
        );
        // The oracle's FileDataset is `extra="forbid"` with no `isl` field:
        // the synthetic prompts shorthand is refused by name here.
        ensure!(
            isl.is_none(),
            "file Config-v2 dataset rejects dataset-level isl (a synthetic prompts shorthand)"
        );
        let is_random_pool = format.as_deref() == Some("random_pool");
        ensure!(
            images
                .as_ref()
                .is_none_or(|value| !value.has_non_batch_fields())
                && audio
                    .as_ref()
                    .is_none_or(|value| !value.has_non_batch_fields())
                && video
                    .as_ref()
                    .is_none_or(|value| !value.has_non_batch_fields()),
            "file Config-v2 dataset rejects synthetic media shaping fields"
        );
        let prompt_corpus = prompts
            .map(|value| {
                ensure!(
                    !value.has_synthetic_fields(),
                    "file Config-v2 prompts accepts only corpus and random_pool batchSize"
                );
                Ok(value.corpus)
            })
            .transpose()?
            .flatten();
        let any_batch = prompt_batch_size.is_some()
            || image_batch_size.is_some()
            || audio_batch_size.is_some()
            || video_batch_size.is_some();
        ensure!(
            !any_batch || is_random_pool,
            "file media/text batch sizes require format random_pool"
        );
        ensure!(
            block_size.is_none()
                || crate::dataset::loaders::format_resolution::file_dataset_supports_authored_block_size(
                    format.as_deref(),
                ),
            "file block_size requires random_pool or a hash-id trace format"
        );
        // The CLI fill's options bag (block-size and random_pool batch
        // flags) is the base; the document item builds the bag from its
        // structured fields.
        let mut options = match origin {
            DatasetOrigin::Cli(_) => authored_options.clone(),
            DatasetOrigin::Document { .. } => serde_json::Map::new(),
        };
        for (key, value) in [
            ("text_batch_size", prompt_batch_size),
            ("image_batch_size", image_batch_size),
            ("audio_batch_size", audio_batch_size),
            ("video_batch_size", video_batch_size),
            ("block_size", block_size),
        ] {
            if let Some(value) = value {
                options.insert(key.to_owned(), Value::from(value));
            }
        }
        for (key, value) in [
            ("trace_session_sample_ratio", trace_session_sample_ratio),
            ("inter_turn_delay_cap_seconds", inter_turn_delay_cap_seconds),
            ("max_idle_gap_cap_seconds", max_idle_gap_cap_seconds),
            ("replay_speedup", replay_speedup),
        ] {
            if let Some(value) = value {
                options.insert(key.to_owned(), Value::from(value));
            }
        }
        ensure!(
            !(open_loop_strict == Some(true) && open_loop_replay == Some(false)),
            "open_loop_strict requires open_loop_replay"
        );
        for (key, value) in [
            ("open_loop_replay", open_loop_replay),
            ("open_loop_strict", open_loop_strict),
            ("omit_kv_hints", omit_kv_hints),
            ("force_min_tokens", force_min_tokens),
        ] {
            if let Some(value) = value {
                options.insert(key.to_owned(), Value::Bool(value));
            }
        }
        let has_baseten_options = trace_session_sample_ratio.is_some()
            || max_idle_gap_cap_seconds.is_some()
            || replay_speedup.is_some()
            || open_loop_replay.is_some()
            || open_loop_strict.is_some()
            || omit_kv_hints.is_some()
            || force_min_tokens.is_some();
        // An omitted format is structural auto-detection, not an incompatible
        // selection. Keep replay options for the registry-selected loader;
        // only a known, different explicit format is refused here.
        ensure!(
            !has_baseten_options
                || format
                    .as_deref()
                    .is_none_or(|format| format == "baseten_trace"),
            "Baseten replay options require file format baseten_trace"
        );
        let synthesis =
            lower_config_synthesis(synthesis, has_trajectory_window, format.as_deref())?;
        return Ok(Dataset::File(FileDataset {
            system_prompt,
            context_mode,
            format,
            weka_nested_timestamp_basis,
            sampling: Sampling(sampling.unwrap_or_else(|| "sequential".to_owned())),
            options,
            path,
            resolved_version: None,
            resolved_sha256: None,
            entries,
            random_seed,
            osl: osl.map(ConfigDistribution::into_distribution),
            prompts: prompt_corpus.map(|corpus| {
                aiperf_core::config::model::dataset::PromptSelection {
                    corpus: Some(corpus),
                }
            }),
            // The canonical leaf retains the exact authored text; the model
            // carries it through unchanged (wide recorded ids keep every digit).
            records,
            synthesis,
            // The CLI fill carries the agent_recording graph constructor's
            // result (the document grammar authors the typed `graph` block).
            graph: match origin {
                DatasetOrigin::Cli(carry) => carry.file_graph.clone(),
                DatasetOrigin::Document { .. } => graph.map(ConfigRecordedAgentGraph::into_model),
            },
            cache_bust,
            prefetch_media_urls,
            end_conversation_on_truncation,
        }));
    }
    ensure!(
        dataset_type
            .as_deref()
            .is_none_or(|value| value == "synthetic"),
        "native Config-v2 profile does not support this dataset type"
    );
    ensure!(
        dataset.is_none()
            && source.is_none()
            && authored_options.is_empty()
            && hf_subset.is_none()
            && hf_weka_dataset.is_none()
            && hf_mooncake_dataset.is_none()
            && hf_mooncake_split.is_none()
            && mooncake_trace_to_hf_mapping.is_empty()
            && filters.is_empty()
            && format.is_none()
            && path.is_none()
            && records.is_none(),
        "public dataset selectors require type: public"
    );
    ensure!(
        trace_session_sample_ratio.is_none()
            && inter_turn_delay_cap_seconds.is_none()
            && max_idle_gap_cap_seconds.is_none()
            && replay_speedup.is_none()
            && open_loop_replay.is_none()
            && open_loop_strict.is_none()
            && omit_kv_hints.is_none()
            && force_min_tokens.is_none(),
        "replay options require a file/public dataset"
    );
    ensure!(
        weka_nested_timestamp_basis.is_none(),
        "weka_nested_timestamp_basis requires a file or public Weka dataset"
    );
    ensure!(
        !prefetch_media_urls,
        "prefetch_media_urls requires a file/public dataset"
    );
    ensure!(
        synthesis.is_none() && graph.is_none(),
        "synthetic Config-v2 dataset rejects trace synthesis and graph fields"
    );
    ensure!(
        cache_bust.is_none(),
        "synthetic Config-v2 dataset authors cacheBust under prompts.cacheBust, not dataset-level cacheBust"
    );
    // Oracle `_hoist_synthetic_prompt_fields` and
    // `SyntheticDataset._hoist_isl_osl_shortcuts` (for direct model validation):
    // dataset-level `isl`/`osl` are shorthand
    // siblings for the `prompts` members; an authored `prompts.isl`/`osl`
    // member wins over the shorthand, and the shorthand alone creates the
    // section. Without any shorthand an absent section takes the oracle's
    // text-disabled default below.
    let mut prompts = prompts;
    if isl.is_some() || osl.is_some() {
        let section = prompts.get_or_insert_with(ConfigPrompts::default);
        if section.isl.is_none() {
            section.isl = isl;
        }
        if section.osl.is_none() {
            section.osl = osl;
        }
    }
    // Oracle `SyntheticDataset.prompts` and `PromptConfig.isl` both default to
    // `None`. Its composer reads either absence as `_include_prompt = False`
    // in the Python oracle: text generation is off, the prompt batch size is
    // the canonical 1, and any authored media modality still builds turns. The
    // canonical wire requires
    // `prompts.isl`, so lower a missing block or missing ISL to a fixed zero —
    // exactly the disabled shape `--isl 0` authors.
    let prompts = prompts.unwrap_or_default();
    // The oracle's gate reads `prompts.isl` alone, even when a
    // `sequence_distribution` is authored: a distribution supplies per-request
    // lengths but does not enable text, so an absent ISL lowers to the same
    // fixed zero with or without one (a distribution-only document without
    // media is refused at composition, as in the oracle). osl stays optional
    // like the oracle's `PromptConfig.osl` (an unset output length leaves it
    // to the server).
    let isl = prompts.isl.unwrap_or(ConfigDistribution::Scalar(0.0));
    let osl = prompts.osl;
    let mut dataset = default_dataset();
    let Dataset::Synthetic(value) = &mut dataset else {
        bail!("the default dataset is not synthetic");
    };
    if entries.is_some() {
        value.entries = entries;
    }
    value.random_seed = random_seed;
    value.system_prompt = system_prompt;
    value.context_mode = context_mode;
    if let Some(sampling) = sampling {
        value.sampling = Sampling(sampling);
    }
    value.prompts.isl = isl.into_distribution();
    if let Some(osl) = osl {
        value.prompts.osl = Some(osl.into_distribution());
    }
    if let Some(batch_size) = prompt_batch_size {
        value.prompts.batch_size = batch_size;
    }
    ensure!(
        !(block_size.is_some() && prompts.block_size.is_some()),
        "synthetic Config-v2 blockSize conflicts with prompts.blockSize"
    );
    value.prompts.block_size = block_size.or(prompts.block_size);
    value.prompts.corpus = prompts.corpus;
    value.prompts.sequence_distribution = prompts
        .sequence_distribution
        .map(|entries| {
            entries
                .into_iter()
                .map(ConfigSeqDistEntry::into_entry)
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    value.prompts.random_range_ratio = prompts.random_range_ratio;
    value.prompts.prefix_reuse_fraction = prompts.prefix_reuse_fraction;
    value.prompts.prefix_reuse_ratio = prompts.prefix_reuse_ratio;
    value.prompts.cache_bust = prompts.cache_bust;
    if let Some(style) = prompts.random_corpus_style {
        value.prompts.random_corpus_style = style;
    }
    value.prefix_prompts = prefix_prompts.map(ConfigPrefixPrompts::into_wire);
    if let Some(images) = &images {
        images.batch_size.ensure_synthetic_not_null("images")?;
    }
    value.images = (images.is_some() || image_batch_size.is_some()).then(|| {
        let mut value = images.unwrap_or_default();
        value.batch_size = image_batch_size.into();
        value.into_image_spec()
    });
    if let Some(audio) = &audio {
        audio.batch_size.ensure_synthetic_not_null("audio")?;
        audio.validate()?;
    }
    value.audio = (audio.is_some() || audio_batch_size.is_some()).then(|| {
        let mut value = audio.unwrap_or_default();
        value.batch_size = audio_batch_size.into();
        value.into_audio_spec()
    });
    if let Some(video) = &video {
        video.batch_size.ensure_synthetic_not_null("video")?;
    }
    value.video = (video.is_some() || video_batch_size.is_some()).then(|| {
        let mut value = video.unwrap_or_default();
        value.batch_size = video_batch_size.into();
        value.into_video_spec()
    });
    value.turns = turns.map(ConfigDistribution::into_distribution);
    value.turn_delay_ms = turn_delay_ms.map(ConfigDistribution::into_distribution);
    value.end_conversation_on_truncation = end_conversation_on_truncation;
    if let Some(ratio) = turn_delay_ratio {
        value.turn_delay_ratio = ratio;
    }
    Ok(dataset)
}

pub(crate) fn merge_config_batch_size(
    label: &str,
    top_level: Option<u32>,
    nested: Option<u32>,
) -> Result<Option<u32>> {
    ensure!(
        !(top_level.is_some() && nested.is_some()),
        "Config-v2 {label} is authored at both the dataset and nested media owner"
    );
    Ok(top_level.or(nested))
}

/// The CLI layer of the dataset owner: every declared dataset CLI surface's
/// field operation folded into one per-field item (the `datasets[]` item),
/// the compile-time evidence its lowering reads, and its position among the
/// owner's other operations (environment overlays precede it; static
/// coordinates follow it).
#[derive(Clone, Debug, Default)]
pub(crate) struct DatasetCliLayer {
    pub(crate) item: PartialDataset,
    /// `None` when no CLI dataset layer was compiled.
    pub(crate) context: Option<DatasetCliContext>,
    pub(crate) position: usize,
    /// The layer's file reads, resolved once at compile time
    /// ([`DatasetCliLayer::resolve_file_reads`]) so every later
    /// materialization (each sweep coordinate included) replays them
    /// instead of re-reading the filesystem.
    pub(crate) resolved: Option<ResolvedCliDatasetReads>,
}

/// The CLI dataset layer's file reads as the CLI fill consumes them: the
/// `--system-prompt-file` content (`None` when the flag is absent) and the
/// canonical `--input-file` path (`None` when the authored path keeps its
/// authored form, as the recorded-agent formats require).
#[derive(Clone, Debug)]
pub struct ResolvedCliDatasetReads {
    pub(crate) system_prompt: Option<String>,
    pub(crate) input_path: Option<String>,
}

/// Evidence the CLI dataset lowering needs beyond the authored fields: the
/// other owners' values it reads and the current coordinate's dataset selection.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DatasetCliContext {
    /// The run is authored by a Config v2 document (which may author
    /// `dataset_streams` instead of a finite dataset): the layer then lowers
    /// to sparse overlays instead of building the dataset item.
    pub document_authored: bool,
    pub random_seed: Option<Option<u64>>,
    pub uuid_and_strip: bool,
    pub request_count: Option<Vec<u64>>,
    pub num_conversations: Option<Vec<u32>>,
    /// The selected Config-v2 file's effective format is `random_pool`,
    /// including source-bound discovery without rewriting authored fields.
    pub config_random_pool: bool,
    pub selected_file: bool,
    pub selected_public: bool,
    pub selected_trace_synthesis: bool,
    pub selected_sampler_trace: bool,
}

/// How much of the CLI dataset layer to lower. Compilation previews the
/// stages where the hand builders once ran, so each authoring error keeps its
/// first-error position; materialization lowers `All`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DatasetLayerStage {
    /// The sparse field overlays (and, without an authored dataset, their
    /// provenance-only fold).
    Overlays,
    /// Plus the CLI-built dataset item and its rankings.
    Builder,
    /// Plus the recorded-agent graph, replay, trace-synthesis, and file
    /// option groups.
    All,
}

impl DatasetCliLayer {
    /// Recompute facts that depend on the coordinate's authored dataset while
    /// preserving the CLI fragment and the other compile-time evidence. A
    /// reused base context must not route one coordinate with another
    /// coordinate's file, public, trace-synthesis, or random-pool policy.
    /// The plan supplies discovery only after matching its exact source and
    /// folding replacements; it is effective policy, not an authored flag.
    pub(crate) fn recompute_coordinate_context(
        &mut self,
        datasets: &[Dataset],
        resolved_remote_format: Option<&str>,
    ) {
        let args = self.item.cli_args();
        let Some(context) = self.context.as_mut() else {
            return;
        };
        let selects_public_dataset = args.public_dataset.is_some()
            || args.hf_weka_dataset.is_some()
            || args.hf_mooncake_dataset.is_some()
            || args.hf_dataset.is_some();
        let cli_selects_dataset = args.input_file.is_some() || selects_public_dataset;
        let selected_cli_format = selected_cli_file_format(&args);
        let selected_public_name = if selects_public_dataset {
            args.hf_dataset
                .as_deref()
                .or(args.public_dataset.as_deref())
                .or(args.hf_weka_dataset.as_ref().map(|_| "weka_hf"))
                .or(args.hf_mooncake_dataset.as_ref().map(|_| "mooncake_hf"))
        } else if args.input_file.is_none() {
            match datasets {
                [Dataset::Public(dataset)] => Some(dataset.name.as_str()),
                _ => None,
            }
        } else {
            None
        };
        // The substring heuristic identifies catalog entries, not an arbitrary
        // Hugging Face repository whose name happens to contain "weka".
        let selected_public_name_is_weka = args.hf_dataset.is_none()
            && selected_public_name.is_some_and(|name| name.to_lowercase().contains("weka"));
        let config_file_format = match datasets {
            [Dataset::File(dataset)] => dataset.format.as_deref().or(resolved_remote_format),
            _ => None,
        };
        let config_has_trace_synthesis_dataset =
            !cli_selects_dataset && config_file_format.is_some_and(supports_trace_synthesis);

        context.config_random_pool =
            !cli_selects_dataset && config_file_format == Some("random_pool");
        context.selected_file = args.input_file.is_some()
            || (!cli_selects_dataset && matches!(datasets, [Dataset::File(_)]));
        context.selected_public = selects_public_dataset
            || (!cli_selects_dataset && matches!(datasets, [Dataset::Public(_)]));
        context.selected_trace_synthesis = (args.input_file.is_some()
            && selected_cli_format.is_some_and(supports_trace_synthesis))
            || config_has_trace_synthesis_dataset
            || selected_public_name_is_weka;
        context.selected_sampler_trace = selected_cli_format.is_some_and(supports_trace_synthesis)
            || config_has_trace_synthesis_dataset
            || selected_public_name_is_weka;
    }

    /// Whether this coordinate's dataset owns a source-paced generated-agent
    /// plan. An explicit CLI input replaces the document's dataset selection.
    pub(crate) fn source_paced_dataset(
        &self,
        datasets: &[Dataset],
        resolved_remote_format: Option<&str>,
    ) -> bool {
        let args = self.item.cli_args();
        if args.input_file.is_some() {
            selected_cli_file_format(&args) == Some("generated_agent")
        } else if args.public_dataset.is_some()
            || args.hf_weka_dataset.is_some()
            || args.hf_mooncake_dataset.is_some()
            || args.hf_dataset.is_some()
        {
            false
        } else {
            datasets.iter().any(|dataset| {
                matches!(
                    dataset,
                    Dataset::File(file)
                        if file.format.as_deref().or(resolved_remote_format) == Some("generated_agent")
                )
            })
        }
    }

    /// Whether the lowered layer authors `--use-think-time-only` (only a file
    /// or public dataset selection lowers the trace-synthesis group).
    pub(crate) fn authors_think_time_only(&self) -> bool {
        self.context
            .as_ref()
            .is_some_and(|context| context.selected_file || context.selected_public)
            && self.item.use_think_time_only.explicit() == Some(&true)
    }

    /// Whether lowering builds the dataset item from the CLI surfaces (a run
    /// with no Config v2 document).
    pub(crate) fn builds_dataset(&self) -> bool {
        self.context
            .as_ref()
            .is_some_and(|context| !context.document_authored)
    }

    /// Resolve the layer's file reads once, at compile time, for
    /// [`DatasetCliLayer::resolved`]. Prompt overlays consume their file from
    /// the first stage, including for Config-v2 datasets. Other reads occur
    /// for a file/public selection or the CLI-built item from the builder
    /// stage on. `None` means nothing would be read at this stage.
    pub(crate) fn resolve_file_reads(
        &self,
        stage: DatasetLayerStage,
    ) -> Result<Option<ResolvedCliDatasetReads>> {
        let args = self.item.cli_args();
        let selects_file_or_public = args.input_file.is_some()
            || args.public_dataset.is_some()
            || args.hf_weka_dataset.is_some()
            || args.hf_mooncake_dataset.is_some()
            || args.hf_dataset.is_some();
        let builds = self.builds_dataset() && stage >= DatasetLayerStage::Builder;
        if !selects_file_or_public && !builds && args.system_prompt_file.is_none() {
            return Ok(None);
        }
        let system_prompt = match (args.system_prompt.is_some(), &args.system_prompt_file) {
            (true, Some(_)) => bail!("--system-prompt conflicts with --system-prompt-file"),
            (_, Some(path)) => Some(read_system_prompt_file(path)?),
            _ => None,
        };
        let input_path = match &args.input_file {
            // A remote reference is not a local path: canonicalizing it would
            // fail on a file that never exists locally. It reaches the engine
            // as authored and is materialized there. Both remote-reference
            // owners are consulted.
            Some(path)
                if !keeps_authored_input_path(selected_cli_file_format(&args))
                    && !is_remote_input_path(path)
                    && !crate::dataset::remote_ref::is_remote_ref_path(path) =>
            {
                Some(
                    std::fs::canonicalize(path)
                        .with_context(|| format!("resolve input dataset {}", path.display()))?
                        .to_str()
                        .context("native input dataset path must be UTF-8")?
                        .to_owned(),
                )
            }
            _ => None,
        };
        Ok(Some(ResolvedCliDatasetReads {
            system_prompt,
            input_path,
        }))
    }
}

/// Lower the CLI dataset layer: the dataset owner's CLI defaulting policy.
/// Against an authored dataset (`config_authored`) the layer becomes sparse
/// field overlays; without one it builds the dataset item from the CLI
/// surfaces. The recorded-agent graph, replay, trace-synthesis, and file
/// option groups follow when the compile-time selection admits them. The
/// provenance of every authored CLI field is captured either way.
///
/// Returns the overlays to splice at the layer's position.
///
/// `authored_media_batch` is the document's per-item media batch-size presence,
/// parallel to `datasets`; the implicit media batch reads it because the
/// lowered dataset cannot separate an omitted `batchSize` from an explicit `0`
/// (see [`AuthoredMediaBatch`]).
pub(crate) fn lower_cli_datasets(
    datasets: &mut Vec<Dataset>,
    config_authored: bool,
    cli: &DatasetCliLayer,
    stage: DatasetLayerStage,
    provenance: Option<&mut std::collections::BTreeSet<String>>,
    authored_media_batch: &[AuthoredMediaBatch],
) -> Result<Vec<SelectedDatasetOverlay>> {
    let Some(context) = &cli.context else {
        return Ok(Vec::new());
    };
    let config_authored = config_authored || context.document_authored;
    let args = DatasetLoweringArgs {
        canonical_dataset: cli.item.cli_args(),
        random_seed: context.random_seed,
        uuid_and_strip: context.uuid_and_strip,
        request_count: context.request_count.clone(),
        num_conversations: context.num_conversations.clone(),
        resolved: cli.resolved.clone(),
    };
    let mut captured = Vec::new();
    let mut overlays = Vec::new();
    if config_authored {
        push_cli_dataset_overlays(&mut overlays, &args, context.config_random_pool)?;
        // `push_implicit_media_batch_overlays` targets the single authored
        // dataset, so its presence bit is the first item's.
        push_implicit_media_batch_overlays(
            &mut overlays,
            &args,
            datasets,
            authored_media_batch.first().copied().unwrap_or_default(),
        );
    } else {
        // CLI execution fills are default-filled; reuse the sparse field
        // folds for authorship only so explicit defaults remain
        // distinguishable.
        push_cli_dataset_overlays(&mut captured, &args, false)?;
    }
    if !config_authored && stage >= DatasetLayerStage::Builder {
        *datasets = vec![lower_cli_dataset_item(&args)?];
        // The wholesale CLI fill authors no rankings sub-table, so
        // the six `--rankings-*` flags ride on as the same sparse field-wise
        // overlay the config path applies. Routing them through
        // `DatasetOverlay::SyntheticRankings` keeps the flag-only journey on
        // the identical materialization arm — including its seeded-defaults
        // divergence — instead of dropping the flags silently.
        // The pinned oracle wires the same flags in flag-only mode
        // via `_attach_subtables`/`_build_rankings` (ai-dynamo/aiperf @
        // 62510dc2b).
        if let Some(rankings) = rankings_flag_overlay(&args) {
            overlays.push(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                selector: DatasetSelector::Only,
                overlay: DatasetOverlay::SyntheticRankings(rankings),
            }));
        }
    }
    if stage == DatasetLayerStage::All {
        if has_recorded_agent_graph_flags(&args.canonical_dataset) {
            apply_recorded_agent_graph_overlays(&mut overlays, &args)?;
        }
        if context.selected_file || context.selected_public {
            if let Some(value) = args.canonical_dataset.inter_turn_delay_cap_seconds {
                overlays.push(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    selector: DatasetSelector::Only,
                    overlay: DatasetOverlay::InterTurnDelayCapSeconds(value),
                }));
            }
            if let Some(value) = args.canonical_dataset.weka_nested_timestamp_basis.clone() {
                overlays.push(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    selector: DatasetSelector::Only,
                    overlay: DatasetOverlay::WekaNestedTimestampBasis(value),
                }));
            }
            apply_trace_synthesis_overlays(
                &mut overlays,
                &args,
                context.selected_trace_synthesis,
                context.selected_sampler_trace,
            )?;
        }
        if context.selected_file {
            apply_file_option_overlays(&mut overlays, &args);
        }
    }
    if let Some(fields) = provenance {
        capture_cli_dataset_fields(fields, cli, config_authored, &args, &captured, &overlays);
    }
    overlays
        .into_iter()
        .map(|overlay| match overlay {
            CanonicalOverlay::Dataset(selected) => Ok(selected),
            other => Err(anyhow!(
                "the CLI dataset layer emits dataset overlays only; got {other:?}"
            )),
        })
        .collect()
}

/// Capture the CLI dataset layer's authored wire paths: the
/// emitted overlays report their own paths
/// ([`crate::resolve::options::input_config_provenance::capture_overlay`]); the folded item's
/// declared `wire` leaves cover what the dataset constructor consumes without
/// re-emitting an overlay (the selection and HF companions). A CLI-built
/// dataset also authors the converter's constructor companions: the
/// entry-count fallback, the turn and turn-delay pairs (either flag authors
/// both), and the media group batch sizes.
fn capture_cli_dataset_fields(
    fields: &mut std::collections::BTreeSet<String>,
    cli: &DatasetCliLayer,
    config_authored: bool,
    args: &DatasetLoweringArgs,
    captured: &[CanonicalOverlay],
    overlays: &[CanonicalOverlay],
) {
    for path in cli.item.authored_fields() {
        fields.insert(format!("datasets.0.{path}"));
    }
    for overlay in captured.iter().chain(overlays) {
        crate::resolve::options::input_config_provenance::capture_overlay(fields, overlay);
    }
    // File/public constructors route output-length flags to the dataset fallback.
    if cli.item.input_file.explicit().is_some()
        || cli.item.public_dataset.explicit().is_some()
        || cli.item.hf_dataset.explicit().is_some()
        || cli.item.hf_weka_dataset.explicit().is_some()
        || cli.item.hf_mooncake_dataset.explicit().is_some()
    {
        if cli.item.output_tokens_mean.explicit().is_some() {
            fields.insert("datasets.0.osl.mean".to_owned());
        }
        if cli.item.output_tokens_stddev.explicit().is_some() {
            fields.insert("datasets.0.osl.stddev".to_owned());
        }
    }
    if config_authored {
        return;
    }
    // A CLI-built dataset always authors the item's type and default prompt
    // length; the CLI-only constructor companions follow.
    fields.insert("datasets.*.type".to_owned());
    fields.insert("datasets.*.prompts.isl.mean".to_owned());
    if resolved_cli_entries(args).is_some() {
        fields.insert("datasets.0.entries".to_owned());
    }
    let item = &cli.item;
    if item.session_turns_mean.explicit().is_some()
        || item.session_turns_stddev.explicit().is_some()
    {
        fields.insert("datasets.0.turns.mean".to_owned());
        fields.insert("datasets.0.turns.stddev".to_owned());
    }
    if item.session_turn_delay_mean.explicit().is_some()
        || item.session_turn_delay_stddev.explicit().is_some()
    {
        fields.insert("datasets.0.turn_delay_ms.mean".to_owned());
        fields.insert("datasets.0.turn_delay_ms.stddev".to_owned());
    }
    if item.image_width_mean.explicit().is_some()
        || item.image_width_stddev.explicit().is_some()
        || item.image_height_mean.explicit().is_some()
        || item.image_height_stddev.explicit().is_some()
        || item.image_source.explicit().is_some()
        || item.image_format.explicit().is_some()
        || item.cli_image_batch_size.explicit().is_some()
    {
        fields.insert("datasets.0.images.batch_size".to_owned());
    }
    if item.audio_length_mean.explicit().is_some()
        || item.audio_length_stddev.explicit().is_some()
        || item.audio_format.explicit().is_some()
        || item.audio_sample_rates.explicit().is_some()
        || item.audio_depths.explicit().is_some()
        || item.audio_num_channels.explicit().is_some()
        || item.cli_audio_batch_size.explicit().is_some()
    {
        fields.insert("datasets.0.audio.batch_size".to_owned());
    }
    if item.video_width.explicit().is_some()
        || item.video_height.explicit().is_some()
        || item.video_duration.explicit().is_some()
        || item.video_fps.explicit().is_some()
        || item.video_format.explicit().is_some()
        || item.video_codec.explicit().is_some()
        || item.video_synth_type.explicit().is_some()
        || item.cli_video_batch_size.explicit().is_some()
    {
        fields.insert("datasets.0.video.batch_size".to_owned());
    }
    if item.cli_prompt_batch_size.explicit().is_some() {
        fields.insert("datasets.0.options.text_batch_size".to_owned());
    }
    if item.cli_image_batch_size.explicit().is_some() {
        fields.insert("datasets.0.options.image_batch_size".to_owned());
    }
    if item.cli_audio_batch_size.explicit().is_some() {
        fields.insert("datasets.0.options.audio_batch_size".to_owned());
    }
    if item.cli_video_batch_size.explicit().is_some() {
        fields.insert("datasets.0.options.video_batch_size".to_owned());
    }
}

/// The inputs the CLI dataset lowering reads: the dataset owner's CLI
/// fragment (rebuilt from the folded CLI-layer item) plus the other owners'
/// values it consumes.
#[derive(Clone, Debug, Default)]
pub struct DatasetLoweringArgs {
    pub canonical_dataset: CanonicalDatasetArgs,
    /// `--random-seed` as its CLI fragment authors it (a public dataset's
    /// sampling seed and the trace-synthesis t* seed).
    pub random_seed: Option<Option<u64>>,
    /// `--uuid-and-strip` (a file dataset option).
    pub uuid_and_strip: bool,
    /// `--request-count` values (CLI dataset entries).
    pub request_count: Option<Vec<u64>>,
    /// `--num-conversations` values (CLI dataset entries).
    pub num_conversations: Option<Vec<u32>>,
    /// The layer's compile-time-resolved file reads
    /// ([`DatasetCliLayer::resolve_file_reads`]); `None` reads the
    /// filesystem at lowering time.
    pub resolved: Option<ResolvedCliDatasetReads>,
}

/// The CLI layer's dataset item fill: the retired whole-item builders' exact
/// per-flavor field reads projected onto the per-field partial — the file
/// flavor's options bag and `--osl` routing, the public flavor's
/// catalog/flag reconciliation, the synthetic flavor's constructor defaults —
/// so the shared item lowering ([`lower_dataset_item`] under the CLI origin)
/// builds the wire item.
fn cli_dataset_fill(args: &DatasetLoweringArgs) -> Result<(PartialDataset, CliDatasetCarry)> {
    // File/public fills cannot consume a synthetic sequence mixture. Reject
    // before flavor-specific reads, on both CLI-only and replacement routes,
    // rather than recording an authored field that disappears from the run.
    // Through `aiperf profile` the whole synthetic-only flag-group rule in
    // `compile_profile_inner` already refuses this combination before lowering
    // runs, so that group message is the one users see; this guard is the
    // lowering API's own backstop (`lower_cli_dataset_item` is public).
    let selects_source = args.canonical_dataset.input_file.is_some()
        || args.canonical_dataset.public_dataset.is_some()
        || args.canonical_dataset.hf_weka_dataset.is_some()
        || args.canonical_dataset.hf_mooncake_dataset.is_some()
        || args.canonical_dataset.hf_dataset.is_some();
    ensure!(
        args.canonical_dataset.sequence_distribution.is_none() || !selects_source,
        "--seq-dist is only supported by a synthetic dataset"
    );
    let system_prompt = system_prompt_from_args(args)?;
    let mut item = PartialDataset::default();
    let mut carry = CliDatasetCarry::default();
    // Every flavor carries the option, so it is authored before the
    // per-flavor fill; the agent_tasks lowering refuses it by name.
    if let Some(enabled) = cli_end_conversation_on_truncation(args) {
        item.end_conversation_on_truncation = AuthoredValue::Explicit(enabled);
    }
    if args.canonical_dataset.public_dataset.is_some()
        || args.canonical_dataset.hf_weka_dataset.is_some()
        || args.canonical_dataset.hf_mooncake_dataset.is_some()
        || args.canonical_dataset.hf_dataset.is_some()
    {
        fill_public_dataset(&mut item, &mut carry, args, system_prompt)?;
        return Ok((item, carry));
    }
    // The secondary mooncake_hf pairing flags only reach a loader through the
    // public fill; on a file or synthetic journey they would vanish silently.
    ensure_mooncake_hf_scope(
        false,
        args.canonical_dataset.hf_mooncake_split.is_some(),
        !args
            .canonical_dataset
            .mooncake_trace_to_hf_mapping
            .is_empty(),
    )?;
    if let Some(path) = &args.canonical_dataset.input_file {
        fill_file_dataset(&mut item, &mut carry, args, system_prompt, path)?;
        return Ok((item, carry));
    }
    fill_synthetic_dataset(&mut item, args, system_prompt)?;
    Ok((item, carry))
}

/// `--end-conversation-on-truncation[=BOOL]` / `--no-end-conversation-on-truncation`,
/// when either spelling is authored.
fn cli_end_conversation_on_truncation(args: &DatasetLoweringArgs) -> Option<bool> {
    args.canonical_dataset
        .end_conversation_on_truncation
        .or(args
            .canonical_dataset
            .no_end_conversation_on_truncation
            .then_some(false))
}

/// The CLI-built dataset item: the CLI layer's per-field fill lowered by the
/// shared item lowering under the CLI origin.
pub fn lower_cli_dataset_item(args: &DatasetLoweringArgs) -> Result<Dataset> {
    let (item, carry) = cli_dataset_fill(args)?;
    lower_dataset_item(&item, &DatasetOrigin::Cli(Box::new(carry)))
}

/// Which fill owns a `--dataset-filter` merge.
///
/// The reserved-key refusal names only remedies that exist on that route:
/// `--mooncake-trace-to-hf-mapping` is a public-dataset flag the file route
/// refuses, and a file dataset's `entries` is never a source-row cap.
#[derive(Clone, Copy, Debug)]
enum DatasetFilterRoute {
    /// The CLI file fill (`fill_file_dataset`).
    File,
    /// The CLI public fill (`fill_public_dataset`).
    Public,
}

/// Merge `--dataset-filter key=value` pairs into a loader options bag.
///
/// `--dataset-filter` is the CLI's generic loader-option channel. The public
/// fill forwards it to a public dataset's loader; the file fill forwards it to
/// a file dataset's loader, which is the only way a file dataset can carry a
/// format-specific option — the Config-v2 file grammar has no options bag (the
/// oracle's `FileDataset` is `extra="forbid"`), and the CLI file fill otherwise
/// authors only the block-size, random-pool batch, and trace-replay keys.
///
/// `seen` holds the keys already authored in this bag so a repeat is refused
/// rather than silently resolved last-wins.
fn merge_dataset_filters(
    options: &mut serde_json::Map<String, Value>,
    filters: &[String],
    format: Option<&str>,
    seen: &mut Vec<String>,
    route: DatasetFilterRoute,
) -> Result<()> {
    for filter in filters {
        let (key, value) = filter
            .split_once('=')
            .context("--dataset-filter requires non-empty key=value")?;
        let (key, value) = (key.trim(), value.trim());
        ensure!(
            !key.is_empty() && !value.is_empty(),
            "--dataset-filter requires non-empty key=value"
        );
        // The oracle refuses a repeated key rather than letting the later
        // value silently win: `_parse_dataset_filters` raises
        // `Duplicate --dataset-filter key {key!r}`
        // (pinned oracle `62510dc2b`; upstream generalizes the hardcoded flag to `{flag}`),
        // and `key!r` renders a `str` in single quotes. Without
        // this the merge below would silently keep only the last value
        // (`overlay_dataset_option` is last-wins).
        ensure!(
            !seen.iter().any(|authored| authored == key),
            "Duplicate --dataset-filter key '{key}'"
        );
        // These two keys are reserved loader options for mooncake_hf; a filter
        // of that name would be silently dropped (and the cap would be
        // shadowed by a string), so refuse it by name. The remedy differs by
        // route: the public fill has both flags, while the file route refuses
        // the mapping flag and has no source-row cap at all.
        if format == Some("mooncake_hf")
            && (key == "max_conversations" || key == "mooncake_trace_to_hf_mapping")
        {
            let remedy = match route {
                DatasetFilterRoute::Public => format!(
                    "--dataset-filter key '{key}' is reserved for mooncake_hf; use \
                     --num-dataset-entries for the conversation cap and \
                     --mooncake-trace-to-hf-mapping for the column mapping"
                ),
                DatasetFilterRoute::File => format!(
                    "--dataset-filter key '{key}' is reserved for mooncake_hf and cannot be \
                     set on the file route; remove the filter"
                ),
            };
            bail!("{remedy}");
        }
        seen.push(key.to_owned());
        // `spec_bench` reads `multi_turn` through `bool_option`, which requires
        // a JSON boolean; every other filter value is a string. Coerce that one
        // key so the filter reaches the composer instead of failing type
        // validation.
        let value = if format == Some("spec_bench") && key == "multi_turn" {
            Value::Bool(value.parse::<bool>().with_context(|| {
                "--dataset-filter multi_turn for spec_bench requires true or false".to_owned()
            })?)
        } else {
            Value::String(value.to_owned())
        };
        overlay_dataset_option(options, key, Some(value));
    }
    Ok(())
}

/// Fill the file path, output-length fallback, format options, and the
/// CLI-specific recorded-agent graph constructor.
/// Whether a file format's loader consumes the options bag.
///
/// Only these formats read loader options from a file dataset. Every other
/// format ignores the bag, so accepting `--dataset-filter` for it would silently
/// benchmark the unfiltered corpus.
fn file_format_reads_loader_options(format: &str) -> bool {
    is_h_cua_perf_format(format)
        || matches!(
            format,
            "hf_instruction_response"
                | "hf_conversation"
                | "hf"
            // `sharegpt` reads the numeric token budget
            // (the `aiperf-workloads` `sharegpt` public format's
            // `ShareGptComposer::compose_inner` -> `TokenBudget::from_config`),
            // which a file dataset can only receive through this channel.
            | "sharegpt"
            // `mooncake_hf` reads every non-reserved option as a string row
            // filter (the `aiperf-workloads` `mooncake_hf` public format's
            // `parse_filters`), the same keys the catalog form admits.
            | "mooncake_hf"
            // `spec_bench` reads the boolean `multi_turn`
            // (the `aiperf-workloads` `benchmarks` public format's
            // `SpecBenchComposer::compose`); `merge_dataset_filters` coerces
            // that one key to a JSON boolean.
            | "spec_bench"
            | "speed_bench"
            | "speed_bench_qualitative"
            | "speed_bench_throughput_1k"
            | "speed_bench_throughput_2k"
            | "speed_bench_throughput_8k"
            | "speed_bench_throughput_16k"
            | "speed_bench_throughput_32k"
            | "speed_bench_throughput_100k"
        )
}

fn fill_file_dataset(
    item: &mut PartialDataset,
    carry: &mut CliDatasetCarry,
    args: &DatasetLoweringArgs,
    system_prompt: Option<String>,
    path: &std::path::Path,
) -> Result<()> {
    // Keep agent_recording components intact for no-follow acquisition;
    // h_cua_perf's oracle manifest/digest identity uses the authored filename;
    // generated_agent's profile is read no-follow, so resolving it here would
    // hide a symlink from that open. See `keeps_authored_input_path`.
    let path = match args
        .resolved
        .as_ref()
        .and_then(|resolved| resolved.input_path.as_ref())
    {
        // The canonical path, resolved once at compile time
        // (`DatasetCliLayer::resolve_file_reads`).
        Some(resolved) => resolved.clone(),
        // A remote reference is authored, not resolved: it names no local
        // file, and the engine materializes it into the local cache.
        None if crate::dataset::remote_ref::is_remote_ref_path(path) => path
            .to_str()
            .context("native input dataset path must be UTF-8")?
            .to_owned(),
        None => {
            let path = if is_remote_input_path(path) {
                // A remote reference is not a filesystem path: keep it exactly
                // as authored so the engine's file-dataset adapter can
                // materialize it. Joining it onto the current directory or
                // canonicalizing it would destroy the reference.
                path.to_path_buf()
            } else if keeps_authored_input_path(selected_cli_file_format(&args.canonical_dataset)) {
                if path.is_absolute() {
                    path.to_path_buf()
                } else {
                    std::env::current_dir()
                        .context("resolve current directory for recorded source")?
                        .join(path)
                }
            } else {
                std::fs::canonicalize(path)
                    .with_context(|| format!("resolve input dataset {}", path.display()))?
            };
            path.to_str()
                .context("native input dataset path must be UTF-8")?
                .to_owned()
        }
    };
    let mut options = serde_json::Map::new();
    if let Some(block_size) = args.canonical_dataset.isl_block_size {
        options.insert("block_size".to_owned(), Value::from(block_size));
    }
    let format = selected_cli_file_format(&args.canonical_dataset);
    if format == Some("random_pool") {
        for (key, value) in [
            ("text_batch_size", args.canonical_dataset.prompt_batch_size),
            ("image_batch_size", args.canonical_dataset.image_batch_size),
            ("audio_batch_size", args.canonical_dataset.audio_batch_size),
            ("video_batch_size", args.canonical_dataset.video_batch_size),
        ] {
            if let Some(value) = value {
                options.insert(key.to_owned(), Value::from(value));
            }
        }
    }
    // The file dataset's loader-option channel. A file dataset has no authored
    // options bag of its own (the Config-v2 file grammar rejects one), so a
    // format-specific option — `hf_instruction_response`'s `prompt_column`,
    // `hf_conversation`'s `conversation_column` — can only arrive here.
    //
    // Sharing one bag does not mean the loader reads the key: a format that
    // reads no option would silently benchmark the unfiltered corpus, so the
    // refusal is kept for every format that does not consume loader options.
    if !args.canonical_dataset.dataset_filter.is_empty() {
        let reads_options = format.is_some_and(file_format_reads_loader_options);
        ensure!(
            reads_options,
            "--dataset-filter is not supported for the file format {:?}: it reads no loader \
             options, so the filter would be silently ignored and the whole corpus benchmarked",
            format.unwrap_or("<auto-detected>")
        );
    }
    let mut filter_keys = Vec::new();
    merge_dataset_filters(
        &mut options,
        &args.canonical_dataset.dataset_filter,
        format,
        &mut filter_keys,
        DatasetFilterRoute::File,
    )?;
    item.dataset_type = AuthoredValue::Explicit("file".to_owned());
    item.path = AuthoredValue::Explicit(path);
    item.options = AuthoredValue::Explicit(options);
    if let Some(format) = format {
        item.format = AuthoredValue::Explicit(format.to_owned());
    }
    if format == Some("agent_recording") {
        carry.file_graph = Some(recorded_agent_graph_from_args(args)?);
    } else {
        // A `generated_agent` profile's `[load]` section owns the tree count, so
        // the `--request-count` fallback must not become a dataset entry count:
        // the adapter refuses `dataset.entries` by name, and the flag's
        // documented meaning for this source is a phase admission cap, which the phase layer reads from
        // `--request-count`
        // directly. An explicitly authored `--num-dataset-entries` or
        // `--num-conversations` still reaches that refusal rather than being
        // silently dropped.
        let entries = if format == Some("generated_agent") {
            explicit_or_conversation_entries(args)
        } else {
            resolved_cli_entries(args)
        };
        if let Some(entries) = entries {
            item.entries = AuthoredValue::Explicit(entries);
        }
    }
    if let Some(system_prompt) = system_prompt {
        item.system_prompt = AuthoredValue::Explicit(system_prompt);
    }
    if let Some(context_mode) = args.canonical_dataset.context_mode.as_deref() {
        item.context_mode = AuthoredValue::Explicit(parse_context_mode(context_mode)?);
    }
    if let Some(sampling) = args.canonical_dataset.dataset_sampling_strategy.clone() {
        item.sampling = AuthoredValue::Explicit(sampling);
    }
    fill_fallback_output_length(item, args);
    if let Some(corpus) = args.canonical_dataset.prompt_corpus.clone() {
        item.prompts = AuthoredValue::Explicit(ConfigPrompts {
            corpus: Some(corpus),
            ..ConfigPrompts::default()
        });
    }
    if let Some(target) = args.canonical_dataset.cache_bust.as_deref() {
        item.cache_bust = AuthoredValue::Explicit(parse_cache_bust(target)?);
    }
    if args.canonical_dataset.cache_bust_media_uuids {
        let current = item.cache_bust.explicit().copied().unwrap_or_default();
        item.cache_bust = AuthoredValue::Explicit(aiperf_core::config::model::dataset::CacheBust {
            media_uuids: true,
            ..current
        });
    }
    if args.canonical_dataset.prefetch_media_urls {
        item.prefetch_media_urls = AuthoredValue::Explicit(true);
    }
    Ok(())
}

/// The synthetic audio length the CLI flags author, mirroring the oracle's
/// `_build_audio` (pinned ai-dynamo/aiperf @ 62510dc2b): `length` is emitted
/// only for the flags the user actually set, so an unset mean leaves the model
/// default (10 s) rather than collapsing audio to a zero-second clip. A lone
/// `--audio-length-stddev` selects the oracle's `NormalDistribution`, whose
/// `mean` is required, so it is refused here at the same authoring boundary.
fn audio_length_from_flags(args: &DatasetLoweringArgs) -> Result<Option<ConfigDistribution>> {
    match (
        args.canonical_dataset.audio_length_mean,
        args.canonical_dataset.audio_length_stddev,
    ) {
        (None, None) => Ok(None),
        (mean, stddev) => Ok(Some(ConfigDistribution::Detailed(Distribution {
            mean: Some(mean.ok_or_else(|| {
                anyhow!(
                    "--audio-length-stddev requires --audio-length-mean (an audio-length stddev needs a mean)"
                )
            })?),
            stddev: Some(stddev.unwrap_or(0.0)),
            ..Distribution::default()
        }))),
    }
}

/// One synthetic image dimension the CLI flags author, mirroring the oracle's
/// `_build_images` (pinned ai-dynamo/aiperf @ 62510dc2b): the dimension is
/// emitted only for the flags the user actually set, so an unset mean leaves
/// the model default (512 px) rather than collapsing images to zero pixels. A
/// lone stddev selects the oracle's `NormalDistribution`, whose `mean` is
/// required, so it is refused here at the same authoring boundary.
fn image_dimension_from_flags(
    mean: Option<f64>,
    stddev: Option<f64>,
    flag: &str,
) -> Result<Option<ConfigDistribution>> {
    match (mean, stddev) {
        (None, None) => Ok(None),
        (mean, stddev) => Ok(Some(ConfigDistribution::Detailed(Distribution {
            mean: Some(mean.ok_or_else(|| {
                anyhow!(
                    "{flag}-stddev requires {flag}-mean (an image-dimension stddev needs a mean)"
                )
            })?),
            stddev: Some(stddev.unwrap_or(0.0)),
            ..Distribution::default()
        }))),
    }
}

/// The oracle's CLI-only implicit media batch
/// (`_apply_implicit_media_batch`, pinned ai-dynamo/aiperf @ 62510dc2b): when a modality's
/// *shape* flags are set but no `--*-batch-size` names one, the subtable carries
/// the implicit `batch_size = 1`. The model default `0` means "disabled", so
/// without this the shape flag would describe a modality the request then drops.
/// The trigger set is the oracle's `triggers` table, which deliberately excludes
/// the plain `format`/`depths`/`channels` flags: `--audio-format` alone leaves
/// audio disabled, while `--audio-length-mean` enables it.
///
/// The `audio_batch_size` term is retained for trigger-table parity with the
/// oracle's `triggers["audio"]` tuple even though the current caller short-
/// circuits it (`audio_batch_size.or_else(|| implicit_audio_batch(args)...)`),
/// so a reader comparing the two trigger sets sees the same membership.
fn implicit_audio_batch(args: &DatasetLoweringArgs) -> bool {
    let d = &args.canonical_dataset;
    d.audio_length_mean.is_some() || d.audio_length_stddev.is_some() || d.audio_batch_size.is_some()
}

/// The image half of [`implicit_audio_batch`]: the oracle's image triggers are
/// the four dimension flags plus `image_batch_size`, `image_source`, and
/// `image_source_sampling`; `--image-format` is not a trigger. The
/// `image_batch_size` term is retained for trigger-table parity, as in
/// [`implicit_audio_batch`].
fn implicit_image_batch(args: &DatasetLoweringArgs) -> bool {
    let d = &args.canonical_dataset;
    d.image_width_mean.is_some()
        || d.image_width_stddev.is_some()
        || d.image_height_mean.is_some()
        || d.image_height_stddev.is_some()
        || d.image_batch_size.is_some()
        || d.image_source.is_some()
        || d.image_source_sampling.is_some()
}

/// The video half of [`implicit_image_batch`]: the oracle's video triggers are
/// `video_batch_size`, `video_width`, `video_height`, `video_duration`,
/// `video_fps`, and `video_synth_type`; `--video-format`, `--video-codec`, and
/// the video-audio flags are not.
fn implicit_video_batch(args: &DatasetLoweringArgs) -> bool {
    let d = &args.canonical_dataset;
    d.video_batch_size.is_some()
        || d.video_width.is_some()
        || d.video_height.is_some()
        || d.video_duration.is_some()
        || d.video_fps.is_some()
        || d.video_synth_type.is_some()
}

/// Parse `--seq-dist` into the config-model entries both dataset routes author.
///
/// Shared by the CLI-only fill and the authored-dataset overlay so both routes
/// apply `--seq-dist` to their dataset's sequence distribution.
pub(crate) fn sequence_distribution_entries(value: &str) -> Result<Vec<ConfigSeqDistEntry>> {
    Ok(parse_sequence_distribution(value)?
        .into_iter()
        .map(|entry| ConfigSeqDistEntry {
            isl: ConfigDistribution::Detailed(materialize_stddev(entry.isl)),
            osl: ConfigDistribution::Detailed(materialize_stddev(entry.osl)),
            probability: entry.probability,
            isl_stddev: None,
            osl_stddev: None,
        })
        .collect())
}

/// Materialize an omitted standard deviation as `0.0`.
///
/// `--seq-dist '32,8:100'` authors a deterministic length: the grammar gives a
/// `mean` and an optional `|stddev`, so the bare form leaves `stddev` unset.
/// The config model keeps `stddev` optional, but the engine's
/// `DistributionSpec` (`aiperf-workloads`'s dataset input) accepts a
/// `mean` only when it is paired with a `stddev` or a `median`; a mean-only
/// object is rejected during preparation, after the run has been authored and
/// validated. The CLI-only fill already materializes `stddev = 0.0` for scalar
/// lengths (`fill_synthetic_dataset`), and `--seq-dist '32|0,8|0:100'` produces
/// exactly this shape, so the two spellings must lower identically.
fn materialize_stddev(mut distribution: Distribution) -> Distribution {
    if distribution.mean.is_some() && distribution.stddev.is_none() && distribution.median.is_none()
    {
        distribution.stddev = Some(0.0);
    }
    distribution
}

/// The synthetic flavor's fill: the constructor's defaults and per-flag
/// gating projected onto the per-field partial (isl carries the 550/0.0
/// constructor default, so a CLI-built dataset always authors an ISL and never
/// takes the text-disabled lowering; `--osl` keeps the oracle's
/// `model_fields_set` gating).
fn fill_synthetic_dataset(
    item: &mut PartialDataset,
    args: &DatasetLoweringArgs,
    system_prompt: Option<String>,
) -> Result<()> {
    let mut prompts = ConfigPrompts {
        isl: Some(ConfigDistribution::Detailed(Distribution {
            mean: Some(
                packed_first(args.canonical_dataset.synthetic_input_tokens_mean.as_ref())
                    .unwrap_or(550.0),
            ),
            stddev: Some(
                packed_first(
                    args.canonical_dataset
                        .synthetic_input_tokens_stddev
                        .as_ref(),
                )
                .unwrap_or(0.0),
            ),
            ..Distribution::default()
        })),
        corpus: args.canonical_dataset.prompt_corpus.clone(),
        batch_size: args.canonical_dataset.prompt_batch_size,
        block_size: args.canonical_dataset.isl_block_size,
        prefix_reuse_fraction: args.canonical_dataset.prefix_reuse_fraction,
        prefix_reuse_ratio: args.canonical_dataset.prefix_reuse_ratio,
        ..ConfigPrompts::default()
    };
    let style = args
        .canonical_dataset
        .prompt_random_corpus_style
        .as_deref()
        .map(parse_random_corpus_style)
        .transpose()?;
    prompts.random_range_ratio = args
        .canonical_dataset
        .prompt_random_range_ratio
        .as_deref()
        .map(|value| parse_random_range_ratio(value, style.unwrap_or_default()))
        .transpose()?;
    prompts.random_corpus_style = style;
    // Emit OSL only from explicitly-set flags, mirroring the oracle's
    // `model_fields_set` gating: no flags means no `osl` key and the model
    // determines output length (pinned ai-dynamo/aiperf @ 62510dc2b). A lone `--osl-stddev`
    // selects the oracle's `NormalDistribution`, whose `mean` is required, so
    // the oracle rejects it as a validation error; reject it here at the same
    // authoring boundary. A set mean materializes the oracle's `stddev` 0.0
    // default, which the engine's `NormalDistributionSpec` requires.
    prompts.osl = match (
        packed_first(args.canonical_dataset.output_tokens_mean.as_ref()),
        packed_first(args.canonical_dataset.output_tokens_stddev.as_ref()),
    ) {
        (None, None) => None,
        (mean, stddev) => Some(ConfigDistribution::Detailed(Distribution {
            mean: Some(mean.ok_or_else(|| {
                anyhow!("--osl-stddev requires --osl (an output-length stddev needs a mean)")
            })?),
            stddev: Some(stddev.unwrap_or(0.0)),
            ..Default::default()
        })),
    };
    prompts.cache_bust = args
        .canonical_dataset
        .cache_bust
        .as_deref()
        .map(parse_cache_bust)
        .transpose()?;
    if args.canonical_dataset.cache_bust_media_uuids {
        let current = prompts.cache_bust.unwrap_or_default();
        prompts.cache_bust = Some(aiperf_core::config::model::dataset::CacheBust {
            media_uuids: true,
            ..current
        });
    }
    prompts.sequence_distribution = args
        .canonical_dataset
        .sequence_distribution
        .as_deref()
        .map(sequence_distribution_entries)
        .transpose()?;
    item.prompts = AuthoredValue::Explicit(prompts);
    if let Some(system_prompt) = system_prompt {
        item.system_prompt = AuthoredValue::Explicit(system_prompt);
    }
    if let Some(context_mode) = args.canonical_dataset.context_mode.as_deref() {
        item.context_mode = AuthoredValue::Explicit(parse_context_mode(context_mode)?);
    }
    if args.canonical_dataset.prompt_prefix_pool_size.is_some()
        || args.canonical_dataset.prompt_prefix_length.is_some()
        || args
            .canonical_dataset
            .prompt_prefix_shared_system_length
            .is_some()
        || args
            .canonical_dataset
            .prompt_prefix_user_context_length
            .is_some()
    {
        item.prefix_prompts = AuthoredValue::Explicit(ConfigPrefixPrompts {
            shared_system_length: args.canonical_dataset.prompt_prefix_shared_system_length,
            user_context_length: args.canonical_dataset.prompt_prefix_user_context_length,
            length: args.canonical_dataset.prompt_prefix_length,
            pool_size: args.canonical_dataset.prompt_prefix_pool_size,
        });
    }
    // The oracle's `SyntheticDataset.sampling` defaults to SEQUENTIAL (pinned
    // ai-dynamo/aiperf @ 62510dc2b).
    if let Some(sampling) = args.canonical_dataset.dataset_sampling_strategy.clone() {
        item.sampling = AuthoredValue::Explicit(sampling);
    }
    if let Some(entries) = resolved_cli_entries(args) {
        item.entries = AuthoredValue::Explicit(entries);
    }
    if args.canonical_dataset.session_turns_mean.is_some()
        || args.canonical_dataset.session_turns_stddev.is_some()
    {
        item.turns = AuthoredValue::Explicit(ConfigDistribution::Detailed(Distribution {
            mean: Some(
                packed_first(args.canonical_dataset.session_turns_mean.as_ref()).unwrap_or(1.0),
            ),
            stddev: Some(args.canonical_dataset.session_turns_stddev.unwrap_or(0.0)),
            ..Distribution::default()
        }));
    }
    if args.canonical_dataset.session_turn_delay_mean.is_some()
        || args.canonical_dataset.session_turn_delay_stddev.is_some()
    {
        item.turn_delay_ms = AuthoredValue::Explicit(ConfigDistribution::Detailed(Distribution {
            mean: Some(
                args.canonical_dataset
                    .session_turn_delay_mean
                    .unwrap_or(0.0),
            ),
            stddev: Some(
                args.canonical_dataset
                    .session_turn_delay_stddev
                    .unwrap_or(0.0),
            ),
            ..Distribution::default()
        }));
    }
    if let Some(ratio) = args.canonical_dataset.session_delay_ratio {
        item.turn_delay_ratio = AuthoredValue::Explicit(ratio);
    }
    let audio_requested = args.canonical_dataset.audio_length_mean.is_some()
        || args.canonical_dataset.audio_length_stddev.is_some()
        || args.canonical_dataset.audio_batch_size.is_some()
        || args.canonical_dataset.audio_format.is_some()
        || args.canonical_dataset.audio_depths.is_some()
        || args.canonical_dataset.audio_sample_rates.is_some()
        || args.canonical_dataset.audio_num_channels.is_some();
    if audio_requested {
        item.audio = AuthoredValue::Explicit(ConfigAudio {
            batch_size: args
                .canonical_dataset
                .audio_batch_size
                .or_else(|| implicit_audio_batch(args).then_some(1))
                .into(),
            channels: args.canonical_dataset.audio_num_channels,
            depths: args.canonical_dataset.audio_depths.clone(),
            format: args.canonical_dataset.audio_format.clone(),
            length: audio_length_from_flags(args)?,
            sample_rates: args
                .canonical_dataset
                .audio_sample_rates
                .clone()
                .map(|values| values.into_iter().map(normalize_sample_rate_khz).collect()),
        });
    }
    if args.canonical_dataset.image_width_mean.is_some()
        || args.canonical_dataset.image_width_stddev.is_some()
        || args.canonical_dataset.image_height_mean.is_some()
        || args.canonical_dataset.image_height_stddev.is_some()
        || args.canonical_dataset.image_batch_size.is_some()
        || args.canonical_dataset.image_format.is_some()
        || args.canonical_dataset.image_source.is_some()
        || args.canonical_dataset.image_source_sampling.is_some()
    {
        item.images = AuthoredValue::Explicit(ConfigImages {
            batch_size: args
                .canonical_dataset
                .image_batch_size
                .or_else(|| implicit_image_batch(args).then_some(1))
                .into(),
            format: args.canonical_dataset.image_format.clone(),
            height: image_dimension_from_flags(
                args.canonical_dataset.image_height_mean,
                args.canonical_dataset.image_height_stddev,
                "--image-height",
            )?,
            width: image_dimension_from_flags(
                args.canonical_dataset.image_width_mean,
                args.canonical_dataset.image_width_stddev,
                "--image-width",
            )?,
            source: args.canonical_dataset.image_source.clone(),
            source_sampling: args.canonical_dataset.image_source_sampling.clone(),
        });
    }
    if args.canonical_dataset.video_width.is_some()
        || args.canonical_dataset.video_height.is_some()
        || args.canonical_dataset.video_duration.is_some()
        || args.canonical_dataset.video_fps.is_some()
        || args.canonical_dataset.video_format.is_some()
        || args.canonical_dataset.video_codec.is_some()
        || args.canonical_dataset.video_synth_type.is_some()
        || args.canonical_dataset.video_audio_num_channels.is_some()
        || args.canonical_dataset.video_audio_sample_rate.is_some()
        || args.canonical_dataset.video_audio_codec.is_some()
        || args.canonical_dataset.video_audio_depth.is_some()
        || args.canonical_dataset.video_batch_size.is_some()
    {
        let audio = (args.canonical_dataset.video_audio_num_channels.is_some()
            || args.canonical_dataset.video_audio_sample_rate.is_some()
            || args.canonical_dataset.video_audio_codec.is_some()
            || args.canonical_dataset.video_audio_depth.is_some())
        .then(|| ConfigVideoAudio {
            channels: args.canonical_dataset.video_audio_num_channels,
            codec: args.canonical_dataset.video_audio_codec.clone(),
            depth: args.canonical_dataset.video_audio_depth,
            sample_rate: args
                .canonical_dataset
                .video_audio_sample_rate
                .map(normalize_sample_rate_khz),
        });
        item.video = AuthoredValue::Explicit(ConfigVideo {
            audio,
            batch_size: args
                .canonical_dataset
                .video_batch_size
                .or_else(|| implicit_video_batch(args).then_some(1))
                .into(),
            codec: args.canonical_dataset.video_codec.clone(),
            duration: args.canonical_dataset.video_duration,
            format: args.canonical_dataset.video_format.clone(),
            fps: args.canonical_dataset.video_fps,
            synth_type: args.canonical_dataset.video_synth_type.clone(),
            width: args.canonical_dataset.video_width,
            height: args.canonical_dataset.video_height,
        });
    }
    Ok(())
}

/// The public flavor's fill: the catalog/flag reconciliation (name
/// normalization, the weka_hf pairing, generic `--hf-dataset` sources,
/// subset/split/revision merges, the column routing, and the filter options)
/// with the CLI flag spellings and messages, carried at wire level alongside
/// the partial.
fn fill_public_dataset(
    item: &mut PartialDataset,
    carry: &mut CliDatasetCarry,
    args: &DatasetLoweringArgs,
    system_prompt: Option<String>,
) -> Result<()> {
    let name = args
        .canonical_dataset
        .hf_dataset
        .clone()
        .or_else(|| args.canonical_dataset.public_dataset.clone())
        .or_else(|| {
            args.canonical_dataset
                .hf_weka_dataset
                .as_ref()
                .map(|_| "weka_hf".to_owned())
        })
        .or_else(|| {
            args.canonical_dataset
                .hf_mooncake_dataset
                .as_ref()
                .map(|_| "mooncake_hf".to_owned())
        })
        .context("public dataset selection is missing")?;
    // Aliases normalize like the oracle's enum parse; the stored name is the
    // canonical catalog key (weka_hf stays a pairing-only special case, never
    // a catalog entry; a generic --hf-dataset repo ID is its own name).
    let (name, format, mut source, mut options) = if let Some(repository) =
        &args.canonical_dataset.hf_dataset
    {
        carry.generic_hf_source = true;
        // The generic Hugging Face source has no mooncake pairing; the oracle
        // rejects these fields on any non-mooncake dataset.
        ensure_mooncake_hf_scope(
            args.canonical_dataset.hf_mooncake_dataset.is_some(),
            args.canonical_dataset.hf_mooncake_split.is_some(),
            !args
                .canonical_dataset
                .mooncake_trace_to_hf_mapping
                .is_empty(),
        )?;
        // Arbitrary Hugging Face dataset by repository ID, bypassing the
        // public catalog entirely — no catalog entry or code change needed.
        // The engine-side substrate (HfAutoComposer, hf_detect,
        // build_public_dataset) is already built; this is the missing native
        // entry point.
        const KNOWN_HF_FORMATS: &[&str] = &["hf", "hf_conversation", "hf_instruction_response"];
        let format = args
            .canonical_dataset
            .hf_dataset_format
            .clone()
            .unwrap_or_else(|| "hf".to_owned());
        ensure!(
            KNOWN_HF_FORMATS.contains(&format.as_str()),
            "--hf-format must be one of {KNOWN_HF_FORMATS:?}"
        );
        // A pinned revision loads directly from repository artifacts, never
        // the Dataset Viewer /info snapshot of `main`, so subset/split can't
        // be auto-detected there (the `aiperf-workloads` public dataset loader's
        // "Revision-pinned path: full load only" comment).
        ensure!(
            args.canonical_dataset.hf_dataset_revision.is_none()
                || (args.canonical_dataset.hf_dataset_subset.is_some()
                    && args.canonical_dataset.hf_dataset_split.is_some()),
            "--hf-revision requires --hf-subset and --hf-split (revision-pinned loads can't auto-detect them)"
        );
        (
            name,
            format,
            // subset/split default to "" rather than a fixed guess: that's
            // the sentinel PublicDatasetSourceSpec::HuggingFace's mandatory
            // String fields use for "not yet resolved" — resolve_hf_coordinates
            // (the `aiperf-workloads` public dataset loader) treats an empty subset/
            // split as a request to auto-detect via HF's /info endpoint.
            serde_json::json!({"type":"hugging_face", "dataset":repository, "subset":"", "split":""}),
            serde_json::Map::new(),
        )
    } else if aiperf_core::config::model::public_catalog::normalize_name(&name) == "weka_hf" {
        let repository = args
            .canonical_dataset
            .hf_weka_dataset
            .clone()
            .context("--public-dataset weka_hf requires --hf-weka-dataset")?;
        ensure_mooncake_hf_scope(
            args.canonical_dataset.hf_mooncake_dataset.is_some(),
            args.canonical_dataset.hf_mooncake_split.is_some(),
            !args
                .canonical_dataset
                .mooncake_trace_to_hf_mapping
                .is_empty(),
        )?;
        (
            "weka_hf".to_owned(),
            "weka_trace".to_owned(),
            serde_json::json!({"type":"hugging_face", "dataset":repository, "subset":"default", "split":"train"}),
            serde_json::Map::new(),
        )
    } else if aiperf_core::config::model::public_catalog::normalize_name(&name) == "mooncake_hf" {
        let repository = args.canonical_dataset.hf_mooncake_dataset.clone().context(
            "dataset mooncake_hf (--public-dataset mooncake_hf) requires a non-empty \
                 hf_mooncake_dataset (--hf-mooncake-dataset) HuggingFace repo",
        )?;
        let repository = repository.trim().to_owned();
        // The oracle strips the repo and folds "absent" and "blank" into one
        // refusal, so a whitespace-only value reports the same message.
        ensure!(
            !repository.is_empty(),
            "dataset mooncake_hf (--public-dataset mooncake_hf) requires a non-empty \
             hf_mooncake_dataset (--hf-mooncake-dataset) HuggingFace repo"
        );
        ensure!(
            args.canonical_dataset.hf_weka_dataset.is_none(),
            "--hf-weka-dataset requires --public-dataset weka_hf"
        );
        let split = args
            .canonical_dataset
            .hf_mooncake_split
            .clone()
            .unwrap_or_else(|| "test".to_owned());
        ensure!(
            !split.trim().is_empty(),
            "--hf-mooncake-split must not be blank"
        );
        (
            "mooncake_hf".to_owned(),
            "mooncake_hf".to_owned(),
            serde_json::json!({"type":"hugging_face", "dataset":repository, "subset":"default", "split":split}),
            serde_json::Map::new(),
        )
    } else {
        ensure!(
            args.canonical_dataset.hf_weka_dataset.is_none(),
            "--hf-weka-dataset requires --public-dataset weka_hf"
        );
        ensure_mooncake_hf_scope(
            args.canonical_dataset.hf_mooncake_dataset.is_some(),
            args.canonical_dataset.hf_mooncake_split.is_some(),
            !args
                .canonical_dataset
                .mooncake_trace_to_hf_mapping
                .is_empty(),
        )?;
        let (canonical, meta) = aiperf_core::config::model::public_catalog::lookup_entry(&name)
            .with_context(|| format!("unknown --public-dataset {name}"))?;
        (
            canonical.to_owned(),
            meta.format.clone(),
            meta.source.clone(),
            meta.options.clone(),
        )
    };
    if !args
        .canonical_dataset
        .mooncake_trace_to_hf_mapping
        .is_empty()
    {
        let mut mapping = BTreeMap::new();
        for entry in &args.canonical_dataset.mooncake_trace_to_hf_mapping {
            let (target, source) = entry
                .split_once('=')
                .context("--mooncake-trace-to-hf-mapping requires non-empty target=source")?;
            let (target, source) = (target.trim(), source.trim());
            ensure!(
                !target.is_empty() && !source.is_empty(),
                "--mooncake-trace-to-hf-mapping requires non-empty target=source"
            );
            ensure!(
                mapping
                    .insert(target.to_owned(), source.to_owned())
                    .is_none(),
                "Duplicate --mooncake-trace-to-hf-mapping target '{target}'"
            );
        }
        for (key, value) in mooncake_mapping_options(&mapping)? {
            overlay_dataset_option(&mut options, &key, Some(value));
        }
    }
    if let Some(subset) = &args.canonical_dataset.hf_dataset_subset {
        // The h_cua_perf corpus has no subset dimension; the oracle's loader
        // rejects any authored subset. The check runs
        // here (not only in the loader) because the catalog's own
        // `subset: "default"` is structurally indistinguishable from an
        // authored "default" downstream, and flag-level parity asks for the
        // early, named rejection either way.
        ensure!(
            aiperf_core::config::model::public_catalog::normalize_name(&name) != "h_cua_perf",
            "--hf-subset {subset:?} is invalid for --public-dataset h_cua_perf: \
             Hcompany/h_cua_perf has no subsets; drop --hf-subset"
        );
        // A single-file source consumes the subset as its file name below,
        // after every other source override has been applied.
        if !aiperf_core::config::model::public_catalog::is_hub_file_source(&source) {
            let object = source
                .as_object_mut()
                .context("--hf-subset requires a HuggingFace public dataset")?;
            ensure!(
                object.get("type").and_then(Value::as_str) == Some("hugging_face"),
                "--hf-subset requires a HuggingFace public dataset"
            );
            object.insert("subset".to_owned(), Value::String(subset.clone()));
        }
    }
    if let Some(split) = &args.canonical_dataset.hf_dataset_split {
        let object = source
            .as_object_mut()
            .context("--hf-split requires a HuggingFace public dataset")?;
        ensure!(
            object.get("type").and_then(Value::as_str) == Some("hugging_face"),
            "--hf-split requires a HuggingFace public dataset"
        );
        object.insert("split".to_owned(), Value::String(split.clone()));
    }
    if let Some(revision) = &args.canonical_dataset.hf_dataset_revision {
        let is_hub_file = aiperf_core::config::model::public_catalog::is_hub_file_source(&source);
        let object = source
            .as_object_mut()
            .context("--hf-revision requires a HuggingFace public dataset")?;
        ensure!(
            is_hub_file || object.get("type").and_then(Value::as_str) == Some("hugging_face"),
            "--hf-revision requires a HuggingFace public dataset"
        );
        object.insert("revision".to_owned(), Value::String(revision.clone()));
    }
    if aiperf_core::config::model::public_catalog::is_hub_file_source(&source) {
        source = aiperf_core::config::model::public_catalog::resolve_hub_file_source(
            &name,
            &source,
            args.canonical_dataset.hf_dataset_subset.as_deref(),
        )
        .map_err(anyhow::Error::msg)?;
    }
    // The generic HF column flags have no meaning for the Mooncake trajectory
    // loader: every option key other than the mapping and the conversation cap
    // is a row filter there, so routing them into the options bag would fail
    // later with a misleading "source path ... does not exist".
    if format == "mooncake_hf" {
        ensure!(
            args.canonical_dataset.hf_text_column.is_none()
                && args.canonical_dataset.hf_output_column.is_none()
                && args.canonical_dataset.hf_output_len.is_none(),
            "--hf-text-column, --hf-output-column, and --hf-output-len are not supported by \
             mooncake_hf; use --mooncake-trace-to-hf-mapping"
        );
    }
    // hf_instruction_response/hf_conversation don't read text_column/
    // output_column/output_len at all (HfInstructionComposer requires
    // prompt_column, HfConversationComposer requires conversation_column,
    // per the `aiperf-workloads` public dataset loader) — route --hf-text-column to
    // the key each composer actually reads, and fail closed on
    // --hf-output-column/--hf-output-len rather than silently ignoring them.
    let expects_prompt_column = format == "hf_instruction_response";
    let expects_conversation_column = format == "hf_conversation";
    if let Some(column) = &args.canonical_dataset.hf_text_column {
        let key = if expects_prompt_column {
            "prompt_column"
        } else if expects_conversation_column {
            "conversation_column"
        } else {
            "text_column"
        };
        overlay_dataset_option(&mut options, key, Some(Value::String(column.clone())));
    }
    if let Some(column) = &args.canonical_dataset.hf_output_column {
        ensure!(
            !expects_prompt_column && !expects_conversation_column,
            "--hf-output-column is only supported by --hf-format hf"
        );
        overlay_dataset_option(
            &mut options,
            "output_column",
            Some(Value::String(column.clone())),
        );
    }
    if let Some(len) = args.canonical_dataset.hf_output_len {
        ensure!(
            !expects_prompt_column && !expects_conversation_column,
            "--hf-output-len is only supported by --hf-format hf"
        );
        overlay_dataset_option(
            &mut options,
            "output_len",
            Some(Value::String(len.to_string())),
        );
    }
    merge_dataset_filters(
        &mut options,
        &args.canonical_dataset.dataset_filter,
        Some(&format),
        &mut carry.filter_keys,
        DatasetFilterRoute::Public,
    )?;
    // Pin the author-intent sentinel whenever `entries` is written, exactly
    // like the oracle's CLI converter (`_apply_dataset_type`): a value backfilled from
    // `--num-conversations`/`--request-count` is indistinguishable from an
    // explicit `--num-dataset-entries` without it.
    let entries = resolved_cli_entries(args);
    carry.entries_explicit = entries.map(|_| args.canonical_dataset.num_dataset_entries.is_some());
    carry.public_source = Some(source);
    item.dataset_type = AuthoredValue::Explicit("public".to_owned());
    item.dataset = AuthoredValue::Explicit(name);
    item.format = AuthoredValue::Explicit(format);
    item.options = AuthoredValue::Explicit(options);
    if let Some(system_prompt) = system_prompt {
        item.system_prompt = AuthoredValue::Explicit(system_prompt);
    }
    if let Some(context_mode) = args.canonical_dataset.context_mode.as_deref() {
        item.context_mode = AuthoredValue::Explicit(parse_context_mode(context_mode)?);
    }
    if let Some(sampling) = args.canonical_dataset.dataset_sampling_strategy.clone() {
        item.sampling = AuthoredValue::Explicit(sampling);
    }
    if let Some(entries) = entries {
        item.entries = AuthoredValue::Explicit(entries);
    }
    // The CLI global seed feeds the CLI-built dataset seed. The
    // declaration pins `num_args = 1`, so a bare `--random-seed` fails at
    // parse and `Some(None)` is unreachable here; `flatten` unwraps the
    // fragment's `Option<Option<u64>>`.
    if let Some(seed) = args.random_seed.flatten() {
        item.random_seed = AuthoredValue::Explicit(seed);
    }
    if let Some(corpus) = args.canonical_dataset.prompt_corpus.clone() {
        item.prompts = AuthoredValue::Explicit(ConfigPrompts {
            corpus: Some(corpus),
            ..ConfigPrompts::default()
        });
    }
    if let Some(target) = args.canonical_dataset.cache_bust.as_deref() {
        item.cache_bust = AuthoredValue::Explicit(parse_cache_bust(target)?);
    }
    if args.canonical_dataset.cache_bust_media_uuids {
        let current = item.cache_bust.explicit().copied().unwrap_or_default();
        item.cache_bust = AuthoredValue::Explicit(aiperf_core::config::model::dataset::CacheBust {
            media_uuids: true,
            ..current
        });
    }
    if args.canonical_dataset.prefetch_media_urls {
        item.prefetch_media_urls = AuthoredValue::Explicit(true);
    }
    fill_fallback_output_length(item, args);
    Ok(())
}

fn fill_fallback_output_length(item: &mut PartialDataset, args: &DatasetLoweringArgs) {
    if let Some(mean) = packed_first(args.canonical_dataset.output_tokens_mean.as_ref()) {
        item.osl = AuthoredValue::Explicit(ConfigDistribution::Detailed(Distribution {
            mean: Some(mean),
            stddev: Some(
                packed_first(args.canonical_dataset.output_tokens_stddev.as_ref()).unwrap_or(0.0),
            ),
            ..Distribution::default()
        }));
    }
}

pub fn system_prompt_from_args(args: &DatasetLoweringArgs) -> Result<Option<String>> {
    ensure!(
        !(args.canonical_dataset.system_prompt.is_some()
            && args.canonical_dataset.system_prompt_file.is_some()),
        "--system-prompt conflicts with --system-prompt-file"
    );
    let Some(path) = args.canonical_dataset.system_prompt_file.as_ref() else {
        return Ok(args.canonical_dataset.system_prompt.clone());
    };
    // The content, read once at compile time
    // (`DatasetCliLayer::resolve_file_reads`); absent a resolution, read
    // now.
    match args
        .resolved
        .as_ref()
        .and_then(|resolved| resolved.system_prompt.as_ref())
    {
        Some(prompt) => Ok(Some(prompt.clone())),
        None => read_system_prompt_file(path).map(Some),
    }
}

/// The CLI dataset layer's sparse per-field overlays. The selecting flags
/// (`--input-file`/`--public-dataset`/`--hf-*`) replace an authored dataset
/// wholesale: the CLI layer fills the replacement item per field and the
/// shared item lowering builds it ([`lower_cli_dataset_item`]).
pub(crate) fn push_cli_dataset_overlays(
    overlays: &mut Vec<CanonicalOverlay>,
    args: &DatasetLoweringArgs,
    selected_random_pool: bool,
) -> Result<()> {
    let selected = |overlay| {
        CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay,
        })
    };
    if args.canonical_dataset.input_file.is_some()
        || args.canonical_dataset.public_dataset.is_some()
        || args.canonical_dataset.hf_weka_dataset.is_some()
        || args.canonical_dataset.hf_mooncake_dataset.is_some()
        || args.canonical_dataset.hf_dataset.is_some()
    {
        overlays.push(selected(DatasetOverlay::Replace(lower_cli_dataset_item(
            args,
        )?)));
        return Ok(());
    }
    // Unset fields stay `None` so materialization merges field-wise; see
    // `merge_length_overlay`'s doc comment for the oracle contract.
    if args.canonical_dataset.synthetic_input_tokens_mean.is_some()
        || args
            .canonical_dataset
            .synthetic_input_tokens_stddev
            .is_some()
    {
        overlays.push(selected(DatasetOverlay::SyntheticInputLength(
            Distribution {
                mean: packed_first(args.canonical_dataset.synthetic_input_tokens_mean.as_ref()),
                stddev: packed_first(
                    args.canonical_dataset
                        .synthetic_input_tokens_stddev
                        .as_ref(),
                ),
                ..Distribution::default()
            },
        )));
    }
    if args.canonical_dataset.output_tokens_mean.is_some()
        || args.canonical_dataset.output_tokens_stddev.is_some()
    {
        overlays.push(selected(DatasetOverlay::OutputLength(Some(Distribution {
            mean: packed_first(args.canonical_dataset.output_tokens_mean.as_ref()),
            stddev: packed_first(args.canonical_dataset.output_tokens_stddev.as_ref()),
            ..Distribution::default()
        }))));
    }
    // This fn runs only when a `--config` file authored the dataset
    // (`config_authored` at the call site), so the oracle's override-mode
    // rule applies unconditionally: `--request-count` never becomes
    // `entries` — as an override it "would reset a YAML entry count from an
    // unrelated loadgen flag" (oracle
    // test `test_request_count_does_not_become_dataset_entries`). The
    // CLI-only path keeps the request-count fallback in the CLI fill
    // (oracle `_resolve_entries` via `_apply_dataset_type`).
    if let Some(entries) = explicit_or_conversation_entries(args) {
        overlays.push(selected(DatasetOverlay::Entries(
            Some(entries),
            Some(args.canonical_dataset.num_dataset_entries.is_some()),
        )));
    }
    if let Some(sampling) = &args.canonical_dataset.dataset_sampling_strategy {
        overlays.push(selected(DatasetOverlay::Sampling(Sampling(
            sampling.clone(),
        ))));
    }
    if let Some(corpus) = &args.canonical_dataset.prompt_corpus {
        overlays.push(selected(DatasetOverlay::PromptCorpus(Some(corpus.clone()))));
    }
    if let Some(prompt) = system_prompt_from_args(args)? {
        overlays.push(selected(DatasetOverlay::SystemPrompt(prompt)));
    }
    if let Some(target) = args.canonical_dataset.cache_bust.as_deref() {
        let mut cache_bust = parse_cache_bust(target)?;
        if args.canonical_dataset.cache_bust_media_uuids {
            cache_bust.media_uuids = true;
        }
        overlays.push(selected(DatasetOverlay::CacheBust(Some(cache_bust))));
    } else if args.canonical_dataset.cache_bust_media_uuids {
        overlays.push(selected(DatasetOverlay::CacheBustMediaUuids(true)));
    }
    if let Some(batch_size) = args.canonical_dataset.prompt_batch_size {
        overlays.push(selected(if selected_random_pool {
            DatasetOverlay::FileOptions(FileOptionsOverlay::TextBatchSize(batch_size))
        } else {
            DatasetOverlay::SyntheticPromptBatchSize(batch_size)
        }));
    }
    // The oracle routes `--isl-block-size` onto the merged dataset
    // (`_build_prompts` emits `prompts.block_size`,
    // `src/aiperf/config/flags/_converter_dataset.py:76-77` @ a56e9873, and
    // `_apply_file_block_size` routes it onto `FileDataset.block_size`), so an
    // authored dataset still receives it. Without this overlay the flag was
    // accepted under `--config` and silently dropped: the run then partitioned
    // prompts at the loader's default block size while the user believed their
    // value had taken effect.
    if let Some(block_size) = args.canonical_dataset.isl_block_size {
        overlays.push(selected(DatasetOverlay::PromptBlockSize(block_size)));
    }
    // `--seq-dist` shapes synthetic generation. Over an authored dataset the
    // CLI-only fill's direct write is skipped, so without this overlay the
    // flag is accepted and silently dropped.
    if let Some(value) = args.canonical_dataset.sequence_distribution.as_deref() {
        overlays.push(selected(DatasetOverlay::SyntheticSequenceDistribution(
            value.to_owned(),
        )));
    }
    if args.canonical_dataset.prompt_prefix_pool_size.is_some()
        || args.canonical_dataset.prompt_prefix_length.is_some()
        || args
            .canonical_dataset
            .prompt_prefix_shared_system_length
            .is_some()
        || args
            .canonical_dataset
            .prompt_prefix_user_context_length
            .is_some()
    {
        overlays.push(selected(DatasetOverlay::SyntheticPrefixPrompts(
            PrefixPrompts {
                shared_system_length: args.canonical_dataset.prompt_prefix_shared_system_length,
                user_context_length: args.canonical_dataset.prompt_prefix_user_context_length,
                length: args.canonical_dataset.prompt_prefix_length,
                pool_size: args.canonical_dataset.prompt_prefix_pool_size,
            },
        )));
    }
    let style = args
        .canonical_dataset
        .prompt_random_corpus_style
        .as_deref()
        .map(parse_random_corpus_style)
        .transpose()?;
    if let Some(style) = style {
        overlays.push(selected(DatasetOverlay::SyntheticRandomCorpusStyle(style)));
    }
    if let Some(ratio) = args.canonical_dataset.prompt_random_range_ratio.as_deref() {
        overlays.push(selected(DatasetOverlay::SyntheticRandomRangeRatio(
            parse_random_range_ratio(ratio, style.unwrap_or_default())?,
        )));
    }
    if let Some(fraction) = args.canonical_dataset.prefix_reuse_fraction {
        overlays.push(selected(DatasetOverlay::SyntheticPrefixReuseFraction(
            fraction,
        )));
    }
    if let Some(ratio) = args.canonical_dataset.prefix_reuse_ratio {
        overlays.push(selected(DatasetOverlay::SyntheticPrefixReuseRatio(ratio)));
    }
    if let Some(rankings) = rankings_flag_overlay(args) {
        overlays.push(selected(DatasetOverlay::SyntheticRankings(rankings)));
    }
    if let Some(context_mode) = args.canonical_dataset.context_mode.as_deref() {
        overlays.push(selected(DatasetOverlay::ContextMode(Some(
            parse_context_mode(context_mode)?,
        ))));
    }
    if args.canonical_dataset.session_turn_delay_mean.is_some()
        || args.canonical_dataset.session_turn_delay_stddev.is_some()
    {
        overlays.push(selected(DatasetOverlay::SyntheticTurnDelay {
            mean: args.canonical_dataset.session_turn_delay_mean,
            stddev: args.canonical_dataset.session_turn_delay_stddev,
        }));
    }
    if args.canonical_dataset.session_turns_mean.is_some()
        || args.canonical_dataset.session_turns_stddev.is_some()
    {
        overlays.push(selected(DatasetOverlay::SyntheticTurns {
            mean: packed_first(args.canonical_dataset.session_turns_mean.as_ref()),
            stddev: args.canonical_dataset.session_turns_stddev,
        }));
    }
    if let Some(ratio) = args.canonical_dataset.session_delay_ratio {
        overlays.push(selected(DatasetOverlay::SyntheticTurnDelayRatio(ratio)));
    }
    if args.canonical_dataset.audio_length_mean.is_some()
        || args.canonical_dataset.audio_length_stddev.is_some()
    {
        // A lone `--audio-length-stddev` is not refused here: the overlay
        // merges field-wise onto the config-authored audio subtable, and when
        // that subtable authors `length` as a dict carrying a `mean`, the
        // oracle's `deep_merge` keeps it, so `audio.length.mean` legitimately
        // supplies the mean. That is NOT true of a scalar-authored `length`
        // (`audio: {length: 3}`): `deep_merge` replaces the scalar with the
        // override's dict, so validation refuses
        // (`length.normal.mean Field required`) exactly as it does when the
        // dataset authors no audio subtable at all -- the latter is refused in
        // the materialization arm, the former is a recorded divergence. The
        // flag-only fill, which has no authored
        // document to merge against, refuses the lone stddev instead.
        overlays.push(selected(DatasetOverlay::SyntheticAudio(
            AudioOverlay::Length {
                mean: args.canonical_dataset.audio_length_mean,
                stddev: args.canonical_dataset.audio_length_stddev,
            },
        )));
    }
    if let Some(value) = args.canonical_dataset.audio_batch_size {
        overlays.push(selected(if selected_random_pool {
            DatasetOverlay::FileOptions(FileOptionsOverlay::AudioBatchSize(value))
        } else {
            DatasetOverlay::SyntheticAudio(AudioOverlay::BatchSize(value))
        }));
    }
    if let Some(value) = args.canonical_dataset.audio_num_channels {
        overlays.push(selected(DatasetOverlay::SyntheticAudio(
            AudioOverlay::Channels(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.audio_depths.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticAudio(
            AudioOverlay::Depths(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.audio_format.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticAudio(
            AudioOverlay::Format(canonical_media_enum(value, AUDIO_FORMATS)),
        )));
    }
    if let Some(value) = args.canonical_dataset.audio_sample_rates.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticAudio(
            AudioOverlay::SampleRates(value.into_iter().map(normalize_sample_rate_khz).collect()),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_batch_size {
        overlays.push(selected(if selected_random_pool {
            DatasetOverlay::FileOptions(FileOptionsOverlay::VideoBatchSize(value))
        } else {
            DatasetOverlay::SyntheticVideo(VideoOverlay::BatchSize(value))
        }));
    }
    if let Some(value) = args.canonical_dataset.video_width {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::Width(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_height {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::Height(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_duration {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::Duration(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_fps {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(VideoOverlay::Fps(
            value,
        ))));
    }
    if let Some(value) = args.canonical_dataset.video_format.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::Format(canonical_media_enum(value, VIDEO_FORMATS)),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_codec.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::Codec(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_synth_type.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::SynthType(canonical_media_enum(value, VIDEO_SYNTH_TYPES)),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_audio_num_channels {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::AudioChannels(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_audio_sample_rate {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::AudioSampleRate(normalize_sample_rate_khz(value)),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_audio_codec.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::AudioCodec(value),
        )));
    }
    if let Some(value) = args.canonical_dataset.video_audio_depth {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::AudioDepth(value),
        )));
    }
    if args.canonical_dataset.image_width_mean.is_some()
        || args.canonical_dataset.image_width_stddev.is_some()
    {
        // Like the audio length overlay, a lone `--image-width-stddev` merges
        // onto the config-authored dimension, whose dict-authored `mean` may
        // supply it; a scalar-authored dimension is replaced by the override
        // and refused, as is a dataset with no image subtable (the former is a
        // recorded divergence, the latter is refused in the materialization
        // arm). The flag-only fill refuses the lone stddev instead.
        overlays.push(selected(DatasetOverlay::SyntheticImage(
            ImageOverlay::Width {
                mean: args.canonical_dataset.image_width_mean,
                stddev: args.canonical_dataset.image_width_stddev,
            },
        )));
    }
    if args.canonical_dataset.image_height_mean.is_some()
        || args.canonical_dataset.image_height_stddev.is_some()
    {
        overlays.push(selected(DatasetOverlay::SyntheticImage(
            ImageOverlay::Height {
                mean: args.canonical_dataset.image_height_mean,
                stddev: args.canonical_dataset.image_height_stddev,
            },
        )));
    }
    if let Some(batch_size) = args.canonical_dataset.image_batch_size {
        overlays.push(selected(if selected_random_pool {
            DatasetOverlay::FileOptions(FileOptionsOverlay::ImageBatchSize(batch_size))
        } else {
            DatasetOverlay::SyntheticImage(ImageOverlay::BatchSize(batch_size))
        }));
    }
    if let Some(format) = args.canonical_dataset.image_format.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticImage(
            ImageOverlay::Format(canonical_media_enum(format, IMAGE_FORMATS)),
        )));
    }
    if let Some(source) = args.canonical_dataset.image_source.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticImage(
            ImageOverlay::Source(source),
        )));
    }
    if let Some(source_sampling) = args.canonical_dataset.image_source_sampling.clone() {
        overlays.push(selected(DatasetOverlay::SyntheticImage(
            ImageOverlay::SourceSampling(canonical_media_enum(
                source_sampling,
                IMAGE_SOURCE_SAMPLINGS,
            )),
        )));
    }
    if args.canonical_dataset.prefetch_media_urls {
        overlays.push(selected(DatasetOverlay::PrefetchMediaUrls(true)));
    }
    if let Some(enabled) = cli_end_conversation_on_truncation(args) {
        overlays.push(selected(DatasetOverlay::EndConversationOnTruncation(
            enabled,
        )));
    }
    Ok(())
}

/// The oracle's override-path implicit media batch
/// (`apply_implicit_media_batch_override`, pinned ai-dynamo/aiperf @
/// 62510dc2b): when a
/// CLI media flag shapes a modality's subtable and neither the CLI nor the
/// authored YAML dataset names a `batch_size` for it, the override
/// materializes `batch_size = 1`. The model default `0` means "disabled", so
/// without this a flag that shapes a modality the authored dataset declares but
/// leaves unbatched resolves to a disabled modality and the request silently
/// degrades to text-only.
///
/// Unlike the CLI-only fill's trigger sets ([`implicit_audio_batch`] /
/// [`implicit_image_batch`] / [`implicit_video_batch`]), this path keys off
/// *any* flag that builds the subtable (`_build_images` / `_build_audio` /
/// `_build_video`), so the plain `format` flag enables the modality here even
/// though it does not on the CLI-only path.
///
/// Both an omitted `batchSize` and an explicit zero lower to the model default
/// `0`. The caller passes the authored presence bit ([`AuthoredMediaBatch`]) to
/// distinguish them: an explicit `batchSize: 0` stays disabled, exactly as the
/// oracle's raw-key check leaves it.
fn push_implicit_media_batch_overlays(
    overlays: &mut Vec<CanonicalOverlay>,
    args: &DatasetLoweringArgs,
    datasets: &[Dataset],
    authored: AuthoredMediaBatch,
) {
    let d = &args.canonical_dataset;
    // A selecting flag replaces the dataset wholesale; the override path does
    // not apply.
    if d.input_file.is_some()
        || d.public_dataset.is_some()
        || d.hf_weka_dataset.is_some()
        || d.hf_mooncake_dataset.is_some()
        || d.hf_dataset.is_some()
    {
        return;
    }
    // The overlay selector targets the single authored dataset; a different
    // count is a plan error the selector itself reports.
    let [dataset] = datasets else {
        return;
    };
    let Dataset::Synthetic(synthetic) = dataset else {
        return;
    };
    let selected = |overlay| {
        CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay,
        })
    };
    let images_unbatched = !authored.images
        && synthetic
            .images
            .as_ref()
            .is_none_or(|images| images.batch_size == 0);
    let audio_unbatched = !authored.audio
        && synthetic
            .audio
            .as_ref()
            .is_none_or(|audio| audio.batch_size == 0);
    let video_unbatched = !authored.video
        && synthetic
            .video
            .as_ref()
            .is_none_or(|video| video.batch_size == 0);
    if images_unbatched
        && d.image_batch_size.is_none()
        && (d.image_format.is_some()
            || d.image_width_mean.is_some()
            || d.image_width_stddev.is_some()
            || d.image_height_mean.is_some()
            || d.image_height_stddev.is_some()
            || d.image_source.is_some()
            || d.image_source_sampling.is_some())
    {
        overlays.push(selected(DatasetOverlay::SyntheticImage(
            ImageOverlay::BatchSize(1),
        )));
    }
    if audio_unbatched
        && d.audio_batch_size.is_none()
        && (d.audio_length_mean.is_some()
            || d.audio_length_stddev.is_some()
            || d.audio_format.is_some()
            || d.audio_depths.is_some()
            || d.audio_sample_rates.is_some()
            || d.audio_num_channels.is_some())
    {
        overlays.push(selected(DatasetOverlay::SyntheticAudio(
            AudioOverlay::BatchSize(1),
        )));
    }
    if video_unbatched
        && d.video_batch_size.is_none()
        && (d.video_width.is_some()
            || d.video_height.is_some()
            || d.video_duration.is_some()
            || d.video_fps.is_some()
            || d.video_format.is_some()
            || d.video_codec.is_some()
            || d.video_synth_type.is_some()
            || d.video_audio_num_channels.is_some()
            || d.video_audio_sample_rate.is_some()
            || d.video_audio_codec.is_some()
            || d.video_audio_depth.is_some())
    {
        overlays.push(selected(DatasetOverlay::SyntheticVideo(
            VideoOverlay::BatchSize(1),
        )));
    }
}

/// The sparse rankings overlay from the six `--rankings-*` flags: `None` when
/// none was given, otherwise a `Rankings` carrying only the flagged fields.
/// Unset fields stay `None` so materialization merges field-wise; see
/// `merge_length_overlay`'s doc comment for the oracle contract.
pub fn rankings_flag_overlay(args: &DatasetLoweringArgs) -> Option<Rankings> {
    if args.canonical_dataset.rankings_passages_mean.is_none()
        && args.canonical_dataset.rankings_passages_stddev.is_none()
        && args
            .canonical_dataset
            .rankings_passages_prompt_token_mean
            .is_none()
        && args
            .canonical_dataset
            .rankings_passages_prompt_token_stddev
            .is_none()
        && args
            .canonical_dataset
            .rankings_query_prompt_token_mean
            .is_none()
        && args
            .canonical_dataset
            .rankings_query_prompt_token_stddev
            .is_none()
    {
        return None;
    }
    Some(Rankings {
        passages: Distribution {
            mean: args.canonical_dataset.rankings_passages_mean,
            stddev: args.canonical_dataset.rankings_passages_stddev,
            ..Distribution::default()
        },
        passage_tokens: Distribution {
            mean: args.canonical_dataset.rankings_passages_prompt_token_mean,
            stddev: args.canonical_dataset.rankings_passages_prompt_token_stddev,
            ..Distribution::default()
        },
        query_tokens: Distribution {
            mean: args.canonical_dataset.rankings_query_prompt_token_mean,
            stddev: args.canonical_dataset.rankings_query_prompt_token_stddev,
            ..Distribution::default()
        },
    })
}

pub(crate) fn apply_trace_synthesis_overlays(
    overlays: &mut Vec<CanonicalOverlay>,
    args: &DatasetLoweringArgs,
    selected_trace_synthesis_dataset: bool,
    selected_sampler_trace_dataset: bool,
) -> Result<()> {
    let selected = |overlay| {
        CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::TraceSynthesis(overlay),
        })
    };
    if let Some(value) = args.canonical_dataset.synthesis_speedup_ratio {
        overlays.push(selected(TraceSynthesisOverlay::SpeedupRatio(value)));
    }
    if let Some(value) = args.canonical_dataset.synthesis_prefix_len_multiplier {
        overlays.push(selected(TraceSynthesisOverlay::PrefixLenMultiplier(value)));
    }
    if let Some(value) = args.canonical_dataset.synthesis_prefix_root_multiplier {
        overlays.push(selected(TraceSynthesisOverlay::PrefixRootMultiplier(value)));
    }
    if let Some(value) = args.canonical_dataset.synthesis_prompt_len_multiplier {
        overlays.push(selected(TraceSynthesisOverlay::PromptLenMultiplier(value)));
    }
    if let Some(value) = args.canonical_dataset.synthesis_output_len_multiplier {
        overlays.push(selected(TraceSynthesisOverlay::OutputLenMultiplier(value)));
    }
    if let Some(value) = args.canonical_dataset.synthesis_max_isl {
        overlays.push(selected(TraceSynthesisOverlay::MaxIsl(value)));
    }
    if let Some(value) = args.canonical_dataset.synthesis_max_osl {
        overlays.push(selected(TraceSynthesisOverlay::MaxOsl(value)));
    }
    if let Some(value) = args.canonical_dataset.max_context_length {
        overlays.push(selected(TraceSynthesisOverlay::MaxContextLength(value)));
    }
    if let Some(value) = args.canonical_dataset.trace_idle_gap_cap_seconds {
        overlays.push(selected(TraceSynthesisOverlay::IdleGapCapSeconds(value)));
    }
    if let Some(value) = args.canonical_dataset.allow_dataset_wrap {
        overlays.push(selected(TraceSynthesisOverlay::AllowDatasetWrap(value)));
    }
    if args.canonical_dataset.use_think_time_only {
        overlays.push(selected(TraceSynthesisOverlay::UseThinkTimeOnly(true)));
    }
    if let Some(value) = args
        .random_seed
        .flatten()
        .filter(|_| selected_trace_synthesis_dataset)
    {
        overlays.push(selected(TraceSynthesisOverlay::TStarRandomSeed(value)));
    }
    if let Some(value) = args
        .canonical_dataset
        .dataset_sampling_strategy
        .as_ref()
        .filter(|_| selected_sampler_trace_dataset)
        .cloned()
    {
        overlays.push(selected(TraceSynthesisOverlay::DatasetSamplingStrategy(
            value,
        )));
    }
    // `--cache-bust` is consumed as `synthesis.cache_bust_target` on
    // trace-synthesis datasets (the dataset-level `cache_bust` arm does not
    // reach that path); gate on the selection so other file/public datasets
    // keep only the dataset-level routing.
    if let Some(value) = args
        .canonical_dataset
        .cache_bust
        .as_deref()
        .filter(|_| selected_trace_synthesis_dataset)
    {
        overlays.push(selected(TraceSynthesisOverlay::CacheBustTarget(
            parse_cache_bust(value)?.target,
        )));
    }
    Ok(())
}

pub(crate) fn apply_file_option_overlays(
    overlays: &mut Vec<CanonicalOverlay>,
    args: &DatasetLoweringArgs,
) {
    let apply = |overlays: &mut Vec<CanonicalOverlay>, overlay| {
        overlays.push(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::FileOptions(overlay),
        }));
    };
    if args.uuid_and_strip {
        apply(overlays, FileOptionsOverlay::UuidAndStrip);
    }
    if let Some(value) = args.canonical_dataset.trace_session_sample_ratio {
        apply(overlays, FileOptionsOverlay::TraceSessionSampleRatio(value));
    }
    if let Some(value) = args.canonical_dataset.max_idle_gap_cap_seconds {
        apply(overlays, FileOptionsOverlay::MaxIdleGapCapSeconds(value));
    }
    if let Some(value) = args.canonical_dataset.replay_speedup {
        apply(overlays, FileOptionsOverlay::ReplaySpeedup(value));
    }
    let open_loop = args
        .canonical_dataset
        .open_loop_replay
        .or(args.canonical_dataset.no_open_loop_replay.then_some(false));
    if let Some(value) = open_loop {
        apply(overlays, FileOptionsOverlay::OpenLoopReplay(value));
    }
    if args.canonical_dataset.open_loop_strict {
        apply(overlays, FileOptionsOverlay::OpenLoopStrict(true));
    }
    if args.canonical_dataset.omit_kv_hints {
        apply(overlays, FileOptionsOverlay::OmitKvHints(true));
    }
    if let Some(value) = args.canonical_dataset.agent_harness_headers.clone() {
        apply(overlays, FileOptionsOverlay::HarnessHeaders(value));
    }
    if args.canonical_dataset.dynamo_session_final {
        apply(overlays, FileOptionsOverlay::DynamoSessionFinal(true));
    }
    if let Some(value) = args.canonical_dataset.agent_arrival_rate_scale {
        apply(overlays, FileOptionsOverlay::ArrivalRateScale(value));
    }
    if args.canonical_dataset.plan_fidelity_gate {
        apply(overlays, FileOptionsOverlay::PlanFidelityGate(true));
    }
    if let Some(value) = args.canonical_dataset.agent_salt.clone() {
        apply(overlays, FileOptionsOverlay::Salt(value));
    }
    if let Some(value) = args.canonical_dataset.agent_execution_nonce.clone() {
        apply(overlays, FileOptionsOverlay::ExecutionNonce(value));
    }
    if let Some(value) = args
        .canonical_dataset
        .force_min_tokens
        .or(args.canonical_dataset.no_force_min_tokens.then_some(false))
    {
        apply(overlays, FileOptionsOverlay::ForceMinTokens(value));
    }
}

pub(crate) fn apply_recorded_agent_graph_overlays(
    overlays: &mut Vec<CanonicalOverlay>,
    args: &DatasetLoweringArgs,
) -> Result<()> {
    let apply = |overlays: &mut Vec<CanonicalOverlay>, overlay| {
        overlays.push(CanonicalOverlay::Dataset(SelectedDatasetOverlay {
            selector: DatasetSelector::Only,
            overlay: DatasetOverlay::RecordedAgentGraph(overlay),
        }));
    };
    if let Some(value) = args.canonical_dataset.graph_recording_source.as_deref() {
        apply(
            overlays,
            RecordedAgentGraphOverlay::SourceFormat(recorded_agent_source_format(value)?),
        );
    }
    if let Some(value) = args.canonical_dataset.graph_include_subagents {
        apply(overlays, RecordedAgentGraphOverlay::IncludeSubagents(value));
    }
    if let Some(value) = args.canonical_dataset.graph_replay_root.clone() {
        apply(overlays, RecordedAgentGraphOverlay::ReplayRoot(value));
    }
    if args.canonical_dataset.graph_execute_tools {
        apply(overlays, RecordedAgentGraphOverlay::ExecuteTools(true));
    }
    if let Some(value) = args.canonical_dataset.graph_tool_image.clone() {
        apply(overlays, RecordedAgentGraphOverlay::ToolImage(value));
    }
    if let Some(value) = args.canonical_dataset.graph_pinch_image.clone() {
        apply(overlays, RecordedAgentGraphOverlay::PinchImage(value));
    }
    if let Some(value) = args.canonical_dataset.graph_tool_command_timeout {
        apply(
            overlays,
            RecordedAgentGraphOverlay::CommandTimeoutSeconds(value),
        );
    }
    if let Some(value) = args.canonical_dataset.graph_tool_container_stop_timeout {
        apply(
            overlays,
            RecordedAgentGraphOverlay::ContainerStopTimeoutSeconds(value),
        );
    }
    if let Some(value) = args.canonical_dataset.graph_tool_session_close_grace {
        apply(
            overlays,
            RecordedAgentGraphOverlay::SessionCloseGraceSeconds(value),
        );
    }
    if args.canonical_dataset.graph_emit_warmup {
        apply(overlays, RecordedAgentGraphOverlay::EmitWarmup(true));
    }
    if args.canonical_dataset.graph_resume {
        apply(overlays, RecordedAgentGraphOverlay::Resume(true));
    }
    if let Some(value) = args.canonical_dataset.graph_playback_output.clone() {
        apply(overlays, RecordedAgentGraphOverlay::PlaybackOutput(value));
    }
    if let Some(value) = args
        .canonical_dataset
        .graph_atif_aggregated_steps
        .as_deref()
    {
        let policy = value
            .parse::<AtifAggregatedStepPolicy>()
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        apply(
            overlays,
            RecordedAgentGraphOverlay::AtifAggregatedSteps(policy),
        );
    }
    Ok(())
}

pub fn has_recorded_agent_graph_flags(args: &CanonicalDatasetArgs) -> bool {
    args.graph_recording_source.is_some()
        || args.graph_include_subagents.is_some()
        || args.graph_replay_root.is_some()
        || args.graph_execute_tools
        || args.graph_tool_image.is_some()
        || args.graph_pinch_image.is_some()
        || args.graph_tool_command_timeout.is_some()
        || args.graph_tool_container_stop_timeout.is_some()
        || args.graph_tool_session_close_grace.is_some()
        || args.graph_emit_warmup
        || args.graph_resume
        || args.graph_playback_output.is_some()
        || args.graph_atif_aggregated_steps.is_some()
}

pub(crate) fn recorded_agent_graph_from_args(
    args: &DatasetLoweringArgs,
) -> Result<RecordedAgentGraphConfig> {
    let mut graph = RecordedAgentGraphConfig::default();
    if let Some(value) = args.canonical_dataset.graph_recording_source.as_deref() {
        graph.source_format = recorded_agent_source_format(value)?;
    }
    graph.include_subagents = args.canonical_dataset.graph_include_subagents;
    graph.replay_root = args.canonical_dataset.graph_replay_root.clone();
    graph.execute_tools = args.canonical_dataset.graph_execute_tools;
    graph.tool_image = args.canonical_dataset.graph_tool_image.clone();
    graph.pinch_image = args.canonical_dataset.graph_pinch_image.clone();
    graph.command_timeout_seconds = args.canonical_dataset.graph_tool_command_timeout;
    if let Some(value) = args.canonical_dataset.graph_tool_container_stop_timeout {
        graph.container_stop_timeout_seconds = value;
    }
    if let Some(value) = args.canonical_dataset.graph_tool_session_close_grace {
        graph.session_close_grace_seconds = value;
    }
    graph.emit_warmup = args.canonical_dataset.graph_emit_warmup;
    graph.resume = args.canonical_dataset.graph_resume;
    graph.playback_output = args.canonical_dataset.graph_playback_output.clone();
    if let Some(value) = args
        .canonical_dataset
        .graph_atif_aggregated_steps
        .as_deref()
    {
        graph.atif_aggregated_steps = value
            .parse::<AtifAggregatedStepPolicy>()
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
    }
    Ok(graph)
}

pub fn resolved_cli_entries(args: &DatasetLoweringArgs) -> Option<u32> {
    explicit_or_conversation_entries(args).or_else(|| {
        args.request_count
            .as_deref()
            .and_then(|values| values.iter().max())
            .map(|value| u32::try_from(*value).unwrap_or(u32::MAX))
    })
}

/// `--num-dataset-entries`, else the `--num-conversations` max backfill —
/// without the `--request-count` fallback. Oracle override mode
/// (`_apply_dataset_override`, pinned
/// ai-dynamo/aiperf @ a8e3dc7c): only conversation-count flags feed `entries`
/// when a `--config` file is in play, because a request-count override
/// "would reset a YAML entry count from an unrelated loadgen flag" (oracle
/// test `test_request_count_does_not_become_dataset_entries`).
pub(crate) fn explicit_or_conversation_entries(args: &DatasetLoweringArgs) -> Option<u32> {
    args.canonical_dataset.num_dataset_entries.or_else(|| {
        args.num_conversations
            .as_deref()
            .and_then(|values| values.iter().max())
            .copied()
    })
}

pub fn selected_cli_file_format(args: &CanonicalDatasetArgs) -> Option<&str> {
    args.graph_format
        .as_deref()
        .or(args.custom_dataset_type.as_deref())
}

/// Whether a format's `--input-file` path is kept as the user authored it
/// rather than canonicalized.
///
/// The reasons differ by format, and only two of the three are about no-follow:
///
/// - `agent_recording` keeps its recorded-source components intact for
///   no-follow acquisition, so resolving the path would hide a symlink from
///   that open;
/// - `generated_agent`'s profile is untrusted input that must be
///   opened no-follow, for the same reason;
/// - `h_cua_perf` is here for identity, not for no-follow: its oracle manifest
///   and digest identity use the authored filename. Its loader follows
///   symlinks deliberately — a local `h_cua_perf` build may be an HF-cache
///   symlink, and the planning probe skips the no-follow read for it
///   (the `aiperf` profile module, `trace_first_record_has_timestamp`).
///
/// The path is still made absolute in every case — it is only left unresolved.
/// The graph commands take the same stance for the same reason, on the path the
/// user gave rather than a canonicalized one.
pub(crate) fn keeps_authored_input_path(format: Option<&str>) -> bool {
    format.is_some_and(is_h_cua_perf_format)
        || matches!(format, Some("agent_recording" | "generated_agent"))
}

/// Whether an `--input-file` value is a remote reference (`hf://`, `s3://`,
/// `https://`) rather than a local path.
///
/// A remote reference is not a filesystem path, so canonicalizing it would fail
/// with a bare "No such file or directory". It is kept exactly as authored; the
/// engine's file-dataset adapter materializes it into the dataset cache and
/// replaces it with the local path before the loaders run.
pub fn is_remote_input_path(path: &std::path::Path) -> bool {
    crate::dataset::remote_ref::is_remote_ref(&path.to_string_lossy())
}

#[cfg(test)]
mod catalog_authoring_tests {
    use super::*;

    #[test]
    fn every_catalog_name_resolves_identically_to_the_explicit_selector() {
        for (name, meta) in aiperf_core::config::model::public_catalog::catalog_entries() {
            // A single-file entry cannot resolve without the subset naming its
            // file, so it is selected with one and compared resolved.
            let is_hub_file =
                aiperf_core::config::model::public_catalog::is_hub_file_source(&meta.source);
            let mut item = PartialDataset {
                dataset_type: AuthoredValue::Explicit("public".to_owned()),
                name: AuthoredValue::Explicit(name.to_uppercase().replace('_', "-")),
                hf_subset: if is_hub_file {
                    AuthoredValue::Explicit("model/public".to_owned())
                } else {
                    AuthoredValue::default()
                },
                ..Default::default()
            };
            let origin = DatasetOrigin::Document {
                has_trajectory_window: false,
            };
            let by_name = lower_dataset_item(&item, &origin).unwrap();
            let Dataset::Public(public) = &by_name else {
                panic!("public catalog entry")
            };
            assert_eq!(public.name, name);
            assert_eq!(public.format, meta.format);
            let expected_source = if is_hub_file {
                aiperf_core::config::model::public_catalog::resolve_hub_file_source(
                    name,
                    &meta.source,
                    Some("model/public"),
                )
                .unwrap()
            } else {
                meta.source.clone()
            };
            assert_eq!(public.source, expected_source);
            assert_eq!(public.options, meta.options);
            item.name = AuthoredValue::Explicit("separate-plan-identity".to_owned());
            item.dataset = AuthoredValue::Explicit(name.to_owned());
            let by_selector = lower_dataset_item(&item, &origin).unwrap();
            assert_eq!(
                serde_json::to_value(by_name).unwrap(),
                serde_json::to_value(by_selector).unwrap()
            );
        }
    }

    #[test]
    fn selector_provenance_and_generic_source_guidance_are_not_conflated() {
        let item = PartialDataset {
            name: AuthoredValue::Explicit("private-canary".to_owned()),
            ..Default::default()
        };
        let error = DatasetAuthoringError::from_lowering(
            anyhow!("unknown public dataset private-canary"),
            0,
            false,
        )
        .for_item(&item);
        assert_eq!(error.path(), "benchmark.dataset.name");
        assert!(!error.message().contains("private-canary"));
        assert!(!format!("{error:?}").contains("private-canary"));
        let hint = dataset_authoring_guidance("benchmark.dataset.source.dataset");
        assert!(hint.contains("non-empty repository, not a catalog id"));
        assert!(!hint.contains("accepted dataset values"));
        let hint = dataset_authoring_guidance("benchmark.dataset.*");
        assert!(hint.contains("source") && hint.contains("prompts"));
    }

    /// Prompts and prompts.isl are optional (an absent ISL lowers to the
    /// oracle's text-disabled shape), so the guidance for either path must
    /// not tell the author that ISL is required.
    #[test]
    fn synthetic_prompt_guidance_describes_isl_as_optional() {
        for path in [
            "benchmark.dataset.prompts",
            "benchmark.dataset.prompts.isl",
            "benchmark.datasets[0].prompts.isl",
        ] {
            let hint = dataset_authoring_guidance(path);
            assert!(!hint.contains("require"), "{path}: {hint}");
            assert!(
                hint.contains("positive expected input length"),
                "{path}: {hint}"
            );
            assert!(!hint.contains("positive mean"), "{path}: {hint}");
            assert!(
                hint.contains("prompts and prompts.isl are optional"),
                "{path}: {hint}"
            );
            assert!(hint.contains("disables text"), "{path}: {hint}");
            assert!(
                hint.contains("even when sequenceDistribution is authored"),
                "{path}: {hint}"
            );
        }
        let fallback = dataset_authoring_guidance("benchmark.dataset.unknown");
        assert!(
            fallback.contains("until prompts.isl has a positive expected input length"),
            "{fallback}"
        );
        assert!(
            fallback.contains("sequenceDistribution supplies lengths but does not enable text"),
            "{fallback}"
        );
        // Fixed scalar ISL uses `value`, not `mean`, and is enabled by a
        // positive expected input length; the guidance cannot require `mean`.
        let scalar = ConfigDistribution::Scalar(550.0).into_distribution();
        assert_eq!(scalar.value, Some(550.0));
        assert_eq!(scalar.mean, None);
        assert!(scalar.value.is_some_and(|value| value > 0.0));
    }

    /// An envelope refusal is value-free: its guidance is the whole
    /// explanation, so rendering it must not repeat that guidance in the
    /// `local_detail` slot. Item lowering keeps both halves, because its
    /// `local_detail` is the value-bearing explanation and its `message` is
    /// the value-free guidance.
    #[test]
    fn envelope_refusals_render_their_guidance_once() {
        for rule in [
            DatasetEnvelopeRule::Sources,
            DatasetEnvelopeRule::ListLength,
            DatasetEnvelopeRule::Name,
        ] {
            let error = DatasetAuthoringError::envelope(rule);
            let guidance = error.message().to_owned();
            let rendered = error.to_string();
            assert_eq!(
                rendered,
                format!("{}: {}", error.path(), guidance),
                "an envelope refusal renders `path: guidance`, with no repeated \
                 local detail"
            );
            assert_eq!(
                rendered.matches(guidance.as_str()).count(),
                1,
                "guidance must appear exactly once: {rendered}"
            );
        }

        // `Sources` is the common authoring mistake; pin its exact rendering.
        assert_eq!(
            DatasetAuthoringError::envelope(DatasetEnvelopeRule::Sources).to_string(),
            "benchmark: Config-v2 requires exactly one finite dataset or \
             benchmark.dataset_streams; accepted owners: dataset, datasets (one \
             item), dataset_streams; do not combine owners"
        );

        // A lowering refusal still renders its value-bearing detail and its
        // guidance, separated by `; `.
        let lowering = DatasetAuthoringError::from_lowering(
            anyhow!("unknown public dataset private-canary"),
            0,
            false,
        );
        let rendered = lowering.to_string();
        assert!(
            rendered.contains("unknown public dataset private-canary"),
            "{rendered}"
        );
        assert!(rendered.contains("; "), "{rendered}");
        assert!(rendered.starts_with("benchmark."), "{rendered}");
    }

    /// The Config-v2 file grammar's options-bag refusal may name
    /// `--dataset-filter` only for a format whose file loader actually reads
    /// loader options. `fill_file_dataset` refuses the flag for every other
    /// format, so naming it there would send the reader to a remedy that
    /// cannot work.
    #[test]
    fn file_options_bag_names_the_filter_channel_only_when_the_format_reads_options() {
        let item = |format: Option<&str>| PartialDataset {
            dataset_type: AuthoredValue::Explicit("file".to_owned()),
            format: format.map_or(AuthoredValue::Absent, |format| {
                AuthoredValue::Explicit(format.to_owned())
            }),
            options: AuthoredValue::Explicit(serde_json::Map::from_iter([(
                "prompt_column".to_owned(),
                Value::String("instruction".to_owned()),
            )])),
            ..Default::default()
        };
        let refusal = |format: Option<&str>| {
            DatasetAuthoringError::from_lowering(
                anyhow!("file Config-v2 dataset rejects public dataset selectors"),
                0,
                false,
            )
            .for_item(&item(format))
        };

        let reads_options = refusal(Some("hf_instruction_response"));
        assert_eq!(reads_options.path(), "benchmark.dataset.options");
        assert!(
            reads_options.message().contains("--dataset-filter"),
            "{}",
            reads_options.message()
        );

        // `sharegpt` is admitted at format granularity but consumes only three
        // keys, so its refusal names those keys rather than the generic
        // `key=value` guidance — and never `prompt_column`, which it does not
        // read.
        let sharegpt = refusal(Some("sharegpt"));
        assert_eq!(sharegpt.path(), "benchmark.dataset.options");
        let message = sharegpt.message();
        assert!(message.contains("--input-file route"), "{message}");
        for key in [
            "min_sequence_tokens",
            "max_prompt_tokens",
            "max_total_tokens",
        ] {
            assert!(message.contains(key), "{key} missing from: {message}");
        }
        assert!(!message.contains("prompt_column"), "{message}");

        // A format the file route refuses `--dataset-filter` for must name no
        // flag, and neither may an auto-detected format.
        for format in [Some("single_turn"), Some("mooncake_trace"), None] {
            let refusal = refusal(format);
            assert_eq!(refusal.path(), "benchmark.dataset.options");
            assert!(
                !refusal.message().contains("--dataset-filter"),
                "{format:?}: {}",
                refusal.message()
            );
        }
    }

    /// Baseten replay options survive an omitted format for loader detection;
    /// a different explicit loader still fails at authoring time.
    #[test]
    fn baseten_replay_options_allow_auto_detection_but_not_another_format() {
        let item = |format: Option<&str>| PartialDataset {
            dataset_type: AuthoredValue::Explicit("file".to_owned()),
            format: format.map_or(AuthoredValue::Absent, |format| {
                AuthoredValue::Explicit(format.to_owned())
            }),
            path: AuthoredValue::Explicit("/tmp/trace.parquet".to_owned()),
            force_min_tokens: AuthoredValue::Explicit(false),
            ..Default::default()
        };
        let origin = DatasetOrigin::Document {
            has_trajectory_window: false,
        };
        let Dataset::File(file) = lower_dataset_item(&item(None), &origin).unwrap() else {
            panic!("file dataset")
        };
        assert_eq!(file.format, None);
        assert_eq!(file.options["force_min_tokens"], Value::Bool(false));

        let error = lower_dataset_item(&item(Some("single_turn")), &origin)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Baseten replay options require file format baseten_trace"),
            "{error}"
        );

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trace.parquet");
        std::fs::write(&path, b"fixture").unwrap();
        let mut args = DatasetLoweringArgs {
            canonical_dataset: CanonicalDatasetArgs::default(),
            random_seed: None,
            uuid_and_strip: false,
            request_count: None,
            num_conversations: None,
            resolved: None,
        };
        args.canonical_dataset.input_file = Some(path);
        args.canonical_dataset.no_force_min_tokens = true;
        let Dataset::File(file) = lower_cli_dataset_item(&args).unwrap() else {
            panic!("CLI file dataset")
        };
        assert_eq!(file.format, None);
        // Replay options arrive in the following sparse-overlay stage, not in
        // the initial CLI-built item; the full profile test pins that result.
    }

    /// Strict replay does not fabricate an authored open-loop field. The
    /// loader's default preserves behavior and the warning retains provenance.
    #[test]
    fn strict_replay_options_preserve_explicit_provenance() {
        let item = |open_loop_replay: Option<bool>| PartialDataset {
            dataset_type: AuthoredValue::Explicit("file".to_owned()),
            path: AuthoredValue::Explicit("/tmp/trace.parquet".to_owned()),
            open_loop_replay: open_loop_replay.map_or(AuthoredValue::Absent, |value| {
                AuthoredValue::Explicit(value)
            }),
            open_loop_strict: AuthoredValue::Explicit(true),
            ..Default::default()
        };
        let origin = DatasetOrigin::Document {
            has_trajectory_window: false,
        };
        let Dataset::File(strict) = lower_dataset_item(&item(None), &origin).unwrap() else {
            panic!("strict-only file dataset")
        };
        assert_eq!(strict.options["open_loop_strict"], Value::Bool(true));
        assert!(!strict.options.contains_key("open_loop_replay"));

        let Dataset::File(both) = lower_dataset_item(&item(Some(true)), &origin).unwrap() else {
            panic!("explicit open-loop file dataset")
        };
        assert_eq!(both.options["open_loop_strict"], Value::Bool(true));
        assert_eq!(both.options["open_loop_replay"], Value::Bool(true));
    }
}

#[cfg(test)]
mod dataset_filter_route_tests {
    use super::*;

    fn merge(
        format: Option<&str>,
        filters: &[&str],
        route: DatasetFilterRoute,
    ) -> Result<serde_json::Map<String, Value>> {
        let mut options = serde_json::Map::new();
        let filters = filters
            .iter()
            .map(|filter| (*filter).to_owned())
            .collect::<Vec<_>>();
        merge_dataset_filters(&mut options, &filters, format, &mut Vec::new(), route)?;
        Ok(options)
    }

    /// `spec_bench` reads `multi_turn` through `bool_option`, which requires a
    /// JSON boolean. `--dataset-filter` values are strings, so the merge must
    /// coerce this one key or the filter never reaches the composer.
    #[test]
    fn spec_bench_multi_turn_filter_becomes_a_json_boolean() {
        let options = merge(
            Some("spec_bench"),
            &["multi_turn=true"],
            DatasetFilterRoute::File,
        )
        .expect("spec_bench multi_turn is accepted");
        assert_eq!(options.get("multi_turn"), Some(&Value::Bool(true)));
    }

    #[test]
    fn spec_bench_multi_turn_filter_rejects_a_non_boolean() {
        let error = merge(
            Some("spec_bench"),
            &["multi_turn=yes"],
            DatasetFilterRoute::File,
        )
        .expect_err("a non-boolean multi_turn is refused");
        assert!(
            error
                .to_string()
                .contains("multi_turn for spec_bench requires true or false"),
            "{error}"
        );
    }

    /// The reserved-key refusal must not name a remedy that the route refuses:
    /// `--mooncake-trace-to-hf-mapping` is a public-dataset flag, and a file
    /// dataset's `entries` is never a source-row cap.
    #[test]
    fn file_route_reserved_key_names_no_public_only_remedy() {
        let error = merge(
            Some("mooncake_hf"),
            &["max_conversations=3"],
            DatasetFilterRoute::File,
        )
        .expect_err("reserved key is refused");
        let message = error.to_string();
        assert!(message.contains("reserved for mooncake_hf"), "{message}");
        assert!(!message.contains("--num-dataset-entries"), "{message}");
        assert!(
            !message.contains("--mooncake-trace-to-hf-mapping"),
            "{message}"
        );
    }

    #[test]
    fn public_route_reserved_key_names_the_public_flags() {
        let error = merge(
            Some("mooncake_hf"),
            &["mooncake_trace_to_hf_mapping=s1"],
            DatasetFilterRoute::Public,
        )
        .expect_err("reserved key is refused");
        let message = error.to_string();
        assert!(message.contains("--num-dataset-entries"), "{message}");
        assert!(
            message.contains("--mooncake-trace-to-hf-mapping"),
            "{message}"
        );
    }
}

#[cfg(test)]
mod keeps_authored_input_path_tests {
    use super::keeps_authored_input_path;

    /// Dropping a format from this list canonicalizes its `--input-file`,
    /// which resolves a symlink before the no-follow reader can refuse it —
    /// for `generated_agent` that silently disables the hostile-profile
    /// refusal on `aiperf profile`. The end-to-end proof is the
    /// `test_generated_agent_hostile_profile` e2e suite; this pins the list.
    #[test]
    fn untrusted_no_follow_sources_keep_the_authored_path() {
        for format in ["generated_agent", "agent_recording", "h_cua_perf"] {
            assert!(keeps_authored_input_path(Some(format)), "{format}");
        }
        for format in ["single_turn", "mooncake_trace", "weka_trace"] {
            assert!(!keeps_authored_input_path(Some(format)), "{format}");
        }
        assert!(!keeps_authored_input_path(None));
    }
}

/// Whether `format` is a trace loader that accepts the trace-synthesis knobs.
///
/// Mirrors the oracle's `plugins.is_trace_dataset` inventory
/// (`plugin/plugins.yaml` `is_trace: true`), which is the single gate the
/// Python converter applies: `_validate_synthesis_config` refuses synthesis
/// options on any other format, and `_auto_promotion_may_apply` refuses
/// trace auto-promotion for any other format. `baseten_trace` and
/// `sagemaker_data_capture` are trace loaders there too, so both belong here.
///
/// The per-format limits on what synthesis may change are the loader's own,
/// not this list's: `baseten_trace` rejects timestamp speedup and the three
/// hash-reshaping multipliers (`baseten_trace.py:283-305`, mirrored by
/// `build_file_dataset`) while accepting output-length synthesis and the
/// ISL/OSL caps; `sagemaker_data_capture` accepts the full transform and keeps
/// its recorded `messages`/`tools` (`sagemaker_data_capture.py:214-236`).
pub fn supports_trace_synthesis(format: &str) -> bool {
    is_h_cua_perf_format(format)
        || matches!(
            format,
            "mooncake_trace"
                | "bailian_trace"
                | "burst_gpt_trace"
                | "weka_trace"
                | "tracelab"
                | "baseten_trace"
                | "sagemaker_data_capture"
        )
}

#[cfg(test)]
mod media_default_tests {
    use super::*;

    fn lowering_args() -> DatasetLoweringArgs {
        DatasetLoweringArgs {
            canonical_dataset: CanonicalDatasetArgs::default(),
            random_seed: None,
            uuid_and_strip: false,
            request_count: None,
            num_conversations: None,
            resolved: None,
        }
    }

    fn synthetic_from(
        args: &DatasetLoweringArgs,
    ) -> aiperf_core::config::model::dataset::Synthetic {
        match lower_cli_dataset_item(args).expect("CLI dataset lowers") {
            Dataset::Synthetic(synthetic) => synthetic,
            other => panic!("expected a synthetic dataset, got {other:?}"),
        }
    }

    /// The Config-v2 media subtable defaults match the frozen schema
    /// and Python — `batch_size` 0 (disabled), image `format` `jpeg`, video
    /// `duration` 1.0 s.
    #[test]
    fn config_media_defaults_match_the_schema() {
        let images = ConfigImages::default().into_image_spec();
        assert_eq!(images.batch_size, 0);
        assert_eq!(images.format, "jpeg");
        assert_eq!(images.source_sampling, "random-with-replacement");

        let audio = ConfigAudio::default().into_audio_spec();
        assert_eq!(audio.batch_size, 0);
        assert_eq!(audio.format, "wav");

        let video = ConfigVideo::default().into_video_spec();
        assert_eq!(video.batch_size, 0);
        assert_eq!(video.duration, 1.0);
        assert_eq!(video.format, "webm");
        assert_eq!(video.synth_type, "moving_shapes");
    }

    /// The CLI-only implicit batch of 1 applies to a modality's shape
    /// flags only. `--image-format` shapes the subtable but leaves it disabled;
    /// `--image-width-mean` enables it at batch 1.
    #[test]
    fn cli_only_implicit_batch_applies_to_shape_flags_only() {
        let mut args = lowering_args();
        args.canonical_dataset.image_format = Some("png".to_owned());
        assert_eq!(synthetic_from(&args).images.expect("images").batch_size, 0);

        let mut args = lowering_args();
        args.canonical_dataset.image_width_mean = Some(512.0);
        assert_eq!(synthetic_from(&args).images.expect("images").batch_size, 1);

        let mut args = lowering_args();
        args.canonical_dataset.audio_format = Some("mp3".to_owned());
        assert_eq!(synthetic_from(&args).audio.expect("audio").batch_size, 0);

        let mut args = lowering_args();
        args.canonical_dataset.audio_length_mean = Some(1.0);
        assert_eq!(synthetic_from(&args).audio.expect("audio").batch_size, 1);

        let mut args = lowering_args();
        args.canonical_dataset.video_format = Some("mp4".to_owned());
        assert_eq!(synthetic_from(&args).video.expect("video").batch_size, 0);

        let mut args = lowering_args();
        args.canonical_dataset.video_duration = Some(1.0);
        assert_eq!(synthetic_from(&args).video.expect("video").batch_size, 1);

        // An explicit batch size always wins over the implicit default.
        let mut args = lowering_args();
        args.canonical_dataset.image_width_mean = Some(512.0);
        args.canonical_dataset.image_batch_size = Some(3);
        assert_eq!(synthetic_from(&args).images.expect("images").batch_size, 3);
    }

    /// Authored media enum tokens resolve case- and
    /// dash/underscore-insensitively to the canonical spelling the run wire's
    /// strict enum decodes.
    #[test]
    fn media_enum_tokens_normalize_to_their_canonical_spelling() {
        let mut args = lowering_args();
        args.canonical_dataset.image_format = Some("PNG".to_owned());
        args.canonical_dataset.image_source_sampling = Some("RANDOM_WITH_REPLACEMENT".to_owned());
        let images = synthetic_from(&args).images.expect("images");
        assert_eq!(images.format, "png");
        assert_eq!(images.source_sampling, "random-with-replacement");

        let mut args = lowering_args();
        args.canonical_dataset.audio_format = Some("MP3".to_owned());
        assert_eq!(synthetic_from(&args).audio.expect("audio").format, "mp3");

        let mut args = lowering_args();
        args.canonical_dataset.video_format = Some("WEBM".to_owned());
        args.canonical_dataset.video_synth_type = Some("Moving-Shapes".to_owned());
        let video = synthetic_from(&args).video.expect("video");
        assert_eq!(video.format, "webm");
        assert_eq!(video.synth_type, "moving_shapes");
    }

    fn video_batch_overlays(overlays: &[CanonicalOverlay]) -> usize {
        overlays
            .iter()
            .filter(|overlay| {
                matches!(
                    overlay,
                    CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                        overlay: DatasetOverlay::SyntheticVideo(VideoOverlay::BatchSize(1)),
                        ..
                    })
                )
            })
            .count()
    }

    /// The override path covers **video** as well as images and audio.
    /// The oracle's `apply_implicit_media_batch_override` iterates
    /// `("images", "audio", "video")` (pinned ai-dynamo/aiperf @ 62510dc2b), so a CLI video
    /// flag that shapes a video subtable the authored dataset leaves unbatched
    /// gains the implicit batch of 1 — without it the model default 0 would
    /// silently drop video. The image and audio halves of this function are
    /// covered by `media_size_default_tests`.
    #[test]
    fn override_path_materializes_the_implicit_video_batch() {
        let mut args = lowering_args();
        args.canonical_dataset.video_duration = Some(2.0);
        let datasets = vec![default_dataset()];
        let mut overlays = Vec::new();
        push_implicit_media_batch_overlays(
            &mut overlays,
            &args,
            &datasets,
            AuthoredMediaBatch::default(),
        );
        assert_eq!(video_batch_overlays(&overlays), 1);

        // A modality with no shaping flag gets no implicit batch.
        let mut overlays = Vec::new();
        push_implicit_media_batch_overlays(
            &mut overlays,
            &lowering_args(),
            &datasets,
            AuthoredMediaBatch::default(),
        );
        assert_eq!(video_batch_overlays(&overlays), 0);

        // An authored batch size is honoured.
        let Dataset::Synthetic(mut synthetic) = default_dataset() else {
            panic!("default_dataset is synthetic")
        };
        synthetic.video = Some(
            ConfigVideo {
                batch_size: MediaBatchSize::Value(3),
                ..ConfigVideo::default()
            }
            .into_video_spec(),
        );
        let datasets = vec![Dataset::Synthetic(synthetic)];
        let mut overlays = Vec::new();
        push_implicit_media_batch_overlays(
            &mut overlays,
            &args,
            &datasets,
            AuthoredMediaBatch::default(),
        );
        assert_eq!(video_batch_overlays(&overlays), 0);
    }
}

#[cfg(test)]
mod block_size_overlay_tests {
    use super::*;

    fn lowering_args() -> DatasetLoweringArgs {
        DatasetLoweringArgs {
            canonical_dataset: CanonicalDatasetArgs::default(),
            random_seed: None,
            uuid_and_strip: false,
            request_count: None,
            num_conversations: None,
            resolved: None,
        }
    }

    fn block_size_overlays(overlays: &[CanonicalOverlay]) -> Vec<u32> {
        overlays
            .iter()
            .filter_map(|overlay| match overlay {
                CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    overlay: DatasetOverlay::PromptBlockSize(value),
                    ..
                }) => Some(*value),
                _ => None,
            })
            .collect()
    }

    /// Both CLI-only fill and the override path must apply `--isl-block-size`
    /// to an authored (`--config`) dataset rather than the plugin default.
    #[test]
    fn authored_dataset_receives_the_isl_block_size_overlay() {
        let mut args = lowering_args();
        args.canonical_dataset.isl_block_size = Some(64);
        let mut overlays = Vec::new();
        push_cli_dataset_overlays(&mut overlays, &args, false).expect("overlays lower");
        assert_eq!(block_size_overlays(&overlays), vec![64]);

        // Unset stays absent: no overlay means the loader's default applies.
        let mut overlays = Vec::new();
        push_cli_dataset_overlays(&mut overlays, &lowering_args(), false).expect("overlays lower");
        assert!(block_size_overlays(&overlays).is_empty());
    }

    /// The CLI-only (no authored dataset) route keeps writing the value onto
    /// the item itself, so the two routes agree.
    #[test]
    fn cli_only_route_still_writes_the_block_size_onto_the_item() {
        let mut args = lowering_args();
        args.canonical_dataset.isl_block_size = Some(64);
        let Dataset::Synthetic(synthetic) =
            lower_cli_dataset_item(&args).expect("CLI dataset lowers")
        else {
            panic!("expected a synthetic dataset")
        };
        assert_eq!(synthetic.prompts.block_size, Some(64));
    }
}

#[cfg(test)]
mod sequence_distribution_overlay_tests {
    use super::*;

    fn lowering_args() -> DatasetLoweringArgs {
        DatasetLoweringArgs {
            canonical_dataset: CanonicalDatasetArgs::default(),
            random_seed: None,
            uuid_and_strip: false,
            request_count: None,
            num_conversations: None,
            resolved: None,
        }
    }

    fn sequence_distribution_overlays(overlays: &[CanonicalOverlay]) -> Vec<String> {
        overlays
            .iter()
            .filter_map(|overlay| match overlay {
                CanonicalOverlay::Dataset(SelectedDatasetOverlay {
                    overlay: DatasetOverlay::SyntheticSequenceDistribution(value),
                    ..
                }) => Some(value.clone()),
                _ => None,
            })
            .collect()
    }

    /// Both CLI-only fill and the override path must apply `--seq-dist` to an
    /// authored (`--config`) synthetic dataset.
    #[test]
    fn authored_dataset_receives_the_sequence_distribution_overlay() {
        let mut args = lowering_args();
        args.canonical_dataset.sequence_distribution = Some("128,64:50;256,32:50".to_owned());
        let mut overlays = Vec::new();
        push_cli_dataset_overlays(&mut overlays, &args, false).expect("overlays lower");
        assert_eq!(
            sequence_distribution_overlays(&overlays),
            vec!["128,64:50;256,32:50".to_owned()]
        );

        let mut overlays = Vec::new();
        push_cli_dataset_overlays(&mut overlays, &lowering_args(), false).expect("overlays lower");
        assert!(sequence_distribution_overlays(&overlays).is_empty());
    }

    #[test]
    fn selected_file_public_and_hf_sources_reject_sequence_distribution_on_both_routes() {
        for source in ["file", "public", "hf", "weka", "mooncake"] {
            let mut args = lowering_args();
            args.canonical_dataset.sequence_distribution = Some("32,8:100".to_owned());
            match source {
                "file" => args.canonical_dataset.input_file = Some("unused.jsonl".into()),
                "public" => args.canonical_dataset.public_dataset = Some("sharegpt".into()),
                "hf" => args.canonical_dataset.hf_dataset = Some("owner/dataset".into()),
                "weka" => args.canonical_dataset.hf_weka_dataset = Some("owner/dataset".into()),
                "mooncake" => {
                    args.canonical_dataset.hf_mooncake_dataset = Some("owner/dataset".into())
                }
                _ => panic!("unexpected test case"),
            }
            let message = lower_cli_dataset_item(&args)
                .expect_err("non-synthetic CLI fills cannot silently drop --seq-dist")
                .to_string();
            assert!(
                message.contains("--seq-dist is only supported by a synthetic dataset"),
                "{source}: {message}"
            );
            let message = push_cli_dataset_overlays(&mut Vec::new(), &args, false)
                .expect_err("a CLI replacement of a config dataset has the same scope")
                .to_string();
            assert!(
                message.contains("--seq-dist is only supported by a synthetic dataset"),
                "{source}: {message}"
            );
        }
    }

    /// Both routes parse the same grammar into the same entries.
    #[test]
    fn both_routes_parse_the_same_entries() {
        let mut args = lowering_args();
        args.canonical_dataset.sequence_distribution = Some("128,64:50;256,32:50".to_owned());
        let Dataset::Synthetic(synthetic) =
            lower_cli_dataset_item(&args).expect("CLI dataset lowers")
        else {
            panic!("expected a synthetic dataset")
        };
        let direct = synthetic.prompts.sequence_distribution.expect("seq dist");
        let via_helper: Vec<_> = sequence_distribution_entries("128,64:50;256,32:50")
            .expect("parse")
            .into_iter()
            .map(|entry| entry.into_entry().expect("entry"))
            .collect();
        assert_eq!(format!("{direct:?}"), format!("{via_helper:?}"));
    }

    /// The ordinary `ISL,OSL:PROB` form leaves `stddev` unset in the grammar,
    /// but the engine's `DistributionSpec` rejects a mean-only object. The
    /// helper must materialize `stddev = 0.0` so `32,8:100` lowers to exactly
    /// the shape `32|0,8|0:100` already produces.
    #[test]
    fn mean_only_entries_materialize_a_zero_stddev() {
        let entries = sequence_distribution_entries("32,8:100").expect("parse");
        assert_eq!(entries.len(), 1);
        let entry = entries[0].clone().into_entry().expect("entry");
        assert_eq!(entry.isl.mean, Some(32.0));
        assert_eq!(entry.isl.stddev, Some(0.0));
        assert_eq!(entry.isl.median, None);
        assert_eq!(entry.isl.value, None);
        assert_eq!(entry.osl.mean, Some(8.0));
        assert_eq!(entry.osl.stddev, Some(0.0));

        let explicit = sequence_distribution_entries("32|0,8|0:100").expect("parse");
        assert_eq!(format!("{entries:?}"), format!("{explicit:?}"));
    }

    /// The CLI-only fill must author the same mean-only grammar as the helper
    /// (the `--config` overlay calls the same helper; the binary test in
    /// the `test_seq_dist` e2e suite covers that route).
    #[test]
    fn cli_fill_materializes_the_same_zero_stddev() {
        let mut args = lowering_args();
        args.canonical_dataset.sequence_distribution = Some("32,8:100".to_owned());
        let Dataset::Synthetic(synthetic) =
            lower_cli_dataset_item(&args).expect("CLI dataset lowers")
        else {
            panic!("expected a synthetic dataset")
        };
        let direct = synthetic.prompts.sequence_distribution.expect("seq dist");
        assert_eq!(direct[0].isl.mean, Some(32.0));
        assert_eq!(direct[0].isl.stddev, Some(0.0));
        assert_eq!(direct[0].osl.stddev, Some(0.0));
    }
}

#[cfg(test)]
mod media_size_default_tests {
    use super::*;

    /// The engine's `expected_value` projection for the enable gate.
    fn expected(distribution: &Distribution) -> f64 {
        distribution.value.or(distribution.mean).unwrap_or(0.0)
    }

    fn lowering_args() -> DatasetLoweringArgs {
        DatasetLoweringArgs {
            canonical_dataset: CanonicalDatasetArgs::default(),
            random_seed: None,
            uuid_and_strip: false,
            request_count: None,
            num_conversations: None,
            resolved: None,
        }
    }

    fn synthetic_from(
        args: &DatasetLoweringArgs,
    ) -> aiperf_core::config::model::dataset::Synthetic {
        match lower_cli_dataset_item(args).expect("CLI dataset lowers") {
            Dataset::Synthetic(synthetic) => synthetic,
            other => panic!("expected a synthetic dataset, got {other:?}"),
        }
    }

    /// `--audio-batch-size` alone must leave audio **enabled** at the
    /// documented 10 s default length, not collapse it to a zero-second clip
    /// that the engine's `_include_audio` gate then silently drops.
    #[test]
    fn audio_batch_size_alone_keeps_the_ten_second_default() {
        let mut args = lowering_args();
        args.canonical_dataset.audio_batch_size = Some(1);
        let audio = synthetic_from(&args).audio.expect("audio subtable");
        assert_eq!(audio.batch_size, 1);
        assert_eq!(audio.length.mean, Some(10.0));
        assert_eq!(audio.length.stddev, Some(0.0));
        // The engine's enable gate: positive duration AND positive batch size.
        assert!(expected(&audio.length) > 0.0 && audio.batch_size > 0);
    }

    /// `--image-batch-size` alone must leave images **enabled** at the
    /// documented 512 px default dimensions, not collapse them to zero pixels.
    #[test]
    fn image_batch_size_alone_keeps_the_512_pixel_default() {
        let mut args = lowering_args();
        args.canonical_dataset.image_batch_size = Some(2);
        let images = synthetic_from(&args).images.expect("image subtable");
        assert_eq!(images.batch_size, 2);
        assert_eq!(images.width.mean, Some(512.0));
        assert_eq!(images.height.mean, Some(512.0));
        assert!(
            expected(&images.width) > 0.0
                && expected(&images.height) > 0.0
                && images.batch_size > 0
        );
    }

    /// A lone shape flag still enables the modality through the
    /// oracle's implicit batch of 1 (`_apply_implicit_media_batch`), so
    /// `--audio-length-mean`/`--image-width-mean` alone do not regress to a
    /// disabled modality now that the model default batch size is 0.
    #[test]
    fn shape_flag_alone_enables_the_modality_with_the_implicit_batch() {
        let mut args = lowering_args();
        args.canonical_dataset.audio_length_mean = Some(5.0);
        let audio = synthetic_from(&args).audio.expect("audio subtable");
        assert_eq!(audio.batch_size, 1);
        assert_eq!(audio.length.mean, Some(5.0));

        let mut args = lowering_args();
        args.canonical_dataset.image_width_mean = Some(64.0);
        let images = synthetic_from(&args).images.expect("image subtable");
        assert_eq!(images.batch_size, 1);
        assert_eq!(images.width.mean, Some(64.0));
        assert_eq!(images.height.mean, Some(512.0));
    }

    /// The plain `format` flags are not shape triggers, so they leave
    /// the modality disabled — matching the oracle, whose `triggers` table
    /// excludes them. The default size is
    /// still carried, so the subtable is complete rather than zero-sized.
    #[test]
    fn format_flag_alone_leaves_the_modality_disabled() {
        let mut args = lowering_args();
        args.canonical_dataset.audio_format = Some("wav".to_owned());
        let audio = synthetic_from(&args).audio.expect("audio subtable");
        assert_eq!(audio.batch_size, 0);
        assert_eq!(audio.length.mean, Some(10.0));

        let mut args = lowering_args();
        args.canonical_dataset.image_format = Some("png".to_owned());
        let images = synthetic_from(&args).images.expect("image subtable");
        assert_eq!(images.batch_size, 0);
        assert_eq!(images.width.mean, Some(512.0));
    }

    /// A lone stddev selects the oracle's `NormalDistribution`, whose
    /// `mean` is required, so it is refused rather than silently disabling the
    /// modality.
    #[test]
    fn lone_stddev_is_refused() {
        let mut args = lowering_args();
        args.canonical_dataset.audio_length_stddev = Some(1.0);
        let error = lower_cli_dataset_item(&args).expect_err("audio stddev without a mean");
        assert!(
            error
                .to_string()
                .contains("--audio-length-stddev requires --audio-length-mean"),
            "{error}"
        );

        let mut args = lowering_args();
        args.canonical_dataset.image_width_stddev = Some(1.0);
        let error = lower_cli_dataset_item(&args).expect_err("image stddev without a mean");
        assert!(
            error
                .to_string()
                .contains("--image-width-stddev requires --image-width-mean"),
            "{error}"
        );

        let mut args = lowering_args();
        args.canonical_dataset.image_height_stddev = Some(1.0);
        let error = lower_cli_dataset_item(&args).expect_err("image stddev without a mean");
        assert!(
            error
                .to_string()
                .contains("--image-height-stddev requires --image-height-mean"),
            "{error}"
        );
    }

    /// The Config-v2 audio and image subtable defaults match the oracle's model
    /// defaults: batch size 0 (disabled) with the documented default size, so a
    /// subtable that names a positive batch size but no size keeps a usable
    /// modality.
    ///
    /// Video is out of scope *here*: this test covers the audio and image
    /// subtables only. Its `ConfigVideo::into_video_spec` counterpart (default
    /// `batch_size` 1 against the oracle's `VideoConfig.batch_size` 0) is pinned by
    /// `media_default_tests::config_media_defaults_match_the_schema`.
    #[test]
    fn config_audio_and_image_subtable_defaults_match_the_oracle() {
        let audio = ConfigAudio::default().into_audio_spec();
        assert_eq!(audio.batch_size, 0);
        assert_eq!(audio.length.mean, Some(10.0));
        assert_eq!(audio.length.stddev, Some(0.0));

        let images = ConfigImages::default().into_image_spec();
        assert_eq!(images.batch_size, 0);
        assert_eq!(images.width.mean, Some(512.0));
        assert_eq!(images.height.mean, Some(512.0));

        // A subtable that names only a batch size is enabled at the default size.
        let audio = ConfigAudio {
            batch_size: MediaBatchSize::Value(1),
            ..ConfigAudio::default()
        }
        .into_audio_spec();
        assert!(audio.batch_size > 0 && expected(&audio.length) > 0.0);

        let images = ConfigImages {
            batch_size: MediaBatchSize::Value(1),
            ..ConfigImages::default()
        }
        .into_image_spec();
        assert!(
            images.batch_size > 0
                && expected(&images.width) > 0.0
                && expected(&images.height) > 0.0
        );
    }

    fn implicit_media_overlays(
        args: &DatasetLoweringArgs,
        dataset: &Dataset,
        authored: AuthoredMediaBatch,
    ) -> Vec<DatasetOverlay> {
        let mut overlays = Vec::new();
        push_implicit_media_batch_overlays(
            &mut overlays,
            args,
            std::slice::from_ref(dataset),
            authored,
        );
        overlays
            .into_iter()
            .map(|overlay| match overlay {
                CanonicalOverlay::Dataset(selected) => selected.overlay,
                other => panic!("unexpected overlay: {other:?}"),
            })
            .collect()
    }

    fn authored_image_subtable(batch_size: u32) -> Dataset {
        let mut dataset = default_dataset();
        let Dataset::Synthetic(synthetic) = &mut dataset else {
            panic!("default_dataset constructs a synthetic dataset")
        };
        synthetic.images = Some(ImageSpec {
            batch_size,
            ..ConfigImages::default().into_image_spec()
        });
        dataset
    }

    /// A config-authored media subtable that carries no `batchSize`
    /// but which a CLI media flag then shapes must gain the oracle's implicit
    /// batch of 1 (`apply_implicit_media_batch_override`, pinned ai-dynamo/aiperf
    /// @ 62510dc2b), not
    /// stay at the model default 0 that silently drops the modality. The
    /// `get_or_insert_with(default_*_spec)` path only covers a subtable that is
    /// absent entirely, so this is the authored-subtable case it misses.
    #[test]
    fn authored_subtable_without_batch_size_gains_the_implicit_batch() {
        // `--image-format` is a trigger on the override path even though it is
        // not one on the CLI-only path (`_build_images` emits `format`).
        let mut args = lowering_args();
        args.canonical_dataset.image_format = Some("png".to_owned());
        let overlays = implicit_media_overlays(
            &args,
            &authored_image_subtable(0),
            AuthoredMediaBatch::default(),
        );
        assert!(
            overlays.iter().any(|overlay| matches!(
                overlay,
                DatasetOverlay::SyntheticImage(ImageOverlay::BatchSize(1))
            )),
            "authored image subtable must gain the implicit batch: {overlays:?}"
        );

        // `--audio-format` is likewise an override-path trigger.
        let mut args = lowering_args();
        args.canonical_dataset.audio_format = Some("wav".to_owned());
        let mut dataset = default_dataset();
        let Dataset::Synthetic(synthetic) = &mut dataset else {
            panic!("default_dataset constructs a synthetic dataset")
        };
        synthetic.audio = Some(AudioSpec {
            batch_size: 0,
            ..ConfigAudio::default().into_audio_spec()
        });
        let overlays = implicit_media_overlays(&args, &dataset, AuthoredMediaBatch::default());
        assert!(
            overlays.iter().any(|overlay| matches!(
                overlay,
                DatasetOverlay::SyntheticAudio(AudioOverlay::BatchSize(1))
            )),
            "authored audio subtable must gain the implicit batch: {overlays:?}"
        );
    }

    /// The implicit batch must not override an authored `batchSize`, and must
    /// not fire when no CLI media flag shapes the modality (the oracle's
    /// `apply_implicit_media_batch_override` leaves a flagless authored subtable
    /// at the model default 0).
    #[test]
    fn authored_batch_size_and_flagless_shapes_are_left_alone() {
        let mut args = lowering_args();
        args.canonical_dataset.image_format = Some("png".to_owned());
        assert!(
            implicit_media_overlays(
                &args,
                &authored_image_subtable(4),
                AuthoredMediaBatch::default()
            )
            .is_empty(),
            "an authored batch size must not be overridden"
        );

        let args = lowering_args();
        assert!(
            implicit_media_overlays(
                &args,
                &authored_image_subtable(0),
                AuthoredMediaBatch::default()
            )
            .is_empty(),
            "no CLI media flag must not gain an implicit batch"
        );
    }

    /// An authored explicit `batchSize: 0` is a deliberate disable: the oracle
    /// inspects the raw YAML key and skips the implicit `1`, so the resolved
    /// `0` plus the authored presence bit must produce no overlay.
    #[test]
    fn authored_explicit_zero_batch_stays_disabled() {
        let mut args = lowering_args();
        args.canonical_dataset.image_format = Some("png".to_owned());
        let authored = AuthoredMediaBatch {
            images: true,
            ..AuthoredMediaBatch::default()
        };
        assert!(
            implicit_media_overlays(&args, &authored_image_subtable(0), authored).is_empty(),
            "an authored batchSize: 0 must stay disabled"
        );
    }

    /// `AuthoredMediaBatch::of` reads the authored presence from either the
    /// nested media owner or the dataset-level spelling, and reports absence
    /// for an unauthored modality.
    #[test]
    fn authored_media_batch_reads_the_document_presence() {
        let item = PartialDataset {
            images: AuthoredValue::Explicit(ConfigImages {
                batch_size: MediaBatchSize::Value(0),
                ..ConfigImages::default()
            }),
            audio_batch_size: AuthoredValue::Explicit(0),
            ..PartialDataset::default()
        };
        let authored = AuthoredMediaBatch::of(&item);
        assert!(authored.images, "nested images.batchSize: 0 is authored");
        assert!(authored.audio, "dataset-level audio_batch_size is authored");
        assert!(!authored.video, "an unauthored video modality is absent");

        // A media block that names no batch size is not an authored batch.
        let item = PartialDataset {
            images: AuthoredValue::Explicit(ConfigImages {
                format: Some("png".to_owned()),
                ..ConfigImages::default()
            }),
            ..PartialDataset::default()
        };
        assert!(!AuthoredMediaBatch::of(&item).images);
    }

    /// Synthetic media rejects explicit null like the oracle's non-nullable
    /// integer fields, while the schema-supported random-pool file extension
    /// retains its prior null-as-omission behavior for all three modalities.
    #[test]
    fn media_batch_size_nullability_follows_dataset_owner() {
        use serde_json::json;
        for (images, audio, video) in [
            (
                serde_json::from_value::<ConfigImages>(json!({"batchSize": null}))
                    .expect("image null decodes with presence"),
                serde_json::from_value::<ConfigAudio>(json!({"batchSize": null}))
                    .expect("audio null decodes with presence"),
                serde_json::from_value::<ConfigVideo>(json!({"batchSize": null}))
                    .expect("video null decodes with presence"),
            ),
            (
                serde_json::from_value::<ConfigImages>(json!({"batch_size": null}))
                    .expect("image snake-case null decodes with presence"),
                serde_json::from_value::<ConfigAudio>(json!({"batch_size": null}))
                    .expect("audio snake-case null decodes with presence"),
                serde_json::from_value::<ConfigVideo>(json!({"batch_size": null}))
                    .expect("video snake-case null decodes with presence"),
            ),
        ] {
            assert_eq!(images.batch_size, MediaBatchSize::Null);
            assert_eq!(audio.batch_size, MediaBatchSize::Null);
            assert_eq!(video.batch_size, MediaBatchSize::Null);
            for (modality, item) in [
                (
                    "images",
                    PartialDataset {
                        images: AuthoredValue::Explicit(images),
                        ..PartialDataset::default()
                    },
                ),
                (
                    "audio",
                    PartialDataset {
                        audio: AuthoredValue::Explicit(audio),
                        ..PartialDataset::default()
                    },
                ),
                (
                    "video",
                    PartialDataset {
                        video: AuthoredValue::Explicit(video),
                        ..PartialDataset::default()
                    },
                ),
            ] {
                // Refusal happens during lowering, before the implicit media
                // batch overlay can run and turn a null into an enabled batch.
                let error = lower_dataset_item(
                    &item,
                    &DatasetOrigin::Document {
                        has_trajectory_window: false,
                    },
                )
                .expect_err("synthetic null batch is refused");
                assert!(error.to_string().contains(modality), "{error}");
            }
        }

        let file_with_batches = |batch_size| PartialDataset {
            dataset_type: AuthoredValue::Explicit("file".to_owned()),
            format: AuthoredValue::Explicit("random_pool".to_owned()),
            path: AuthoredValue::Explicit("pool.jsonl".to_owned()),
            images: AuthoredValue::Explicit(ConfigImages {
                batch_size,
                ..ConfigImages::default()
            }),
            audio: AuthoredValue::Explicit(ConfigAudio {
                batch_size,
                ..ConfigAudio::default()
            }),
            video: AuthoredValue::Explicit(ConfigVideo {
                batch_size,
                ..ConfigVideo::default()
            }),
            ..PartialDataset::default()
        };
        let origin = DatasetOrigin::Document {
            has_trajectory_window: false,
        };
        let null_plan = lower_dataset_item(&file_with_batches(MediaBatchSize::Null), &origin)
            .expect("random-pool file null batches stay omitted");
        let missing_plan = lower_dataset_item(&file_with_batches(MediaBatchSize::Missing), &origin)
            .expect("random-pool file missing batches stay omitted");
        assert_eq!(
            serde_json::to_value(&null_plan).expect("serialize null plan"),
            serde_json::to_value(&missing_plan).expect("serialize missing plan"),
            "file null and omission must produce the same plan"
        );
        for plan in [&null_plan, &missing_plan] {
            let Dataset::File(file) = plan else {
                panic!("file dataset")
            };
            for key in ["image_batch_size", "audio_batch_size", "video_batch_size"] {
                assert!(!file.options.contains_key(key), "{key} must stay omitted");
            }
        }

        let images: ConfigImages = serde_json::from_value(json!({})).expect("omitted batch");
        assert_eq!(images.batch_size, MediaBatchSize::Missing);
        let images: ConfigImages =
            serde_json::from_value(json!({"batchSize": 0})).expect("explicit zero batch");
        assert_eq!(images.batch_size, MediaBatchSize::Value(0));
        let audio: ConfigAudio =
            serde_json::from_value(json!({"batchSize": 2})).expect("explicit audio batch");
        assert_eq!(audio.batch_size, MediaBatchSize::Value(2));
    }
}
