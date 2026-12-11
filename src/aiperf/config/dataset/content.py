# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
AIPerf Configuration v2.0 - Pydantic Models

Content generation configs (prompts, prefix prompts, images, audio, rankings)
used as building blocks inside dataset variants. Video configs live in
``video.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Self

import orjson
from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from aiperf.common.enums import (
    AudioFormat,
    CacheBustScope,
    CacheBustTarget,
    ImageFormat,
    ImageSource,
    ImageSourceSamplingStrategy,
    PromptCorpus,
    RandomCorpusStyle,
)
from aiperf.config.base import BaseConfig

if TYPE_CHECKING:
    from aiperf.common.models.sequence_distribution import SequenceLengthSampler

from aiperf.config.types import (
    FixedDistribution,
    SamplingDistribution,
    SequenceDistributionEntry,
    validate_probability_distribution,
)
from aiperf.timing.strategies.cache_bust import RID_TARGETS


def _parse_image_source(value: object) -> object:
    """Coerce ``--image-source`` input into ``ImageSource`` or ``Path``.

    Accepts an ``ImageSource`` enum member, a ``Path``, or a string. Strings
    that match an enum value resolve to the enum; anything else is treated
    as a filesystem path to a directory of source images.
    """
    if isinstance(value, ImageSource):
        return value
    if isinstance(value, Path):
        return value.expanduser()
    if isinstance(value, str):
        try:
            return ImageSource(value)
        except ValueError:
            return Path(value).expanduser()
    return value


RUN_SCOPE_RANDOM_POOL_ERROR = (
    "cache_bust.scope 'run' (--cache-bust-scope run) is rejected with the "
    "random_pool dataset type: random_pool draws pool entries with replacement, "
    "so two conversations can carry the same prompt under one marker and the "
    "second replays the first. Use single_turn instead."
)


class CacheBustConfig(BaseConfig):
    """Per-run cache-bust marker configuration.

    Two families of targets:

    RID targets (``system_prefix``, ``system_suffix``, ``first_turn_prefix``,
    ``first_turn_suffix``): inject a per-trajectory unique marker derived from a
    SHA-256 digest of (benchmark_id, recycle_pass, trajectory_index, trace_id).
    The digest is phase-agnostic — warmup and profiling turns for the same
    trajectory share the same marker — so warmup KV-cache work transfers to
    profiling. Different trajectories (different lanes or recycle passes) receive
    distinct markers. Prefix variants diverge at token 0; suffix variants append
    after existing content.

    ``scope`` picks what a RID marker hashes; the target still picks where it
    goes. The description above is ``scope: play`` (default). Under
    ``scope: run`` the digest covers only a per-run key and the conversation's
    play index (how many times it has started in this run), so every
    conversation's n-th play shares one marker, a replayed conversation always
    lands under a new one, and each run draws new markers.

    Warmup-isolation targets (``warmup_isolation_system``,
    ``warmup_isolation_first_turn``): inject a constant ``[warmup]`` marker only
    during the WARMUP phase; during PROFILING the marker is ``None`` so the
    profiling request arrives clean. These targets are phase-aware and do NOT use
    a per-trajectory digest. Incompatible with ``agentic_replay`` timing mode.

    ``media_uuids`` extends a RID target to media: the ``uuid`` of every media
    content part gets the trajectory's digest as a suffix, so a replayed
    trajectory cannot reuse the server's multimodal cache entries for the same
    media either.
    """

    model_config = ConfigDict(extra="forbid")

    _target_explicitly_set: bool = False

    target: Annotated[
        CacheBustTarget,
        Field(
            default=CacheBustTarget.NONE,
            description=(
                "Where (and how) to inject a per-conversation cache-bust marker. "
                "Prefix variants prepend at token 0 (most aggressive); "
                "suffix variants append after existing content. "
                "'none' disables the feature (default)."
            ),
        ),
    ]

    scope: Annotated[
        CacheBustScope,
        Field(
            default=CacheBustScope.PLAY,
            description=(
                "What a RID marker hashes. 'play' (default): one marker per play "
                "of a conversation, so no two plays share cache after the marker. "
                "'run': one marker per play index per run, so each conversation's "
                "n-th play in a run shares a marker, a replayed conversation gets "
                "a new one, and every run draws new markers. Requires a RID target."
            ),
        ),
    ]

    media_uuids: Annotated[
        bool,
        Field(
            default=False,
            description=(
                "Append the trajectory's RID digest to every media `uuid`, so a "
                "replay cannot hit vLLM's multimodal cache entries from an earlier "
                "play. Requires a RID target and the chat endpoint."
            ),
        ),
    ]

    @model_validator(mode="after")
    def _media_uuids_need_rid_target(self) -> Self:
        if self.media_uuids and self.target not in RID_TARGETS:
            raise ValueError(
                "--cache-bust-media-uuids requires a RID --cache-bust target "
                f"({', '.join(map(str, RID_TARGETS))}), got {self.target}"
            )
        return self

    @model_validator(mode="after")
    def _run_scope_needs_rid_target(self) -> Self:
        if self.scope == CacheBustScope.RUN and self.target not in RID_TARGETS:
            raise ValueError(
                "--cache-bust-scope run requires a RID --cache-bust target "
                f"({', '.join(map(str, RID_TARGETS))}), got {self.target}"
            )
        return self

    @model_validator(mode="after")
    def _record_explicit_set_flags(self) -> Self:
        """Snapshot whether the user explicitly set the cache-bust target.

        Scenario validation distinguishes "user explicitly set target to a
        non-required value" (raise) from "target is at default; auto-fill from
        scenario spec" (info log). Surface a stable underscore flag for the
        validator's defensive `getattr`.
        """
        self._target_explicitly_set = "target" in self.model_fields_set
        return self


def _coerce_range_ratio(v: object) -> object:
    """Normalize native float/dict inputs to the string form the ratio configs expect.

    YAML parses ``random_range_ratio: 0.3`` as float and ``{input: 0.3, output: 0.5}``
    as dict. Both are valid user intent but the ratio field validators require a string.
    """
    if isinstance(v, bool):
        return v  # let Pydantic reject booleans via type validation
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, dict):
        return orjson.dumps(v).decode()
    return v


class PromptConfig(BaseConfig):
    """
    Configuration for prompt/token specifications in synthetic datasets.

    This is the core configuration for controlling input sequence length (ISL)
    and output sequence length (OSL) in synthetic data generation.
    """

    model_config = ConfigDict(extra="forbid")

    isl: Annotated[
        SamplingDistribution | None,
        Field(
            default=None,
            description="Input sequence length in tokens. "
            "Can be a fixed integer (e.g., 512) or distribution {mean: 512, stddev: 50}. "
            "AIPerf generates prompts with lengths following a normal distribution "
            "around the mean (±stddev). Ignored when sequence_distribution is specified.",
        ),
    ]

    osl: Annotated[
        SamplingDistribution | None,
        Field(
            default=None,
            description="Output sequence length (max tokens to request via max_completion_tokens). "
            "Can be a fixed integer or distribution {mean, stddev}. "
            "Controls response length for synthetic datasets. "
            "When not set, the model determines output length. "
            "Ignored when sequence_distribution is specified.",
        ),
    ]

    block_size: Annotated[
        int | None,
        Field(
            gt=0,
            default=None,
            description="Token block size for hash-based prompt caching in mooncake_trace datasets. "
            "When hash_ids are provided in trace entries, prompts are divided into blocks "
            "of this size. Each hash_id maps to a cached block, enabling simulation of "
            "KV-cache sharing patterns from production workloads. "
            "Total prompt length = (num_hash_ids - 1) * block_size + final_block_size.",
        ),
    ]

    batch_size: Annotated[
        int,
        Field(
            ge=1,
            default=1,
            description="Number of text inputs to include in each request for batch processing endpoints. "
            "Supported by embeddings and rankings endpoint types where models can process "
            "multiple inputs simultaneously. Set to 1 for single-input requests. "
            "Not applicable to chat or completions endpoints.",
        ),
    ]

    cache_bust: Annotated[
        CacheBustConfig,
        Field(
            default_factory=CacheBustConfig,
            description="Per-conversation cache-bust marker configuration. "
            "Injects a deterministic marker into prompts to defeat KV-cache "
            "prefix matching. Disabled by default (target='none').",
        ),
    ]

    corpus: Annotated[
        PromptCorpus | None,
        Field(
            default=None,
            description="Source corpus for synthetic prompt text generation. "
            "'sonnet' uses Shakespeare sonnets. "
            "'coding' uses realistic coding content (code, bash output, JSON, error tracebacks, git diffs). "
            "When unset, the active dataset loader's default applies (most loaders default to 'sonnet'; "
            "agentic-coding loaders such as weka_trace default to 'coding').",
        ),
    ]

    sequence_distribution: Annotated[
        list[SequenceDistributionEntry] | None,
        Field(
            default=None,
            description="Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation. "
            "Each entry specifies {isl, osl, probability}. "
            "Probabilities are percentages (0-100) and must sum to 100. "
            "When specified, requests are sampled from this distribution instead of using isl/osl fields.",
        ),
    ]

    random_range_ratio: Annotated[
        str | None,
        BeforeValidator(_coerce_range_ratio),
        Field(
            default=None,
            description="Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means. "
            "Accepts a single float (applied to both ISL and OSL) or a JSON object "
            '{"input": 0.3, "output": 0.5} for independent values. '
            "Mutually exclusive with sequence_distribution. "
            "When a tokenizer is configured, the ISL mean is automatically reduced by "
            "tokenizer.num_special_tokens_to_add(pair=False) so --isl represents total server-side input tokens.",
        ),
    ]

    random_corpus_style: Annotated[
        RandomCorpusStyle,
        Field(
            default=RandomCorpusStyle.VLLM,
            description="Sampling formula for random_range_ratio. "
            "vllm (default): symmetric window [floor(mean*(1-r)), ceil(mean*(1+r))], ratio in [0, 1). "
            "sglang: lower-bounded window [max(1, int(mean*r)), mean], ratio in [0, 1].",
        ),
    ]

    @field_validator("sequence_distribution")
    @classmethod
    def validate_sequence_probabilities(
        cls, v: list[SequenceDistributionEntry] | None
    ) -> list[SequenceDistributionEntry] | None:
        if v is not None:
            validate_probability_distribution(v)
        return v

    @model_validator(mode="after")
    def _validate_random_range_ratio(self) -> Self:
        if self.random_range_ratio is None:
            return self
        from aiperf.common.models.sequence_distribution import _CLASS_FOR_MODE

        if self.sequence_distribution is not None:
            raise ValueError(
                "random_range_ratio cannot be combined with sequence_distribution; "
                "use one or the other."
            )

        if self.isl is None:
            raise ValueError(
                "--random-range-ratio requires --isl to be set explicitly. "
                "There is no safe default when a ratio window is requested."
            )
        if self.osl is None:
            raise ValueError(
                "--random-range-ratio requires --osl to be set explicitly. "
                "There is no safe default when a ratio window is requested."
            )

        # Checked here rather than left to the ratio config's `ge=1` bound: both
        # means are declared `ge=0`, so `--isl 0` is a legal value that only
        # fails once the sampler is constructed, surfacing a nested pydantic
        # error about `isl_mean` that names neither flag. The tokenizer-aware
        # half of this check (vLLM's min_total_input guard, which needs
        # num_special_tokens and the prefix length) lives in
        # BaseDatasetComposer._build_sequence_distribution.
        if int(self.isl.expected_value) < 1:
            raise ValueError(
                "--random-range-ratio requires --isl >= 1, got "
                f"{int(self.isl.expected_value)}. A zero-token input window has "
                "no prompt to scale."
            )
        if int(self.osl.expected_value) < 1:
            raise ValueError(
                "--random-range-ratio requires --osl >= 1, got "
                f"{int(self.osl.expected_value)}. A zero-token output window "
                "would request no generation."
            )

        try:
            _CLASS_FOR_MODE[self.random_corpus_style].get_config_class()(
                isl_mean=int(self.isl.expected_value),
                osl_mean=int(self.osl.expected_value),
                isl_stddev=float(getattr(self.isl, "stddev", 0.0) or 0.0),
                osl_stddev=float(getattr(self.osl, "stddev", 0.0) or 0.0),
                range_ratio=self.random_range_ratio,
            )
        except Exception as e:
            raise ValueError(f"Invalid random_range_ratio value: {e}") from e

        return self

    def get_sequence_distribution(
        self, num_special_tokens: int = 0
    ) -> SequenceLengthSampler | None:
        """Return a sampler for (ISL, OSL) pairs, or None if not configured."""
        if self.sequence_distribution is not None:
            from aiperf.common.models.sequence_distribution import (
                SequenceLengthDistribution,
                SequenceLengthPair,
            )

            pairs = [
                SequenceLengthPair(
                    input_seq_len=int(entry.isl.expected_value),
                    output_seq_len=int(entry.osl.expected_value),
                    probability=float(entry.probability),
                    input_seq_len_stddev=float(
                        getattr(entry.isl, "stddev", 0.0) or 0.0
                    ),
                    output_seq_len_stddev=float(
                        getattr(entry.osl, "stddev", 0.0) or 0.0
                    ),
                )
                for entry in self.sequence_distribution
            ]
            return SequenceLengthDistribution(pairs)

        if self.random_range_ratio is not None:
            from aiperf.common.models.sequence_distribution import _CLASS_FOR_MODE

            DistClass = _CLASS_FOR_MODE[self.random_corpus_style]
            config = DistClass.get_config_class()(
                isl_mean=int(self.isl.expected_value),
                osl_mean=int(self.osl.expected_value),
                isl_stddev=0.0,
                osl_stddev=0.0,
                range_ratio=self.random_range_ratio,
                num_special_tokens=num_special_tokens,
            )
            return DistClass(config)

        return None


class PromptSelectionConfig(BaseConfig):
    """Slim prompts block for file/public datasets (corpus selection only)."""

    model_config = ConfigDict(extra="forbid")

    corpus: Annotated[
        PromptCorpus | None,
        Field(
            default=None,
            description="Source corpus for synthesized prompt text. "
            "'sonnet' uses Shakespeare sonnets. "
            "'coding' uses realistic coding content. "
            "When unset, the active dataset loader's default applies. "
            "Honored only where content is synthesized (synthetic + hash/trace "
            "replay); verbatim loaders ignore it.",
        ),
    ]


class PrefixPromptConfig(BaseConfig):
    """
    Configuration for prefix prompts (KV cache testing).

    Prefix prompts allow testing KV cache efficiency by generating
    requests that share common prefixes. This simulates scenarios
    like system prompts or shared context that can be cached.

    Note: pool_size/length are mutually exclusive with shared_system_length
    and user_context_length.
    """

    model_config = ConfigDict(extra="forbid")

    pool_size: Annotated[
        int | None,
        Field(
            ge=1,
            default=None,
            description="Number of distinct prefix prompts to generate for KV cache testing. "
            "Each prefix is prepended to user prompts, simulating cached context scenarios. "
            "Prefixes are randomly selected from pool per request. "
            "Mutually exclusive with shared_system_length/user_context_length.",
        ),
    ]

    length: Annotated[
        int | None,
        Field(
            ge=1,
            default=None,
            description="Token length for each prefix prompt in the pool. "
            "Only used when pool_size is set. "
            "The prefix is concatenated to the body at the token level, so the "
            "final prompt contains exactly prefix length + input length tokens. "
            "Mutually exclusive with shared_system_length/user_context_length.",
        ),
    ]

    shared_system_length: Annotated[
        int | None,
        Field(
            ge=1,
            default=None,
            description="Length of shared system prompt in tokens. "
            "This prompt is identical across all sessions and appears as a system message. "
            "First part of a two-part prefix structure with high cache hit rate expected. "
            "Mutually exclusive with pool_size/length.",
        ),
    ]

    user_context_length: Annotated[
        int | None,
        Field(
            ge=1,
            default=None,
            description="Length of per-session user context prompt in tokens. "
            "Each dataset entry gets a unique user context prompt. "
            "Second part of two-part prefix structure with lower cache hit rate expected. "
            "Mutually exclusive with pool_size/length.",
        ),
    ]

    @model_validator(mode="after")
    def _validate_prefix_exclusivity(self) -> Self:
        pool_group = (self.pool_size, self.length)
        system_group = (self.shared_system_length, self.user_context_length)
        has_pool = any(v is not None for v in pool_group)
        has_system = any(v is not None for v in system_group)
        if has_pool and has_system:
            raise ValueError(
                "pool_size/length and shared_system_length/user_context_length "
                "are mutually exclusive"
            )
        return self


class ImageConfig(BaseConfig):
    """
    Configuration for synthetic image generation in multimodal datasets.

    Controls the generation of synthetic images for vision-language
    model benchmarking. Images are generated by randomly sampling and
    resizing source images to specified dimensions.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "allOf": [
                {
                    "if": {"properties": {"source": {"const": "noise"}}},
                    "then": {
                        "properties": {
                            "sourceSampling": {"const": "random-with-replacement"}
                        }
                    },
                }
            ]
        },
    )

    batch_size: Annotated[
        int,
        Field(
            ge=0,
            default=0,
            description="Number of images to include in each multimodal request. "
            "Supported with chat endpoint type for vision-language models. "
            "Set to 0 to disable image inputs. "
            "Higher batch sizes test multi-image understanding and increase request payload size.",
        ),
    ]

    width: Annotated[
        SamplingDistribution,
        Field(
            default_factory=lambda: FixedDistribution(value=512),
            description="Image width in pixels. "
            "Can be a fixed integer or {mean, stddev} distribution. "
            "Combined with height to determine image dimensions and file sizes "
            "for multimodal benchmarking.",
        ),
    ]

    height: Annotated[
        SamplingDistribution,
        Field(
            default_factory=lambda: FixedDistribution(value=512),
            description="Image height in pixels. "
            "Can be a fixed integer or {mean, stddev} distribution. "
            "Used when batch_size > 0 for multimodal vision benchmarking.",
        ),
    ]

    format: Annotated[
        ImageFormat,
        Field(
            default=ImageFormat.JPEG,
            description="Image file format for generated images. "
            "png: lossless compression (larger files, best quality). "
            "jpeg: lossy compression (smaller files, good quality). "
            "random: randomly select between PNG and JPEG per image. "
            "Format affects file size in multimodal requests and encoding overhead.",
        ),
    ]

    source: Annotated[
        ImageSource | Path,
        BeforeValidator(_parse_image_source),
        Field(
            default=ImageSource.NOISE,
            description="Source image generation mode (default: noise). "
            "noise: generate random noise images on the fly — no files on disk, "
            "effectively unbounded variety so servers cannot dedupe identical inputs. "
            "assets: index images from the bundled assets/source_images directory and "
            "lazily load them at the requested dimensions. "
            "A path string indexes images from the given directory (e.g. ./source_images). "
            "Random-noise images are roughly incompressible, so payload bytes are larger "
            "than equivalent natural images.",
        ),
    ]

    source_sampling: Annotated[
        ImageSourceSamplingStrategy,
        Field(
            default=ImageSourceSamplingStrategy.RANDOM_WITH_REPLACEMENT,
            description="How source images are selected from finite image sources "
            "selected by source='assets' or a directory path. "
            "random-with-replacement: draw each source image independently; repeats "
            "may occur immediately. "
            "shuffle-cycle: draw every source image once per shuffled cycle, "
            "reshuffling after exhaustion. "
            "sequential-cycle: walk source images in sorted load order and wrap "
            "after exhaustion. For noise mode, only random-with-replacement is "
            "valid because there is no finite source pool.",
        ),
    ]

    @model_validator(mode="after")
    def _validate_source_sampling_source(self) -> Self:
        if (
            self.source_sampling != ImageSourceSamplingStrategy.RANDOM_WITH_REPLACEMENT
            and self.source == ImageSource.NOISE
        ):
            raise ValueError(
                "images.source_sampling requires image source 'assets' or a directory "
                "path unless it is 'random-with-replacement'; noise has no finite source pool"
            )
        return self

    def images_enabled(self) -> bool:
        """Whether image generation is configured to produce images.

        Mirrors the v1 helper used by composers/generators: requires positive
        batch_size and positive expected width/height.
        """
        return (
            self.batch_size > 0
            and self.width.expected_value > 0
            and self.height.expected_value > 0
        )


class AudioConfig(BaseConfig):
    """
    Configuration for synthetic audio generation in multimodal datasets.

    Controls the generation of synthetic audio for speech-to-text
    and audio-language model benchmarking. Generated audio is random
    noise with specified sample rate, bit depth, and format.
    """

    model_config = ConfigDict(extra="forbid")

    batch_size: Annotated[
        int,
        Field(
            ge=0,
            default=0,
            description="Number of audio inputs to include in each multimodal request. "
            "Supported with chat endpoint type for multimodal models. "
            "Set to 0 to disable audio inputs.",
        ),
    ]

    length: Annotated[
        SamplingDistribution,
        Field(
            default_factory=lambda: FixedDistribution(value=10.0),
            description="Audio duration in seconds. "
            "Can be a fixed value or {mean, stddev} distribution. "
            "Used when batch_size > 0 for multimodal benchmarking.",
        ),
    ]

    format: Annotated[
        AudioFormat,
        Field(
            default=AudioFormat.WAV,
            description="File format for generated audio files. "
            "wav: uncompressed PCM (larger files). "
            "mp3: compressed (smaller files). "
            "Format affects file size in multimodal requests but not audio characteristics.",
        ),
    ]

    sample_rates: Annotated[
        list[float],
        Field(
            default_factory=lambda: [16.0],
            min_length=1,
            description="List of audio sample rates in kHz to randomly select from. "
            "Common values: 8.0 (telephony), 16.0 (speech), 44.1 (CD quality), "
            "48.0 (professional). Specify multiple values for mixed-quality testing.",
        ),
    ]

    depths: Annotated[
        list[int],
        Field(
            default_factory=lambda: [16],
            min_length=1,
            description="List of audio bit depths in bits to randomly select from. "
            "Each audio file is assigned a random depth from this list. "
            "Common values: 8 (low quality), 16 (CD quality), 24 (professional), "
            "32 (high-end). Specify multiple values for mixed-quality testing.",
        ),
    ]

    channels: Annotated[
        int,
        Field(
            ge=1,
            le=2,
            default=1,
            description="Number of audio channels. "
            "1 = mono (single channel), 2 = stereo (left/right channels). "
            "Stereo doubles file size. Most speech models use mono.",
        ),
    ]


class RankingsConfig(BaseConfig):
    """
    Configuration for rankings/reranking endpoint datasets.

    Controls the generation of query-passage pairs for benchmarking
    reranking and ranking models. Each request contains one query
    and multiple passages to rank.
    """

    model_config = ConfigDict(extra="forbid")

    passages: Annotated[
        SamplingDistribution,
        Field(
            default_factory=lambda: FixedDistribution(value=10),
            description="Number of passages per ranking request. "
            "Can be a fixed integer or {mean, stddev} distribution. "
            "Higher values test ranking at scale but increase request payload size "
            "and processing time.",
        ),
    ]

    passage_tokens: Annotated[
        SamplingDistribution,
        Field(
            default_factory=lambda: FixedDistribution(value=128),
            description="Token length for each passage in ranking requests. "
            "Can be a fixed integer or {mean, stddev} distribution. "
            "Passages are synthetically generated text. "
            "Longer passages increase input processing demands and request size.",
        ),
    ]

    query_tokens: Annotated[
        SamplingDistribution,
        Field(
            default_factory=lambda: FixedDistribution(value=32),
            description="Token length for the query text in ranking requests. "
            "Can be a fixed integer or {mean, stddev} distribution. "
            "Each ranking request contains one query and multiple passages.",
        ),
    ]
