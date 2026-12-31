# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from aiperf.common import random_generator as rng
from aiperf.common.enums import PromptCorpus
from aiperf.common.models import Audio, Conversation, Image, Text, Turn, Video
from aiperf.common.models.sequence_distribution import RangeRatioDistribution
from aiperf.common.session_id_generator import SessionIDGenerator
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.dataset import SyntheticDataset
from aiperf.config.distributions import SamplingDistribution
from aiperf.dataset.composer.base import BaseDatasetComposer

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun


def _expected(distribution: object | None) -> float:
    """Mean of a ``SamplingDistribution`` (or 0)."""
    if distribution is None:
        return 0.0
    return float(getattr(distribution, "expected_value", 0.0))


def _stddev_int(distribution: object | None) -> int:
    """Integer stddev of a distribution (Normal only) or 0."""
    return int(getattr(distribution, "stddev", 0) or 0)


class SyntheticDatasetComposer(BaseDatasetComposer):
    def __init__(self, *, run: BenchmarkRun, tokenizer: Tokenizer | None, **kwargs):
        super().__init__(run=run, tokenizer=tokenizer, **kwargs)

        dataset = run.cfg.get_default_dataset()
        if not isinstance(dataset, SyntheticDataset):
            raise ValueError("SyntheticDatasetComposer requires a synthetic dataset.")

        self.session_id_generator = SessionIDGenerator(
            seed=dataset.random_seed
            if dataset.random_seed is not None
            else run.random_seed
        )

        self._turn_sampler_rng = rng.derive("composer.conversation.turn_count")
        self._delay_sampler_rng = rng.derive("composer.conversation.turn_delay")

        # Missing payload configurations default to a batch size of one;
        # turn count and delay defaults are applied when generating conversations and turns.
        self._num_entries = dataset.entries
        self._turn_distribution = dataset.turns
        self._turn_delay_distribution = dataset.turn_delay
        self._turn_delay_ratio = dataset.turn_delay_ratio
        self._prompt_batch_size = (
            dataset.prompts.batch_size if dataset.prompts is not None else 1
        )
        self._image_batch_size = (
            dataset.images.batch_size if dataset.images is not None else 1
        )
        self._audio_batch_size = (
            dataset.audio.batch_size if dataset.audio is not None else 1
        )
        self._video_batch_size = (
            dataset.video.batch_size if dataset.video is not None else 1
        )
        self._isl_stddev = _stddev_int(
            dataset.prompts.isl if dataset.prompts is not None else None
        )
        # An ISL that mean and stddev cannot describe (other shapes, min/max) is
        # sampled per prompt. None when the mean/stddev path or a sequence
        # distribution decides the length instead.
        self._shaped_isl: SamplingDistribution | None = (
            dataset.prompts.isl
            if self._seq_distribution is None
            and dataset.prompts is not None
            and dataset.prompts.isl is not None
            and not dataset.prompts.isl.is_plain_normal
            else None
        )

        # Inclusion flags (computed once at init).
        # A sequence distribution supplies its own ISL, so ``isl`` may be unset.
        self._include_prompt = (
            self._seq_distribution is not None
            or _expected(dataset.prompts.isl if dataset.prompts is not None else None)
            > 0
        )
        self._include_image = (
            dataset.images is not None
            and _expected(dataset.images.width) > 0
            and _expected(dataset.images.height) > 0
        )
        self._include_audio = (
            dataset.audio is not None and _expected(dataset.audio.length) > 0
        )
        self._include_video = bool(
            dataset.video is not None and dataset.video.width and dataset.video.height
        )

        if (
            not self._include_prompt
            and not self._include_image
            and not self._include_audio
            and not self._include_video
        ):
            raise ValueError(
                "All synthetic data are disabled. "
                "Please enable at least one of prompt, image, audio, or video by "
                "setting the mean to a positive value."
            )

        # RNG-aligned preseed: pre-generate ISLs, OSLs, and offsets upfront so
        # the draw order matches the target tool's benchmark implementation.
        # Each RangeRatioDistribution subclass owns its own RNG algorithm:
        # - RangeRatioDistribution (VLLM): numpy.random.default_rng (PCG64)
        # - SGLangRangeRatioDistribution (SGLANG): numpy.random (MT19937)
        # The preseed() call stores _preseed_rng for PromptGenerator to continue
        # from the same stream for offset draws. No style branching needed here.
        if (
            self.prompt_generator is not None
            and getattr(self.prompt_generator, "_corpus", None) == PromptCorpus.RANDOM
            and isinstance(self._seq_distribution, RangeRatioDistribution)
        ):
            self._seq_distribution.preseed(self._num_entries, run.random_seed)
            self.prompt_generator.preseed(
                self._num_entries, self._seq_distribution._preseed_rng
            )

        # Must follow preseed: the RANDOM corpus draws its prefixes from the shared
        # stream at vLLM's position (after the offset draws). No-op without a pool.
        if self.prompt_generator is not None:
            self.prompt_generator.initialize_prefix_pool()

    def create_dataset(self) -> list[Conversation]:
        """Create a synthetic conversation dataset from the given configuration.

        It generates a set of conversations with a varying number of turns,
        where each turn contains synthetic text, image, and audio payloads.

        Returns:
            list[Conversation]: A list of conversation objects.
        """
        conversations = []
        for _ in range(self._num_entries):
            conversation = Conversation(session_id=self.session_id_generator.next())

            num_turns = (
                self._turn_distribution.sample_int(self._turn_sampler_rng)
                if self._turn_distribution is not None
                else 1
            )
            self.logger.debug("Creating conversation with %d turns", num_turns)

            for turn_idx in range(num_turns):
                turn = self._create_turn(is_first=(turn_idx == 0))
                conversation.turns.append(turn)
            conversations.append(conversation)

        # Finalize all conversations (turn metadata + context prompts)
        self._finalize_conversations(conversations)
        return conversations

    def _create_turn(self, is_first: bool) -> Turn:
        """Create a turn object that contains synthetic payloads to send.

        It generates multi-modal data (e.g. text, image, audio) using synthetic
        generators and also the delay between turns.

        Args:
            is_first: Whether the turn is the first turn in the conversation.

        Returns:
            Turn: A dataset representation of a single turn.
        """
        turn = Turn()

        if self.include_prompt:
            turn.texts.append(self._generate_text_payloads(turn, is_first))
        if self.include_image:
            turn.images.append(self._generate_image_payloads())
        if self.include_audio:
            audio, audio_duration_seconds = self._generate_audio_payloads()
            turn.audios.append(audio)
            # Hoist the sampled duration so ASR metrics (RTFx) work for
            # synthetic audio, mirroring ASR dataset loaders (see hf_asr).
            turn.audio_duration_seconds = audio_duration_seconds
        if self.include_video:
            turn.videos.append(self._generate_video_payloads())

        if not is_first and self._turn_delay_distribution is not None:
            sample = self._turn_delay_distribution.sample(self._delay_sampler_rng)
            if not math.isfinite(sample):
                raise ValueError(f"turn_delay sample must be finite, got {sample!r}")
            delay = max(0.0, sample)
            if delay > 0:
                scaled_delay = delay * self._turn_delay_ratio
                if not math.isfinite(scaled_delay):
                    raise ValueError("turn_delay after scaling must be finite")
                turn.delay = scaled_delay

        if not turn.texts and not turn.images and not turn.audios and not turn.videos:
            self.logger.warning(
                "There were no synthetic payloads generated. "
                "Please enable at least one of prompt, image, audio, or video by "
                "setting the mean to a positive value."
            )

        self._finalize_turn(turn)

        return turn

    def _generate_text_payloads(self, turn: Turn, is_first: bool) -> Text:
        """Generate text payloads for a single turn.

        Args:
            turn: The turn object (used for caching sequence lengths)
            is_first: Whether the turn is the first turn in the conversation.

        Returns:
            Text: A text payload object.

        Raises:
            ValueError: If prompt_generator is not available (tokenizer was not configured).
        """
        if self.prompt_generator is None:
            raise ValueError(
                "Text prompt generation requires a tokenizer. Either provide a "
                "--tokenizer or use an endpoint that supports tokenization."
            )

        text = Text(name="text")

        # Sample ISL/OSL pair for this request (cached for consistency)
        turn_id = id(turn)
        isl, _ = self._get_turn_sequence_lengths(turn_id)

        # The prefix is prepended inside the generator at the token level so that
        # prefix + body tokenizes to exactly prefix_len + isl (AIP-1118).
        with_prefix = is_first and self.prefix_prompt_enabled

        # ISL budget compensation. See ``base.first_turn_isl_adjustment`` and
        # ``base.subsequent_turn_isl_adjustment`` for the model.
        adjustment = (
            self.first_turn_isl_adjustment
            if is_first
            else self.subsequent_turn_isl_adjustment
        )
        # A range-ratio window can legitimately bottom out at 0 (bounds (0, N)),
        # and the degenerate-config guard deliberately accepts that when a
        # prefix covers the request -- vLLM does too, emitting prefix-only. So
        # only floor at 1 when there is no prefix to carry it; flooring
        # unconditionally emitted one more token than the reference.
        floor = 0 if with_prefix else 1
        if adjustment > 0:
            isl = max(floor, isl - adjustment)
        isl = max(floor, isl)

        # An active sequence distribution or shaped ISL produces an exact length;
        # resampling it through calculate_num_tokens would floor a sampled 0 to 1.
        exact_length = (
            self._seq_distribution is not None or self._shaped_isl is not None
        )

        # Preserve original variance unless sequence distribution is active
        stddev = 0 if self._seq_distribution is not None else self._isl_stddev

        for _ in range(self._prompt_batch_size):
            if self._shaped_isl is not None:
                sampled = self.prompt_generator.sample_num_tokens(self._shaped_isl)
                isl = max(floor, sampled - self._num_special_tokens - adjustment)

            # Generate prompt content using the sampled input sequence length
            text.contents.append(
                self.prompt_generator.generate(
                    mean=isl,
                    stddev=stddev,
                    with_prefix=with_prefix,
                    exact_length=exact_length,
                )
            )

        return text

    def _generate_image_payloads(self) -> Image:
        """
        Generate synthetic images if the image width and height are specified.

        Returns:
            Image: An image payload object.
        """
        image = Image(name="image_url")
        for _ in range(self._image_batch_size):
            data = self.image_generator.generate()
            image.contents.append(data)
        return image

    def _generate_audio_payloads(self) -> tuple[Audio, float]:
        """
        Generate synthetic audios if the audio length is specified.

        Returns:
            A tuple of the audio payload and the duration (seconds) of the FIRST
            content -- the one ASR endpoints actually dispatch (``turn.audios[0]
            .contents[0]``) -- so ``Turn.audio_duration_seconds`` matches the
            audio sent and RTFx is accurate.
        """
        audio = Audio(name="input_audio")
        first_duration = 0.0
        for i in range(self._audio_batch_size):
            data = self.audio_generator.generate()
            audio.contents.append(data)
            if i == 0:
                first_duration = self.audio_generator.last_audio_duration_seconds
        return audio, first_duration

    def _generate_video_payloads(self) -> Video:
        """
        Generate synthetic videos if the video width and height are specified.

        Returns:
            Video: A video payload object.
        """
        video = Video(name="video_url")
        for _ in range(self._video_batch_size):
            data = self.video_generator.generate()
            if data:  # Only append if video was actually generated
                video.contents.append(data)
        return video

    @property
    def include_prompt(self) -> bool:
        return self._include_prompt

    @property
    def include_image(self) -> bool:
        return self._include_image

    @property
    def include_audio(self) -> bool:
        return self._include_audio

    @property
    def include_video(self) -> bool:
        return self._include_video
