# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Comprehensive unit tests for PromptGenerator class.

This test file provides complete coverage of all methods in the PromptGenerator class,
including edge cases, error conditions, and integration scenarios.
"""

from collections.abc import Callable
from unittest.mock import MagicMock, mock_open, patch

import numpy as np
import pytest
import tiktoken
from pytest import param
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers import decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from aiperf.common.enums import PromptCorpus
from aiperf.common.exceptions import (
    ConfigurationError,
    InvalidStateError,
    NotInitializedError,
)
from aiperf.common.tokenizer import Tokenizer
from aiperf.config.dataset.content import PrefixPromptConfig, PromptConfig
from aiperf.dataset.generator.prompt import PromptGenerator, sample_tokens_from_corpus
from tests.harness.sentencepiece_tokenizer import (
    SENTENCEPIECE_CORPUS,
    SENTENCEPIECE_WHITESPACE_CORPUS,
    make_sentencepiece_tokenizer,
    make_sentencepiece_whitespace_tokenizer,
)

MOCK_CORPUS_CONTENT = "To be or not to be, that is the question.\nWhether 'tis nobler in the mind to suffer.\n"


def test_generate_cached_prompt_does_not_expand_special_separators() -> None:
    """BOS/EOS spellings expand when encoded as ordinary chat content."""
    tokenizer = Tokenizer.from_pretrained("builtin")
    generator = PromptGenerator(
        prompts=PromptConfig(block_size=8),
        prefix_prompts=None,
        tokenizer=tokenizer,
    )

    prompt = generator.generate(mean=16, hash_ids=[101, 102])

    ordinary_tokens = tiktoken.get_encoding("o200k_base").encode_ordinary(prompt)
    assert len(ordinary_tokens) == 16


class _FixedStartRng:
    """Returns a fixed start index and counts draws."""

    def __init__(self, start: int) -> None:
        self.start = start
        self.draws = 0

    def randrange(self, n: int) -> int:
        self.draws += 1
        return self.start


# Token 10 begins a word; 1-4 continue one.
_WORD_CORPUS = [10, 1, 2, 10, 3, 4]


@pytest.mark.parametrize(
    "start, word_starts, sep_token, expected",
    [
        param(1, {10}, None, [10, 3, 4], id="mid-word-start-moves-to-next-word"),
        param(3, {10}, None, [10, 3, 4], id="word-start-kept"),
        param(4, {10}, None, [10, 1, 2], id="search-wraps-past-corpus-end"),
        param(1, {10}, 0, [0, 10, 3], id="separator-precedes-moved-start"),
        param(1, None, None, [1, 2, 10], id="no-word-starts-keeps-drawn-start"),
        param(1, {99}, None, [1, 2, 10], id="no-word-start-in-corpus-keeps-drawn-start"),
    ],
)  # fmt: skip
def test_sample_tokens_from_corpus_word_starts_moves_block_start(
    start: int,
    word_starts: set[int] | None,
    sep_token: int | None,
    expected: list[int],
) -> None:
    rng = _FixedStartRng(start)

    tokens = sample_tokens_from_corpus(
        _WORD_CORPUS, 3, rng, sep_token, word_starts=word_starts
    )

    assert tokens == expected
    assert rng.draws == 1


@pytest.mark.parametrize(
    "word_start_position, expected",
    [
        param(255, [10, 1], id="last-position-in-window-moves-start"),
        param(256, [1, 1], id="first-position-past-window-keeps-drawn-start"),
    ],
)  # fmt: skip
def test_sample_tokens_from_corpus_word_start_search_window_is_256_tokens(
    word_start_position: int, expected: list[int]
) -> None:
    corpus = [1] * 512
    corpus[word_start_position] = 10

    tokens = sample_tokens_from_corpus(corpus, 2, _FixedStartRng(0), word_starts={10})

    assert tokens == expected


@pytest.mark.parametrize(
    "make_tokenizer, corpus",
    [
        param(make_sentencepiece_tokenizer, SENTENCEPIECE_CORPUS, id="single-spaces"),
        param(make_sentencepiece_whitespace_tokenizer, SENTENCEPIECE_WHITESPACE_CORPUS, id="whitespace-runs"),
    ],
)  # fmt: skip
@pytest.mark.parametrize(
    "num_tokens",
    [
        param(54, id="exact-tile"),
        param(45, id="last-block-partial"),
        param(80, id="prefix-only-tail"),
    ],
)  # fmt: skip
def test_generate_cached_prompt_sentencepiece_reencodes_to_requested_length(
    num_tokens: int, make_tokenizer: Callable[[], Tokenizer], corpus: str
) -> None:
    """NVBug 7067483: hash-block prompts must re-encode to the requested length."""
    tokenizer = make_tokenizer()
    with patch("builtins.open", mock_open(read_data=corpus)):
        generator = PromptGenerator(
            prompts=PromptConfig(block_size=18),
            prefix_prompts=None,
            tokenizer=tokenizer,
        )

    lengths = [
        len(tokenizer.encode(generator.generate(mean=num_tokens, hash_ids=ids)))
        for ids in ([3 * i, 3 * i + 1, 3 * i + 2] for i in range(50))
    ]

    assert lengths == [num_tokens] * 50


def test_generate_cached_prompt_sentencepiece_shared_hash_ids_reencode_to_same_prefix() -> (
    None
):
    """Prompts sharing leading hash IDs must share their re-encoded prefix tokens."""
    tokenizer = make_sentencepiece_tokenizer()
    with patch("builtins.open", mock_open(read_data=SENTENCEPIECE_CORPUS)):
        generator = PromptGenerator(
            prompts=PromptConfig(block_size=18),
            prefix_prompts=None,
            tokenizer=tokenizer,
        )

    mismatched = []
    for i in range(50):
        shared = [3 * i, 3 * i + 1]
        first = tokenizer.encode(
            generator.generate(mean=54, hash_ids=[*shared, 3 * i + 2])
        )
        second = tokenizer.encode(
            generator.generate(mean=54, hash_ids=[*shared, 1000 + i])
        )
        if first[:36] != second[:36]:
            mismatched.append(i)

    assert mismatched == []


def test_generate_cached_prompt_gpt2_boundary_preserves_token_budget() -> None:
    """GPT-2 pretokenization splits a double newline before following text."""
    backend = BackendTokenizer(
        models.BPE({"a": 0, "Ċ": 1, "ĊĊ": 2, "Ġ": 3}, [("Ċ", "Ċ")])
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = Tokenizer()
    tokenizer._tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)

    assert tokenizer.encode("\n\n") == [2]
    assert tokenizer.encode("\n\na") == [1, 1, 0]

    with patch("builtins.open", mock_open(read_data="a" * 1024)):
        generator = PromptGenerator(
            prompts=PromptConfig(block_size=512),
            prefix_prompts=None,
            tokenizer=tokenizer,
        )

    prompt = generator.generate(mean=1024, hash_ids=[0, 1])

    assert len(tokenizer.encode(prompt)) == 1024


def _make_generator(
    tokenizer,
    *,
    prompts: PromptConfig | None = None,
    prefix_prompts: PrefixPromptConfig | None = None,
) -> PromptGenerator:
    """Construct a fully initialized PromptGenerator.

    Mirrors the composer, which calls initialize_prefix_pool() once the generator
    is seeded; the pool is no longer built during __init__.
    """
    generator = PromptGenerator(
        prompts=prompts,
        prefix_prompts=prefix_prompts,
        tokenizer=tokenizer,
    )
    generator.initialize_prefix_pool()
    return generator


@patch("builtins.open", mock_open(read_data=MOCK_CORPUS_CONTENT))
class TestPromptGeneratorComprehensive:
    """Comprehensive test suite for PromptGenerator class."""

    @pytest.fixture
    def mock_tokenizer(self, mock_tokenizer_cls):
        """Mock tokenizer class for testing."""
        return mock_tokenizer_cls.from_pretrained("gpt2")

    @pytest.fixture
    def basic_config(self, mock_tokenizer):
        """Basic configuration for testing (no prefix prompt pool)."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(pool_size=None, length=None)
        return mock_tokenizer, prompts, prefix_prompts

    @pytest.fixture
    def prefix_config(self, mock_tokenizer):
        """Configuration with prefix prompt pool."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(pool_size=5, length=10)
        return mock_tokenizer, prompts, prefix_prompts

    # ============================================================================
    # Initialization Tests
    # ============================================================================

    def test_init_basic_configuration(self, basic_config):
        """Test basic initialization without prefix prompts."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert generator.prompts == prompts
        assert generator.prefix_prompts == prefix_prompts
        assert generator.tokenizer == tokenizer
        assert generator._tokenized_corpus is not None
        assert generator._corpus_size > 0
        assert len(generator._prefix_prompts) == 0
        assert len(generator._cache) == 0

    def test_init_with_prefix_prompts(self, prefix_config):
        """Test initialization with prefix prompt pool."""
        tokenizer, prompts, prefix_prompts = prefix_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert len(generator._prefix_prompt_tokens) == 5
        assert generator._prefix_prompts == [None] * 5

    def test_init_corpus_initialization(self, basic_config):
        """Test that corpus is properly initialized during __init__."""
        with patch.object(PromptGenerator, "_initialize_corpus") as mock_init:
            tokenizer, prompts, prefix_prompts = basic_config
            _ = _make_generator(
                tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
            )
            mock_init.assert_called_once()

    # ============================================================================
    # Generate Method Tests
    # ============================================================================

    def test_generate_without_hash_ids(self, basic_config):
        """Test generate method without hash_ids uses normal generation."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Test that generate without hash_ids returns a string
        result = generator.generate(mean=100, stddev=20)

        assert isinstance(result, str)
        assert len(result) > 0
        # Verify it contains tokens from the corpus
        assert " " in result or len(result.split()) > 0

    def test_generate_with_hash_ids(self, basic_config):
        """Test generate method with hash_ids uses cached generation."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        with patch.object(
            generator, "_generate_cached_prompt", return_value="cached prompt"
        ) as mock_cached:
            result = generator.generate(mean=100, stddev=20, hash_ids=[1, 2, 3])

            mock_cached.assert_called_once_with(100, [1, 2, 3], 512)
            assert result == "cached prompt"

    def test_generate_with_empty_hash_ids(self, basic_config):
        """Test generate method with empty hash_ids list."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Empty list should be falsy, so should use normal generation
        result = generator.generate(mean=100, stddev=20, hash_ids=[])

        # Verify it returns a string with tokens
        assert isinstance(result, str)
        assert len(result) > 0

    # ============================================================================
    # generate_prompt Method Tests
    # ============================================================================

    def testgenerate_prompt_normal_case(self, basic_config):
        """Test generate_prompt method with normal parameters."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        result = generator.generate_prompt(3)
        assert result.startswith("token_")

    def testgenerate_prompt_zero_tokens(self, basic_config):
        """generate_prompt raises on num_tokens <= 0 rather than silently returning empty."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        with pytest.raises(ValueError, match="num_tokens must be > 0"):
            generator.generate_prompt(0)

    def testgenerate_prompt_large_number(self, basic_config):
        """Test generate_prompt with large number of tokens."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        generator.generate_prompt(1000)

    def test_generate_prompt_retries_when_encode_drifts_long(self, basic_config):
        """generate_prompt trims and retries when re-encode returns too many tokens."""
        tokenizer, prompts, prefix_prompts = basic_config

        # First encode call returns 2 extra tokens; subsequent calls are accurate.
        real_encode = tokenizer._mock_encode
        call_count = {"n": 0}

        def drifting_encode(text, **kwargs):
            call_count["n"] += 1
            ids = real_encode(text, **kwargs)
            if call_count["n"] == 1:
                return ids + [998, 999]
            return ids

        tokenizer.encode = drifting_encode
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        result = generator.generate_prompt(3)
        assert isinstance(result, str)
        assert call_count["n"] >= 2

    def test_generate_prompt_accepts_mismatch_after_budget(self, basic_config):
        """generate_prompt accepts result after exhausting _max_retries."""
        tokenizer, prompts, prefix_prompts = basic_config

        # encode always returns one extra token — convergence is impossible.
        real_encode = tokenizer._mock_encode

        def always_drifting_encode(text, **kwargs):
            return real_encode(text, **kwargs) + [999]

        tokenizer.encode = always_drifting_encode
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        result = generator.generate_prompt(3, _max_retries=3)
        assert isinstance(result, str)

    # ============================================================================
    # _generate_cached_prompt Method Tests
    # ============================================================================

    def test_generate_cached_prompt_valid_parameters(self, basic_config):
        """Test _generate_cached_prompt with valid parameters."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        result = generator._generate_cached_prompt(
            num_tokens=10, hash_ids=[1, 2], block_size=5
        )

        # Should have created cache entries
        assert 1 in generator._cache
        assert 2 in generator._cache

        assert len(generator._cache[1]) == 5
        assert len(generator._cache[2]) == 5

        # Should return decoded prompt
        assert isinstance(result, str)

    def test_generate_cached_prompt_reuse_cache(self, basic_config):
        """Test _generate_cached_prompt reuses existing cache entries."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Pre-populate cache
        generator._cache[1] = [1, 10, 11, 12, 13]

        _ = generator._generate_cached_prompt(
            num_tokens=10, hash_ids=[1, 2], block_size=5
        )

        # Should reuse existing cache for hash_id 1
        assert generator._cache[1] == [1, 10, 11, 12, 13]

    def test_generate_cached_prompt_uneven_final_block(self, basic_config):
        """Test _generate_cached_prompt with uneven final block size."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        _ = generator._generate_cached_prompt(
            num_tokens=12,  # 5 + 5 + 2
            hash_ids=[1, 2, 3],
            block_size=5,
        )

        # Final block should have different size
        assert len(generator._cache[3]) == 2  # Final block: 12 - (2 * 5) = 2

    def test_generate_cached_prompt_same_hash_two_sizes_raises(self, basic_config):
        """A hash_id materialized at one size then requested at another is a
        corrupt-trace signal and must hard-error, not silently resize."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # First materialize hash_id 7 as a full 5-token block.
        generator._generate_cached_prompt(num_tokens=5, hash_ids=[7], block_size=5)
        # Now hash_id 7 is the final partial (3 tokens) of a 8-token prompt.
        with pytest.raises(ConfigurationError, match="single fixed block size"):
            generator._generate_cached_prompt(
                num_tokens=8, hash_ids=[1, 7], block_size=5
            )

    @pytest.mark.parametrize(
        "num_tokens, hash_ids, block_size, should_raise",
        [
            # Failing cases
            (10, [1, 2, 3], 5, True),  # final_block_size = 0 (should fail)
            (5, [1, 2, 3], 5, True),  # final_block_size = -5 (should fail)
            # Prefix-only layout: M*block_size=10 < num_tokens=20, the un-hashed
            # remainder is a 10-token fresh tail. Valid since the
            # ``_build_token_sequence`` rewrite (real captured traces list only
            # the cached prefix in hash_ids).
            (20, [1, 2], 5, False),
            (0, [1], 5, True),  # num_tokens = 0 (should fail)
            (10, [1, 2, 3], 0, True),  # block_size = 0 (should fail)
            (10, [1, 2, 3], -1, True),  # negative block_size (should fail)
            # Passing cases
            (10, [1, 2], 5, False),  # final_block_size == block_size
            (10, [1], 15, False),  # final_block_size < block_size
            (6, [1, 2], 5, False),  # final_block_size < block_size
            (5, [1], 5, False),  # final_block_size == block_size
            (3, [1], 5, False),  # final_block_size < block_size
            (12, [1, 2, 3], 5, False),  # final_block_size < block_size
        ],
    )
    def test_generate_cached_prompt_configuration_errors(
        self, num_tokens, hash_ids, block_size, should_raise, basic_config
    ):
        """Test GeneratorConfigurationErrors for both passing and failing cases."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        if should_raise:
            with pytest.raises(ConfigurationError) as exc_info:
                generator._generate_cached_prompt(
                    num_tokens=num_tokens, hash_ids=hash_ids, block_size=block_size
                )

            # Verify error message contains expected information
            error_message = str(exc_info.value)
            assert "are not compatible" in error_message
            assert f"Input length: {num_tokens}" in error_message
            assert f"Hash IDs: {hash_ids}" in error_message
            assert f"Block size: {block_size}" in error_message
        else:
            _ = generator._generate_cached_prompt(
                num_tokens=num_tokens, hash_ids=hash_ids, block_size=block_size
            )

    def test_cache_reuse_across_calls(self, basic_config):
        """Test that cache is reused across multiple calls."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # First call
        generator._generate_cached_prompt(10, [1, 2], 5)
        first_cache_1 = generator._cache[1].copy()
        first_cache_2 = generator._cache[2].copy()

        # Second call with same hash_ids
        generator._generate_cached_prompt(10, [1, 2], 5)

        # Cache should be reused (same values)
        assert generator._cache[1] == first_cache_1
        assert generator._cache[2] == first_cache_2

    def test_mixed_cache_and_new_generation(self, basic_config):
        """Test mixing cached and new hash IDs in same call."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Pre-populate cache with one hash_id
        generator._cache[1] = [1, 10, 11, 12, 13]

        # Call with mix of cached and new hash_ids
        _ = generator._generate_cached_prompt(15, [1, 2, 3], 5)

        # Should reuse hash_id 1 and create new for 2 and 3
        assert generator._cache[1] == [1, 10, 11, 12, 13]  # Unchanged
        assert 2 in generator._cache  # Newly created
        assert 3 in generator._cache  # Newly created

    def test_large_cache_usage(self, basic_config):
        """Test that large cache usage works correctly."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Generate many cached prompts with different hash_ids
        block_size = 5
        hash_ids = list(range(50))
        for i in range(0, len(hash_ids), 10):
            chunk = hash_ids[i : i + 10]
            generator._generate_cached_prompt(50, chunk, block_size)

        # Cache should contain all hash_ids
        assert len(generator._cache) == len(hash_ids)
        assert all(h in generator._cache for h in hash_ids)
        assert all(len(generator._cache[h]) == block_size for h in hash_ids)

    # ============================================================================
    # _sample_tokens Method Tests
    # ============================================================================

    def test_sample_tokens_normal_case(self, basic_config):
        """Test _sample_tokens with normal parameters."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        with patch.object(generator._corpus_rng, "randrange", return_value=5):
            tokens = generator._sample_tokens(3)

            assert len(tokens) == 3
            assert all(isinstance(t, int) for t in tokens)

    def test_sample_tokens_wrap_around(self, basic_config):
        """Test _sample_tokens when it needs to wrap around the corpus."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )
        corpus_size = generator._corpus_size

        # Start near the end to force wrap-around
        with patch.object(
            generator._corpus_rng, "randrange", return_value=corpus_size - 2
        ):
            tokens = generator._sample_tokens(5)
            expected_tokens = (
                generator._tokenized_corpus[corpus_size - 2 : corpus_size]
                + generator._tokenized_corpus[:3]
            )
            assert len(tokens) == 5
            assert tokens == expected_tokens

    def test_sample_tokens_exact_corpus_size(self, basic_config):
        """Test _sample_tokens when requesting exactly corpus size."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )
        corpus_size = generator._corpus_size

        with patch.object(generator._corpus_rng, "randrange", return_value=0):
            tokens = generator._sample_tokens(corpus_size)

            assert len(tokens) == corpus_size
            assert tokens == generator._tokenized_corpus

    @patch("aiperf.common.mixins.aiperf_logger_mixin.AIPerfLoggerMixin.warning")
    def test_sample_tokens_longer_than_corpus_with_warning(
        self, mock_warning, basic_config
    ):
        """Test _sample_tokens when requested length exceeds corpus size."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )
        corpus_size = generator._corpus_size

        with patch.object(generator._corpus_rng, "randrange", return_value=0):
            tokens = generator._sample_tokens(corpus_size * 2)

        # Should log a warning
        mock_warning.assert_called_once()
        assert "longer than the corpus" in str(mock_warning.call_args)
        assert len(tokens) == corpus_size * 2

    def test_sample_tokens_empty_corpus(self, basic_config):
        """Test _sample_tokens with empty corpus."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )
        generator._tokenized_corpus = []
        generator._corpus_size = 0

        with pytest.raises(NotInitializedError):
            generator._sample_tokens(5)

    # ============================================================================
    # get_random_prefix_prompt Method Tests
    # ============================================================================

    def test_get_random_prefix_prompt_success(self, prefix_config):
        """Test get_random_prefix_prompt with populated pool."""
        tokenizer, prompts, prefix_prompts = prefix_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Test that it returns one of the prefix prompts from the pool
        result = generator.get_random_prefix_prompt()
        assert isinstance(result, str)
        assert len(result) > 0
        # Verify it's from the prefix prompts pool
        assert result in [
            tokenizer.decode(ids) for ids in generator._prefix_prompt_tokens
        ]

    def test_get_random_prefix_prompt_multiple_calls(self, prefix_config):
        """Test get_random_prefix_prompt returns different prompts across calls."""
        tokenizer, prompts, prefix_prompts = prefix_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Should be able to call multiple times
        prompt1 = generator.get_random_prefix_prompt()
        prompt2 = generator.get_random_prefix_prompt()

        assert isinstance(prompt1, str)
        assert isinstance(prompt2, str)
        # Both should be from the pool
        pool = [tokenizer.decode(ids) for ids in generator._prefix_prompt_tokens]
        assert prompt1 in pool
        assert prompt2 in pool

    def test_get_random_prefix_prompt_empty_pool(self, basic_config):
        """Test get_random_prefix_prompt with empty pool."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        with pytest.raises(InvalidStateError):
            generator.get_random_prefix_prompt()

    # ============================================================================
    # _initialize_corpus Method Tests
    # ============================================================================

    @patch("os.cpu_count", return_value=4)
    def test_initialize_corpus_success(self, mock_cpu_count, basic_config):
        """Test _initialize_corpus method successful execution."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert generator._tokenized_corpus is not None
        assert generator._corpus_size > 0
        assert isinstance(generator._tokenized_corpus, list)
        assert all(isinstance(token, int) for token in generator._tokenized_corpus)

    # ============================================================================
    # initialize_prefix_pool Method Tests
    # ============================================================================

    def test_initialize_prefix_pool_success(self, prefix_config):
        """Test initialize_prefix_pool successful creation."""
        tokenizer, prompts, prefix_prompts = prefix_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert len(generator._prefix_prompt_tokens) == 5
        assert generator._prefix_prompts == [None] * 5

    def test_initialize_prefix_pool_no_corpus(self, prefix_config):
        """Test initialize_prefix_pool when corpus is not initialized."""
        tokenizer, prompts, prefix_prompts = prefix_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )
        generator._tokenized_corpus = None

        with pytest.raises(NotInitializedError):
            generator.initialize_prefix_pool()

    def test_initialize_prefix_pool_zero_length(self, mock_tokenizer):
        """Test initialize_prefix_pool with zero length prompts.

        v2 PrefixPromptConfig requires length >= 1, so we mutate the value
        post-init via Pydantic's allow-attribute-assignment behavior; if the
        config rejects 0 we test the equivalent code path where length is
        treated as falsy and pool entries are empty strings.
        """
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(pool_size=5, length=1)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Force length to 0 and rebuild the pool to mirror legacy behavior.
        generator.prefix_prompts = PrefixPromptConfig.model_construct(
            pool_size=5, length=0
        )
        generator._prefix_prompts = []
        generator.initialize_prefix_pool()

        assert len(generator._prefix_prompts) == 5
        assert all(prompt == "" for prompt in generator._prefix_prompts)

    # ============================================================================
    # Shared System Prompt Tests
    # ============================================================================

    def test_generate_shared_system_prompt_success(self, mock_tokenizer):
        """Test _generate_shared_system_prompt generates prompt successfully."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(shared_system_length=50)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert generator._shared_system_prompt is not None
        assert isinstance(generator._shared_system_prompt, str)
        assert len(generator._shared_system_prompt) > 0

    def test_generate_shared_system_prompt_none_when_not_configured(
        self, mock_tokenizer
    ):
        """Test _generate_shared_system_prompt does nothing when not configured."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(shared_system_length=None)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert generator._shared_system_prompt is None

    def test_get_shared_system_prompt_success(self, mock_tokenizer):
        """Test get_shared_system_prompt returns the prompt."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(shared_system_length=50)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        result = generator.get_shared_system_prompt()
        assert isinstance(result, str)
        assert len(result) > 0
        assert result == generator._shared_system_prompt

    def test_get_shared_system_prompt_not_initialized(self, mock_tokenizer):
        """Test get_shared_system_prompt raises error when not initialized."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(shared_system_length=None)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        with pytest.raises(InvalidStateError) as exc_info:
            generator.get_shared_system_prompt()

        assert "not initialized" in str(exc_info.value)
        assert "shared-system-prompt-length" in str(exc_info.value)

    # ============================================================================
    # User Context Prompt Tests
    # ============================================================================

    def test_generate_user_context_prompt_first_session(self, mock_tokenizer):
        """Test generate_user_context_prompt for first session."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(user_context_length=30)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        result = generator.generate_user_context_prompt(0)
        assert isinstance(result, str)
        assert len(result) > 0
        assert len(generator._user_context_prompts) == 1

    def test_generate_user_context_prompt_multiple_sessions(self, mock_tokenizer):
        """Test generate_user_context_prompt generates unique prompts."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(user_context_length=30)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        prompt0 = generator.generate_user_context_prompt(0)
        prompt1 = generator.generate_user_context_prompt(1)
        prompt2 = generator.generate_user_context_prompt(2)

        assert len(generator._user_context_prompts) == 3
        assert prompt0 == generator._user_context_prompts[0]
        assert prompt1 == generator._user_context_prompts[1]
        assert prompt2 == generator._user_context_prompts[2]

    def test_generate_user_context_prompt_caching(self, mock_tokenizer):
        """Test generate_user_context_prompt returns cached prompt."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(user_context_length=30)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Generate prompt for session 0
        prompt0_first = generator.generate_user_context_prompt(0)

        # Request same session again - should return cached
        prompt0_second = generator.generate_user_context_prompt(0)

        assert prompt0_first == prompt0_second
        assert len(generator._user_context_prompts) == 1

    def test_generate_user_context_prompt_non_sequential_access(self, mock_tokenizer):
        """Test generate_user_context_prompt with non-sequential session indices."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(user_context_length=30)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # Request session 5 directly (should generate 0-5)
        prompt5 = generator.generate_user_context_prompt(5)

        assert len(generator._user_context_prompts) == 6
        assert prompt5 == generator._user_context_prompts[5]

    def test_generate_user_context_prompt_not_configured(self, mock_tokenizer):
        """Test generate_user_context_prompt raises error when not configured."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(user_context_length=None)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        with pytest.raises(InvalidStateError) as exc_info:
            generator.generate_user_context_prompt(0)

        assert "not configured" in str(exc_info.value)
        assert "user-context-prompt-length" in str(exc_info.value)

    def test_generate_user_context_prompt_corpus_not_initialized(self, mock_tokenizer):
        """Test generate_user_context_prompt when corpus not initialized."""
        prompts = PromptConfig(block_size=512)
        prefix_prompts = PrefixPromptConfig(user_context_length=30)
        generator = _make_generator(
            mock_tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )
        generator._tokenized_corpus = None

        with pytest.raises(NotInitializedError) as exc_info:
            generator.generate_user_context_prompt(0)

        assert "corpus" in str(exc_info.value).lower()

    # ============================================================================
    # Decoded String Cache Tests
    # ============================================================================

    def test_decoded_cache_initialized_empty(self, basic_config):
        """Test that decoded cache is initialized as empty dict."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        assert hasattr(generator, "_decoded_cache")
        assert isinstance(generator._decoded_cache, dict)
        assert len(generator._decoded_cache) == 0

    # NOTE: ``_generate_cached_prompt`` no longer reads/writes ``_decoded_cache``.
    # The hash-id reseed path (WekaTraceLoader + the trace loaders) scopes block
    # content per-(trace_id, hash_id) and clears ``_cache`` between trace files,
    # so a cross-trace decoded-cache hit would serve stale bytes and break
    # byte-exact trace replay. The former decoded-cache population tests
    # (populated_on_first_call / hit_on_repeated_call / miss_* / key_structure)
    # are removed: the decode is now always fresh. ``_decoded_cache`` remains a
    # declared attribute (other call sites still reference it).

    # ============================================================================
    # _build_token_sequence Method Tests
    # ============================================================================

    def test_build_token_sequence_returns_tokens(self, basic_config):
        """Test that _build_token_sequence returns a list of token IDs."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        tokens = generator._build_token_sequence(10, [1, 2], 5)

        assert isinstance(tokens, list)
        assert all(isinstance(t, int) for t in tokens)
        assert len(tokens) == 10

    def test_build_token_sequence_populates_cache(self, basic_config):
        """Test that _build_token_sequence populates the token block cache."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        _ = generator._build_token_sequence(10, [1, 2], 5)

        # Token block cache should be populated
        assert 1 in generator._cache
        assert 2 in generator._cache

    def test_build_token_sequence_does_not_populate_decoded_cache(self, basic_config):
        """Test that _build_token_sequence does NOT populate decoded cache."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        _ = generator._build_token_sequence(10, [1, 2], 5)

        # Decoded cache should remain empty
        assert len(generator._decoded_cache) == 0

    def test_build_token_sequence_same_validation_as_generate_cached(
        self, basic_config
    ):
        """Test that _build_token_sequence has same validation as _generate_cached_prompt."""
        tokenizer, prompts, prefix_prompts = basic_config
        generator = _make_generator(
            tokenizer, prompts=prompts, prefix_prompts=prefix_prompts
        )

        # This should raise same error as _generate_cached_prompt
        with pytest.raises(ConfigurationError):
            generator._build_token_sequence(10, [1, 2, 3], 5)  # final_block_size = 0


class TestPromptGeneratorRandomCorpus:
    """Tests for PromptCorpus.RANDOM generate_prompt top-up behavior."""

    @pytest.fixture
    def random_tokenizer(self, mock_tokenizer_cls):
        tok = mock_tokenizer_cls.from_pretrained("gpt2")
        tok._tokenizer.vocab_size = 100
        return tok

    @pytest.fixture
    def random_generator(self, random_tokenizer):
        return PromptGenerator(
            prompts=None,
            prefix_prompts=None,
            tokenizer=random_tokenizer,
            corpus=PromptCorpus.RANDOM,
        )

    def test_generate_prompt_random_retries_when_encode_is_short(
        self, random_tokenizer, random_generator
    ):
        """RANDOM generate_prompt re-enters the loop when BPE re-encode yields fewer tokens."""
        real_encode = random_tokenizer._mock_encode
        call_count = {"n": 0}

        def shrink_first(text, **kwargs):
            call_count["n"] += 1
            ids = real_encode(text, **kwargs)
            if call_count["n"] == 1:
                return ids[:-1]
            return ids

        random_tokenizer.encode = shrink_first

        result = random_generator.generate_prompt(3)

        assert isinstance(result, str)
        assert call_count["n"] >= 2

    def test_generate_prompt_random_converges_when_exact_on_first_try(
        self, random_tokenizer, random_generator
    ):
        """RANDOM generate_prompt exits after the first iteration when re-encode is exact."""
        real_encode = random_tokenizer._mock_encode
        call_count = {"n": 0}

        def counting_encode(text, **kwargs):
            call_count["n"] += 1
            return real_encode(text, **kwargs)

        random_tokenizer.encode = counting_encode

        random_generator.generate_prompt(3)

        assert call_count["n"] == 1

    def test_generate_prompt_random_trims_when_encode_is_long(
        self, random_tokenizer, random_generator
    ):
        """RANDOM generate_prompt trims and retries when BPE re-encode yields extra tokens."""
        real_encode = random_tokenizer._mock_encode
        call_count = {"n": 0}

        def grow_first(text, **kwargs):
            call_count["n"] += 1
            ids = real_encode(text, **kwargs)
            if call_count["n"] == 1:
                return ids + [998]
            return ids

        random_tokenizer.encode = grow_first

        result = random_generator.generate_prompt(3)

        assert isinstance(result, str)
        assert call_count["n"] >= 2

    def test_random_corpus_prefix_pool_does_not_raise(self, random_tokenizer):
        """RANDOM corpus can generate a prefix prompt pool without a text corpus."""
        from aiperf.config.dataset.content import PrefixPromptConfig

        generator = PromptGenerator(
            prompts=None,
            prefix_prompts=PrefixPromptConfig(pool_size=3, length=5),
            tokenizer=random_tokenizer,
            corpus=PromptCorpus.RANDOM,
        )
        generator.initialize_prefix_pool()
        assert len(generator._prefix_prompt_tokens) == 3
        assert isinstance(generator.get_random_prefix_prompt(), str)

    def test_random_corpus_shared_system_prompt_does_not_raise(self, random_tokenizer):
        """RANDOM corpus can generate a shared system prompt without a text corpus."""
        from aiperf.config.dataset.content import PrefixPromptConfig

        generator = PromptGenerator(
            prompts=None,
            prefix_prompts=PrefixPromptConfig(shared_system_length=10),
            tokenizer=random_tokenizer,
            corpus=PromptCorpus.RANDOM,
        )
        assert generator._shared_system_prompt is not None
        assert isinstance(generator._shared_system_prompt, str)

    def test_random_corpus_excludes_special_tokens_from_sampling_pool(
        self, mock_tokenizer_cls
    ):
        """_allowed_tokens must not contain any special token IDs."""
        from aiperf.common.enums import RandomCorpusStyle

        tok = mock_tokenizer_cls.from_pretrained("gpt2")
        tok._tokenizer.vocab_size = 100
        tok._tokenizer.all_special_ids = [1, 2]

        generator = PromptGenerator(
            prompts=None,
            prefix_prompts=None,
            tokenizer=tok,
            corpus=PromptCorpus.RANDOM,
            corpus_style=RandomCorpusStyle.VLLM,
        )

        allowed = set(generator._allowed_tokens)
        assert 1 not in allowed
        assert 2 not in allowed
        assert len(generator._allowed_tokens) == 98

    def test_random_corpus_sglang_uses_full_vocab(self, mock_tokenizer_cls):
        """SGLANG style uses all_token_ids (full vocab_size range, no special-token exclusion)."""
        from aiperf.common.enums import RandomCorpusStyle

        tok = mock_tokenizer_cls.from_pretrained("gpt2")
        tok._tokenizer.vocab_size = 100
        tok._tokenizer.all_special_ids = [1, 2]

        generator = PromptGenerator(
            prompts=None,
            prefix_prompts=None,
            tokenizer=tok,
            corpus=PromptCorpus.RANDOM,
            corpus_style=RandomCorpusStyle.SGLANG,
        )

        # SGLANG does not exclude special tokens — full range(vocab_size)
        assert len(generator._allowed_tokens) == 100

    def test_offset_cache_exhaustion_falls_back_to_live_draw(self, random_generator):
        """Preseed sizes the offset cache per conversation but it is read once
        per prompt, so multi-turn / batched / prefix-pool runs outrun it.

        Exhaustion must degrade to a live `_corpus_rng` draw rather than raising
        `IndexError` out of the dataset composer.
        """
        import numpy as np

        random_generator.preseed(2, np.random.default_rng(42))
        assert len(random_generator._offset_cache) == 2

        for _ in range(2):
            random_generator._sample_tokens(4)
        assert random_generator._offset_idx == 2

        # Third read is past the end of the cache.
        tokens = random_generator._sample_tokens(4)

        assert len(tokens) == 4
        assert all(t in random_generator._allowed_tokens for t in tokens)

    def test_offset_cache_exhaustion_warns_once(self, random_generator, caplog):
        """The fallback is silent-by-default degradation otherwise, so it warns
        exactly once naming the cause rather than per prompt."""
        import logging

        import numpy as np

        random_generator.preseed(1, np.random.default_rng(42))
        random_generator._sample_tokens(4)

        with caplog.at_level(logging.WARNING):
            for _ in range(5):
                random_generator._sample_tokens(4)

        exhausted = [
            r for r in caplog.records if "offset cache exhausted" in r.getMessage()
        ]
        assert len(exhausted) == 1
        assert "consumed once per prompt" in exhausted[0].getMessage()

    def test_offset_cache_within_bounds_is_unaffected(self, random_generator):
        """Reads inside the cache must still come from the preseed stream."""
        import numpy as np

        random_generator.preseed(4, np.random.default_rng(42))
        expected = list(random_generator._offset_cache)

        random_generator._sample_tokens(4)
        random_generator._sample_tokens(4)

        assert random_generator._offset_idx == 2
        assert random_generator._offset_cache == expected

    def test_topup_draws_stay_inside_the_decodable_pool(self, random_generator):
        """Top-up must never emit an ID outside the tokenizer's decodable set.

        vLLM tops up from raw `[0, vocab_size)`, which is safe only because HF
        vocabularies are dense. tiktoken's ID space is sparse -- cl100k_base has
        16 undecodable gap IDs -- and those raise `KeyError` inside
        `_decode_to_exact_len`, aborting dataset generation.
        """
        import numpy as np

        random_generator.preseed(4, np.random.default_rng(42))
        allowed = set(random_generator._topup_tokens)
        tokens = random_generator._sample_topup_tokens(5000)

        assert len(tokens) == 5000
        assert not [t for t in tokens if t not in allowed]

    def test_topup_pool_is_the_full_vocab_not_the_vllm_subset(self, random_generator):
        """vLLM's top-up does not exclude special tokens, so the narrower
        VLLM-style `_allowed_tokens` would be the wrong pool and would change
        the draw bound, breaking byte parity."""
        tok = random_generator.tokenizer
        assert random_generator._topup_tokens == tok.all_token_ids
        assert len(random_generator._topup_tokens) == tok.vocab_size

    def test_indexed_draw_equals_raw_draw_on_dense_vocab(self, random_generator):
        """The parity guarantee: for a dense vocabulary `all_token_ids` is
        `range(vocab_size)`, so indexing into it is bit-for-bit the same
        sequence as drawing raw `[0, vocab_size)` from the same generator.
        """
        import numpy as np

        tok = random_generator.tokenizer
        pool = random_generator._topup_tokens
        raw = np.random.default_rng(7).integers(0, tok.vocab_size, size=500).tolist()
        indexed = [
            pool[int(i)]
            for i in np.random.default_rng(7).integers(0, len(pool), size=500)
        ]
        assert indexed == raw

    def test_generate_with_exact_length_bypasses_the_floor(self, random_generator):
        """`exact_length` uses the value verbatim instead of resampling.

        Without it, an already-decided 0 is floored to 1 by
        `sample_positive_normal_integer`, emitting one more token than vLLM.
        """
        import numpy as np

        random_generator.preseed(4, np.random.default_rng(42))
        random_generator._prefix_prompt_tokens = [[7]]
        random_generator._prefix_prompts = ["x"]
        # body 0 + a 1-token prefix -> prefix-only, which is what vLLM emits
        text = random_generator.generate(
            mean=0, stddev=0, with_prefix=True, exact_length=True
        )
        assert isinstance(text, str)

    def test_generate_prompt_rejects_zero_without_a_prefix(self, random_generator):
        """The relaxation is scoped: with no prefix there is nothing to carry
        the request, and the degenerate-config guard already rejects that
        combination upstream."""
        with pytest.raises(ValueError, match="without a prefix"):
            random_generator.generate_prompt(0)

    def test_generate_prompt_still_rejects_negative(self, random_generator):
        with pytest.raises(ValueError):
            random_generator.generate_prompt(-1)

    def test_exact_length_off_still_floors(self, random_generator):
        """Default path is untouched: a mean of 0 without `exact_length`
        continues to floor at 1, which is correct for a sampled length."""
        assert random_generator.calculate_num_tokens(0, 0) == 1


class _SeamTokenizer(Tokenizer):
    """Deterministic BPE-like tokenizer that charges a token for a joined space.

    Token id ``t`` in ``[0, VOCAB_SIZE)`` maps to the unique two-letter string
    ``chr(97 + t // 10) + chr(97 + t % 10)``. Decoding concatenates those pairs
    with no separator, so a decoded run of N tokens is exactly 2N letters.
    Encoding walks the text two letters at a time and emits ``SPACE_ID`` for any
    literal space.

    This models the one property AIP-1118 turns on: joining two independently
    decoded segments with ``" "`` costs one extra token, while concatenating
    their token IDs costs nothing. The shared ``mock_tokenizer_cls`` fixture
    splits on whitespace and therefore cannot express a seam at all.
    """

    VOCAB_SIZE = 100
    SPACE_ID = 100

    def __init__(self) -> None:
        super().__init__()
        self._tokenizer = MagicMock()
        self._tokenizer.vocab_size = self.VOCAB_SIZE
        self._tokenizer.all_special_ids = []

    @property
    def vocab_size(self) -> int:
        return self.VOCAB_SIZE

    @property
    def all_special_ids(self) -> set[int]:
        return set()

    @property
    def valid_token_ids(self) -> list[int]:
        return list(range(self.VOCAB_SIZE))

    @property
    def all_token_ids(self) -> list[int]:
        return list(range(self.VOCAB_SIZE))

    def decode(self, token_ids, **kwargs) -> str:
        return "".join(
            " " if t == self.SPACE_ID else chr(97 + t // 10) + chr(97 + t % 10)
            for t in token_ids
        )

    def encode(self, text: str, **kwargs) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            if text[i] == " ":
                out.append(self.SPACE_ID)
                i += 1
            else:
                pair = text[i : i + 2]
                out.append((ord(pair[0]) - 97) * 10 + (ord(pair[1]) - 97))
                i += 2
        return out


class TestPromptGeneratorPrefixVLLMParity:
    """AIP-1118: prefix prompts must match vLLM's RandomDataset token accounting.

    vLLM concatenates the prefix and body at the TOKEN-ID level and runs a single
    decode/re-encode correction over the combined sequence targeting exactly
    ``prefix_len + input_len``. aiperf historically decoded each segment
    independently and joined the strings with a space, which cost ~0.84 extra
    tokens per request and shifted the per-request token index.
    """

    PREFIX_LEN = 5
    BODY_LEN = 20
    POOL_SIZE = 4
    SEED = 0

    def _make(self, pool_size: int | None, length: int | None) -> PromptGenerator:
        from aiperf.common.enums import RandomCorpusStyle

        return PromptGenerator(
            prompts=None,
            prefix_prompts=PrefixPromptConfig(pool_size=pool_size, length=length),
            tokenizer=_SeamTokenizer(),
            corpus=PromptCorpus.RANDOM,
            corpus_style=RandomCorpusStyle.VLLM,
        )

    def test_generate_with_prefix_yields_exact_total_token_count(self):
        """prefix + body must tokenize to exactly prefix_len + body_len.

        The string join ``f"{prefix} {content}"`` charged one extra token for the
        separator on ~81% of requests (mean +0.84).
        """
        gen = self._make(pool_size=1, length=self.PREFIX_LEN)
        gen.preseed(8, np.random.default_rng(self.SEED))
        gen.initialize_prefix_pool()

        content = gen.generate(mean=self.BODY_LEN, stddev=0, with_prefix=True)

        assert (
            len(gen.tokenizer.encode(content, add_special_tokens=False))
            == self.PREFIX_LEN + self.BODY_LEN
        )

    def test_prefix_pool_reuses_verified_ids_and_decodes_text_on_demand(self) -> None:
        gen = self._make(pool_size=1, length=self.PREFIX_LEN)
        tokenizer = gen.tokenizer
        with (
            patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode,
            patch.object(tokenizer, "decode", wraps=tokenizer.decode) as decode,
        ):
            gen.initialize_prefix_pool()
            tokens = gen.get_random_prefix_prompt_tokens()
            assert encode.call_count == decode.call_count == 1
            text = gen.get_random_prefix_prompt()
            assert gen.get_random_prefix_prompt() == text
            assert decode.call_count == 2
        assert text == tokenizer.decode(tokens)

        gen.initialize_prefix_pool()
        assert gen.get_random_prefix_prompt() == tokenizer.decode(
            gen.get_random_prefix_prompt_tokens()
        )

    def test_prefix_pool_encodes_final_text_after_retry_limit(self) -> None:
        gen = self._make(pool_size=1, length=2)
        with patch.object(gen.tokenizer, "encode", return_value=[1, 2, 3]):
            gen.initialize_prefix_pool()
        assert gen.get_random_prefix_prompt_tokens() == [1, 2, 3]

    def test_prefix_pool_build_does_not_advance_request_index(self):
        """Pool construction must not consume per-request token indices.

        vLLM builds its prefix from a standalone draw; the per-request index
        starts at 0 for request 0 regardless of prefix configuration.
        """
        gen = self._make(pool_size=self.POOL_SIZE, length=self.PREFIX_LEN)
        gen.preseed(8, np.random.default_rng(self.SEED))
        gen.initialize_prefix_pool()

        assert gen._random_request_index == 0

    def test_prefix_pool_does_not_shift_body_token_sequence(self):
        """Body content must be byte-identical with and without a prefix pool."""
        with_pool = self._make(pool_size=self.POOL_SIZE, length=self.PREFIX_LEN)
        with_pool.preseed(8, np.random.default_rng(self.SEED))
        with_pool.initialize_prefix_pool()

        without_pool = self._make(pool_size=None, length=None)
        without_pool.preseed(8, np.random.default_rng(self.SEED))
        without_pool.initialize_prefix_pool()

        assert with_pool.generate(
            mean=self.BODY_LEN, stddev=0
        ) == without_pool.generate(mean=self.BODY_LEN, stddev=0)

    def test_prefix_pool_matches_vllm_get_prefix_draw_order(self):
        """Prefix tokens must come from the shared stream, after the offset draws.

        vLLM's ``RandomDataset.get_prefix`` draws with
        ``rng.integers(0, len(allowed_tokens), size=prefix_len)`` — bounded by
        the allowed-token count, not vocab_size — immediately after
        ``get_sampling_params`` has drawn ISLs, OSLs and offsets.
        """
        n = 8
        gen = self._make(pool_size=1, length=self.PREFIX_LEN)
        gen.preseed(n, np.random.default_rng(self.SEED))
        gen.initialize_prefix_pool()

        ref = np.random.default_rng(self.SEED)
        ref.integers(0, _SeamTokenizer.VOCAB_SIZE, size=n)  # offsets
        allowed = np.array(gen._allowed_tokens)
        expected = allowed[ref.integers(0, len(allowed), size=self.PREFIX_LEN)].tolist()

        assert gen.get_random_prefix_prompt_tokens() == expected
