# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration defaults follow the native descriptor, not a Python endpoint registry."""

import subprocess
import sys
from unittest.mock import patch

import orjson
import pytest

from tests.harness.tokenizer_defaults import (
    _endpoint_tokenizers,
    needs_tokenizer_default,
)


def _catalog_entry(
    *,
    tokenizes_input: bool,
    produces_tokens: bool,
    requires_raw_token_ids: bool,
    aliases: list[str] | None = None,
) -> dict:
    """One ``--capabilities`` endpoint entry, in the native descriptor's shape."""
    return {
        "metadata": {
            "tokenizes_input": tokenizes_input,
            "produces_tokens": produces_tokens,
            "requires_raw_token_ids": requires_raw_token_ids,
            "aliases": aliases or [],
        }
    }


# The native catalog is read from the built CLI at runtime; this literal stands
# in for it, carrying only the endpoints the cases below exercise and the flags
# the registry reports for each.
CATALOG = orjson.dumps(
    {
        "endpoint": {
            "chat": _catalog_entry(
                tokenizes_input=True,
                produces_tokens=True,
                requires_raw_token_ids=False,
                aliases=["chat_completions"],
            ),
            "embeddings": _catalog_entry(
                tokenizes_input=True,
                produces_tokens=False,
                requires_raw_token_ids=False,
            ),
            "audio_transcription": _catalog_entry(
                tokenizes_input=False,
                produces_tokens=False,
                requires_raw_token_ids=False,
            ),
            "image_retrieval": _catalog_entry(
                tokenizes_input=False,
                produces_tokens=False,
                requires_raw_token_ids=False,
            ),
        }
    }
)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], True),
        (["--endpoint-type", "chat_completions"], True),
        (["--endpoint-type=embeddings"], True),
        (["--endpoint-type", "audio_transcription"], False),
        (["--endpoint-type", "image_retrieval"], False),
        (["--endpoint-type", "audio_transcription", "--isl", "32"], True),
        (
            ["--endpoint-type=audio_transcription", "--prompt-input-tokens-mean=32"],
            True,
        ),
        (
            ["--endpoint-type=audio_transcription", "--prompt-input-tokens-stddev=4"],
            True,
        ),
        (["--endpoint-type", "unknown_endpoint"], False),
        (["--endpoint-type=auto"], False),
        (["--config", "authored.yaml"], False),
        (["--tokenizer=custom", "--isl", "32"], False),
    ],
)
def test_defaults_follow_the_native_catalog(args, expected):
    _endpoint_tokenizers.cache_clear()
    with patch(
        "tests.harness.tokenizer_defaults.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, CATALOG),
    ):
        assert needs_tokenizer_default(args, sys.executable) is expected
    _endpoint_tokenizers.cache_clear()


@pytest.mark.parametrize(
    "config_args",
    [
        ["--config", "authored.yaml"],
        ["--config=authored.yaml"],
        ["-f", "authored.yaml"],
        ["-fauthored.yaml"],
        ["-f=authored.yaml"],
    ],
)
def test_config_spellings_preserve_authored_tokenizer_without_native_probe(config_args):
    # Native frontend.rs declares --config with short = 'f'. Explicit synthetic
    # inputs must not cause the harness to override a config-owned tokenizer.
    args = ["profile", *config_args, "--isl", "32"]
    original = args.copy()
    with patch("tests.harness.tokenizer_defaults.subprocess.run") as probe:
        assert not needs_tokenizer_default(args, "/unused/native/aiperf")
    probe.assert_not_called()
    assert args == original


def test_broken_native_probe_does_not_enable_tokenizer():
    _endpoint_tokenizers.cache_clear()
    with (
        patch(
            "tests.harness.tokenizer_defaults.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, ["aiperf", "--capabilities"]),
        ),
        pytest.raises(subprocess.CalledProcessError),
    ):
        needs_tokenizer_default([], sys.executable)
    _endpoint_tokenizers.cache_clear()
